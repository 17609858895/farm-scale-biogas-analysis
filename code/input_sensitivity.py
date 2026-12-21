"""Refit the fixed random forest and recompute the three historical baselines.

Run with python code/input_sensitivity.py from the project directory. Each fit
uses rates and historical features rebuilt from the indicated workbook. The
weather matrix, date windows, model settings and reconstruction rules are fixed.
"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
from pathlib import Path
from io import BytesIO
from urllib.request import Request, urlopen
from urllib.error import URLError
from zipfile import ZipFile
import hashlib
import platform
import pandas as pd
import numpy as np
import sklearn
import analysis_functions as a
import reconstruction_functions as r

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results" / "input_sensitivity"
SOURCE_PAGE = "https://data.mendeley.com/datasets/gk3f363sfg/1"
SOURCE_URL = ("https://data.mendeley.com/public-files/datasets/gk3f363sfg/files/"
              "128d2bbd-153d-4e99-8430-a49f9c82e03c/file_downloaded")
SOURCE_BOOK = "Farm-scale Biodigester 2024_Performance.xlsx"
SOURCE_DIR = ROOT / "results" / "source"
BOOKS = {
    "analysed": DATA / "Farm-scale_Biodigester.xlsx",
    "published": SOURCE_DIR / SOURCE_BOOK,
    "rounded": DATA / "Farm-scale_Biodigester_rounded.xlsx",
}
WEATHER = DATA / "weather_daily.csv"
EXPECTED = {
    "analysed":"9d4c4eb92d651d359f89088f54db57afa3d1ca0864a6fa15f5aa43fe1e683e56",
    "published":"fbdd44fba2fae3dfa4de6ddd01781ffa0d9f03b05118db2f94e57af154787064",
    "rounded":"0590b6c77b4b04c061da41d4ea544469ac194efb1be604ab8ede3738723de9f1",
    "weather":"5cb53ca9a9872169138aa4486c4fb260b828a94acb1506e9726e46e379263c76",
}


def obtain_published_workbook():
    """Retrieve the original workbook only for this comparison, or use a local copy."""
    target = BOOKS["published"]
    if target.is_file():
        return  # main() checks the SHA-256 of every input before fitting.
    SOURCE_DIR.mkdir(exist_ok=True, parents=True)
    hint = (f"Download version 1 from {SOURCE_PAGE} and place the unmodified "
            f"workbook at {target}.")
    print("Downloading the original records from", SOURCE_PAGE)
    request = Request(SOURCE_URL, headers={"User-Agent": "biogas-data/1.0"})
    try:
        with urlopen(request, timeout=90) as response:
            archive = response.read(16 * 1024 * 1024)
    except (URLError, OSError) as exc:
        raise RuntimeError(hint) from exc
    if hashlib.sha256(archive).hexdigest() != (
            "ee88e12be5acd05d0c1ec08bcebdfb4f72f15789c91dfddfc4f96277826adbf3"):
        raise ValueError("Unexpected source archive. " + hint)
    with ZipFile(BytesIO(archive)) as dataset:
        files = [f for f in dataset.namelist() if f.rsplit("/", 1)[-1] == SOURCE_BOOK]
        if len(files) != 1:
            raise ValueError(hint)
        workbook = dataset.read(files[0])
    if hashlib.sha256(workbook).hexdigest() != EXPECTED["published"]:
        raise ValueError("Unexpected source workbook. " + hint)
    with target.open("xb") as stream:
        stream.write(workbook)


def records(path, label):
    r.SOURCE = path
    source, _ = r.build_source_table()
    collapsed, _ = r.collapse_duplicate_dates(source)
    d = r.build_target_ledger(collapsed)
    d["date"] = pd.to_datetime(d.date)
    d = d[d.date.between("2024-04-22", "2024-10-18") & d.eligible_target].copy()
    d = d.rename(columns={"reactor":"reactor_id", "target_stp_mL_day":a.TARGET,
                          "manure_kg":"manure_fed_kg", "air_temp_C":"air_temp_in_situ"})
    d.reactor_id = d.reactor_id.replace({"R3":"R3-FIXED DOME", "R4":"R4-FIXED DOME"})
    d["reactor_type"] = np.where(d.reactor_id.str.contains("FLEX"), "FLEX", "FIXED DOME")
    weather = pd.read_csv(WEATHER, parse_dates=["date"])
    wc = [c for c in weather if c.startswith("daily_")]
    assert (weather.groupby("date")[wc].nunique(dropna=False) <= 1).all().all()
    e = d.merge(weather[["date"]+wc].drop_duplicates("date"), on="date", how="left",
                validate="many_to_one", indicator=True)
    assert (e._merge == "both").all()
    e = e.sort_values(["reactor_id","date"]).reset_index(drop=True)
    g = e.groupby("reactor_id")
    e["biogas_lag1"] = g[a.TARGET].shift(1)
    e["biogas_lag2"] = g[a.TARGET].shift(2)
    e["biogas_roll3"] = g[a.TARGET].transform(lambda s:s.shift(1).rolling(3,min_periods=1).mean())
    e["biogas_roll7"] = g[a.TARGET].transform(lambda s:s.shift(1).rolling(7,min_periods=2).mean())
    e["biogas_delta1"] = e.biogas_lag1 - e.biogas_lag2
    e["days_since_prev"] = g.date.diff().dt.days
    for c in ["air_temp_in_situ"] + wc:
        e[c+"_lag1"] = g[c].shift(1)
    num = ["biogas_lag1","biogas_lag2","biogas_roll3","biogas_roll7","biogas_delta1",
           "days_since_prev","manure_fed_kg","water_kg"] + [c+"_lag1" for c in ["air_temp_in_situ"]+wc]
    cat = ["reactor_id","reactor_type"]
    for key,(start,end) in a.SPLIT_WINDOWS.items():
        e.loc[e.date.between(start,end),"split"] = key
    e = e.sort_values(["date","reactor_id"]).reset_index(drop=True)
    # Use the same CSV conversion as the final development fit in run_reanalysis.py.
    path = OUT / (label+"_records.csv")
    e[["date","split","source_row",a.TARGET]+num+cat].to_csv(path,index=False)
    return pd.read_csv(path,parse_dates=["date"]), num, cat


def evaluate(label, path):
    e, num, cat = records(path, label)
    print(label, "records:", e.groupby("split").size().to_dict())
    model = a.model_library()["RandomForest"].set_params(n_jobs=2)
    _, pred, _, _, _ = a.final_fit_and_test(e, num+cat, num, cat, {"RandomForest":model}, "RandomForest")
    scale = a.training_mase_scale(e[e.split.isin(["train","validation"])])
    scores = a.baseline_table(e, pred, scale).drop(columns=["RMSE_skill_vs_persistence"])
    scores["model"] = scores.model.replace({"Selected ML model":"Random forest"})
    scores = scores.rename(columns={"RMSE_mL":"RMSE_mL_d","MAE_mL":"MAE_mL_d"})
    scores.insert(0, "input", label)
    obs = e.loc[e.split=="test", ["date","reactor_id",a.TARGET,"biogas_lag1","biogas_roll3","biogas_roll7"]].copy()
    obs["RF"] = pred.predicted_mL.to_numpy()
    obs = obs.rename(columns={a.TARGET:"observed", "biogas_lag1":"persistence", "biogas_roll3":"mean_3", "biogas_roll7":"mean_7"})
    obs = obs.set_index(["date","reactor_id"],verify_integrity=True)
    return scores, obs.add_prefix(label+"_")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    obtain_published_workbook()
    print("Python",platform.python_version(),"scikit-learn",sklearn.__version__)
    for label,path in {**BOOKS,"weather":WEATHER}.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(path.name, digest)
        if digest != EXPECTED[label]:
            raise ValueError("Input SHA-256 mismatch: "+path.name)
    scores, observations = zip(*(evaluate(label,path) for label,path in BOOKS.items()))
    for o in observations[1:]:
        pd.testing.assert_index_equal(observations[0].index, o.index)
    metrics = pd.concat(scores, ignore_index=True)
    pred = pd.concat(observations, axis=1)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    pred.to_csv(OUT / "predictions_mL_d.csv")
    print(metrics.to_string(index=False))
    print("Common reactor-date pairs:",len(pred))
    for other in ("published","rounded"):
        dif = np.abs(pred.analysed_observed - pred[other+"_observed"]) > 1e-8
        print("Evaluation rates differing from analysed by > 1e-8 mL/d:", other, int(dif.sum()))


if __name__ == "__main__":
    main()
