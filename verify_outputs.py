"""Check regenerated paper tables and recalculate Table S12 from local predictions."""
import csv
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TABLES = RESULTS / "publication_tables"
SENS = RESULTS / "input_sensitivity"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    if not columns or not rows or len(set(columns)) != len(columns):
        raise ValueError(f"Missing entries or invalid header in {path.name}")
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Inconsistent row size in {path.name}")
    return columns, rows


def matches(x, y):
    if x == y:
        return True
    try:
        return math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-8)
    except (TypeError, ValueError):
        return False


def compare(reference, generated):
    ca, a = read_csv(reference)
    cb, b = read_csv(generated)
    if ca != cb or len(a) != len(b):
        raise ValueError(f"Columns or row count differ in {generated.name}")
    for index, (left, right) in enumerate(zip(a, b), start=2):
        for field in ca:
            if not matches(left[field], right[field]):
                raise ValueError(f"{generated.name}, row {index}, field {field} differs")
    print(f"OK  {reference.name}  ({len(a)} rows)")
    return b


def check_predictions(metrics):
    _, pred = read_csv(SENS / "predictions_mL_d.csv")
    keys = {(r["date"], r["reactor_id"]) for r in pred}
    if len(pred) != 86 or len(keys) != 86:
        raise ValueError("Expected one prediction per digester and date for 86 observations")
    models = {"Random forest": "RF", "Persistence": "persistence",
              "Rolling-3": "mean_3", "Rolling-7": "mean_7"}
    expected = {(version, model) for version in ("analysed", "published", "rounded")
                for model in models}
    if len(metrics) != len(expected) or {(r["input"], r["model"]) for r in metrics} != expected:
        raise ValueError("Incomplete model comparisons in Table S12")
    for row in metrics:
        prefix = row["input"] + "_"
        obs = [float(r[prefix + "observed"]) for r in pred]
        fitted = [float(r[prefix + models[row["model"]]]) for r in pred]
        errors = [y - yhat for y, yhat in zip(obs, fitted)]
        sse = sum(err**2 for err in errors)
        avg = mean(obs)
        computed = {"n_records": len(obs),
                    "R2": 1 - sse / sum((y - avg)**2 for y in obs),
                    "RMSE_mL_d": math.sqrt(sse / len(obs)),
                    "MAE_mL_d": mean(abs(err) for err in errors)}
        for field, number in computed.items():
            if not matches(row[field], number):
                raise ValueError(f"{row['input']} {row['model']}: {field} differs")
    print("OK  Table S12 recalculated from 86 paired observations")


def main():
    files = ["Table_1", "Table_2"] + [f"Table_S{n}" for n in range(1, 12)]
    for stem in files:
        compare(ROOT / "comparison" / "tables" / (stem + ".csv"), TABLES / (stem + ".csv"))
    metrics = compare(ROOT / "comparison" / "metrics.csv", SENS / "metrics.csv")
    check_predictions(metrics)


if __name__ == "__main__":
    main()
