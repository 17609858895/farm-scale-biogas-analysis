# Farm-scale biogas production

Data and Python code for *Machine learning for retrospective biogas production analysis in livestock-manure biodigesters: data quality and uncertainty assessment*.

**[Download the complete repository as a ZIP](https://github.com/17609858895/farm-scale-biogas-analysis/archive/refs/heads/main.zip)** · [Input files](data/) · [Data sources and processing](DATA_PROVENANCE.md) · [Model results](comparison/tables/Table_1.csv) · [Sensitivity results](comparison/metrics.csv)

## Data

| File | Role |
| --- | --- |
| [Farm-scale_Biodigester.xlsx](data/Farm-scale_Biodigester.xlsx) | Unrounded meter readings used for the main analysis |
| [weather_daily.csv](data/weather_daily.csv) | Daily weather predictors used in all comparisons |
| [Farm-scale_Biodigester_rounded.xlsx](data/Farm-scale_Biodigester_rounded.xlsx) | Later version with rounded cumulative readings |

The main analysis uses the first two files. Keep both workbooks under their supplied names. The scripts read stored measurements directly. There is no need to refresh external links in Excel.

The source dataset is Daniel Mulat (2025), [*Process monitoring and weather datasets on farm-scale biogas digesters*](https://doi.org/10.17632/gk3f363sfg.1), Mendeley Data, version 1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This DOI identifies the source dataset. We will add the article and analysis archive DOIs here when assigned.

### Original measurements for the sensitivity analysis

The original workbook is available from [Mendeley Data, version 1](https://data.mendeley.com/datasets/gk3f363sfg/1). The main analysis runs with the files provided here.

For offline use, extract `Farm-scale Biodigester 2024_Performance.xlsx` from the [source ZIP](https://data.mendeley.com/public-files/datasets/gk3f363sfg/files/128d2bbd-153d-4e99-8430-a49f9c82e03c/file_downloaded) and place it in `results/source/` before running the sensitivity analysis. Keep the workbook unchanged so the input check can verify it.

## Reproduce the results

**Download the repository to your computer and run the analysis locally.** GitHub hosts the code, the two study workbooks, the daily weather data and summary tables. Each run generates its own logs and predictions on your computer.

We tested the analysis on Windows with Python 3.9.21. Install Conda, extract the [ZIP file](https://github.com/17609858895/farm-scale-biogas-analysis/archive/refs/heads/main.zip) to a short path and open a Conda terminal in the directory containing `run.py`. Run the commands below in order.

```shell
conda env create -f environment.yml
conda activate biogas-revision2
python verify_checksums.py
python run.py --preflight-only
python run.py --no-figures
python code/input_sensitivity.py
python verify_outputs.py
```

The first two checks verify the [distributed files and analysis inputs](checksums.sha256), the Python version and the [package versions](requirements.lock.txt). The main calculation reconstructs production rates, fits nine regression models and evaluates the baselines, calibration and uncertainty. It also runs the nested temporal comparison. The sensitivity script refits random forest and recalculates the three baselines for each input version using the same 86 digester–date pairs.

| Output | Supplied result | Reproduced locally |
| --- | --- | --- |
| Tables 1–2 and S1–S11 | [Tables](comparison/tables/) | `results/publication_tables/` |
| Table S12 | [Model and baseline errors](comparison/metrics.csv) | `results/input_sensitivity/metrics.csv` |
| Local checks and run status | Generated on your computer | `evidence/preflight.json` and `evidence/run_status.json` |

To save the console output as a local log, append `> main_run.log 2>&1` to the command `python run.py --no-figures` and `> sensitivity_run.log 2>&1` to `python code/input_sensitivity.py`.

Tables 2 and S8 are supplied reference tables. The output check compares all 14 tables and recalculates R², root mean squared error and mean absolute error from the locally generated predictions. Rates and absolute errors are in mL per day.

## Figures

After the numerical run, generate the figures with the following commands.

```shell
python code/refine_figures.py
python plot_biogas_figures.py --results results --out figures
```

Use the files in `figures/` for Figs. 1–4 and 9 and the files numbered 05–08 in `results/figures/` for Figs. 5–8. The nested analysis writes Fig. S1 to `results/revision2/figures/FigS1_ALE_posthoc/`.

## Interpretation

Random forest was chosen retrospectively for its validation performance. LightGBM had the lowest root mean squared error on the evaluation dates. The comparison with the seven-record mean depends on the input readings. The [sensitivity results](comparison/metrics.csv) report each version separately. These retrospective comparisons do not establish performance on a new farm.

The [MIT licence](LICENSE) covers the study code and documentation. See [data provenance](DATA_PROVENANCE.md) for the data licence and limitations.
