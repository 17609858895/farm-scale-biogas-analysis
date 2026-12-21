# Data sources and processing

## Source

Daniel Mulat (2025). [*Process monitoring and weather datasets on farm-scale biogas digesters*](https://data.mendeley.com/datasets/gk3f363sfg/1). Mendeley Data, version 1. DOI [10.17632/gk3f363sfg.1](https://doi.org/10.17632/gk3f363sfg.1). The source data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite the original dataset when reusing the measurements.

## Measurement records

The main analysis uses an author-supplied derivative with changes to dates, digester temperature and cumulative readings. Ambiguous dates were interpreted in light of the sequence of visits and entries for the other digesters. Cumulative readings were considered within meter segments because a meter replacement can reset the counter. A separate version rounds cumulative readings to integers.

The original field records needed to verify every change independently were unavailable. The evaluation period was known during preparation of the analytical data. The three input versions allow readers to assess how the choice of readings affects the comparison with the baselines. A prospective assessment would require new observations.

The scripts reconstruct mean daily production from successive accepted readings and the elapsed time between visits. They account for meter exchanges and use ambient temperature for the volume adjustment. The [daily weather file](data/weather_daily.csv) contains the meteorological predictors matched by date. The same file is used for all three input versions.

## Workbook integrity

The two Excel files in this repository omit local directory information and printer settings and retain only the file name for an existing workbook link. These changes affect file hashes. The four digester sheets in each workbook omit the derived columns “Daily Biogas (mL)” and “Daily Biogas at STP (mL)”. Formulas that used these columns now calculate the same quantities from the meter readings and temperature. The recorded measurements are unchanged. The analysis does not access the linked workbook.

[checksums.sha256](checksums.sha256) gives the SHA-256 digests for the files distributed here. The [source dataset](https://doi.org/10.17632/gk3f363sfg.1) provides the original publication files. The original process workbook has SHA-256 `fbdd44fba2fae3dfa4de6ddd01781ffa0d9f03b05118db2f94e57af154787064`.

## Reference tables

[Table 2](data/Table_2_literature_comparison.csv) summarises the studies cited in the manuscript. [Table S8](data/Table_S8_issue_time_availability.csv) describes predictor availability. The two tables are supplied with the code and copied to the results directory during the analysis.
