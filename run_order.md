# Pipeline execution order

This guide describes the released Python workflow for MODIS–VIIRS cloud droplet number concentration (Nd) harmonization. Run commands from the repository root. Paths below are examples; replace them with local data locations.

## 1. Environment and input preparation

Configure the reference Python 3.9.18 / PyTorch 2.0.1 environment following [environment_notes.md](./environment_notes.md) and [requirements.txt](./requirements.txt).

The scripts require precomputed Nd retrievals and associated cloud properties, rather than raw satellite Level-2 files. Prepare the following inputs:

| Directory (example) | Contents |
| --- | --- |
| `data/modis_collocation/` | `MODISMat_<year>.csv`, with a saved CSV index column |
| `data/viirs/<year>/` | VIIRS MATLAB files containing the `results` array in the schema expected by script 01 |
| `data/modis_filtered/` | `MODIS_Filtered_<year>.csv`, 2003–2018 |
| `data/matched/` | Paired annual CSV files produced by script 01 or equivalent archived inputs |
| `lib/` | Released model weights and fitted scalers |

For collocation, MODIS inputs require `lat`, `lon`, `Time` (UTC HHMM), `Julian_day` (one-based day of year), and `nd21_90`. Retain the model predictors, `ocean_mask`, and `Day` (required for the 2017 evaluation) in the MODIS input as well. Script 01 reads the first CSV column as an index; do not supply an index-free file without adapting that reader. VIIRS time is expressed in decimal hours in the input schema. Preserve the row correspondence of the paired output files.

## 2. Step 01 — Preprocessing and collocation

Script: [`pipeline/01_preprocessing.py`](./pipeline/01_preprocessing.py)

Filter precomputed VIIRS retrievals, identify ocean observations, and collocate MODIS and VIIRS observations. Run for each year required by training and analysis (2012–2018, including the independent test year 2017).

```bash
for year in {2012..2018}; do
    python pipeline/01_preprocessing.py \
        --year "$year" \
        --modis-file "data/modis_collocation/MODISMat_${year}.csv" \
        --viirs-dir "data/viirs/${year}" \
        --output-dir data/matched \
        --workers 1 || exit 1
done
```

The loop uses Bash. The default MATLAB file pattern is `**/*.mat`; use `--viirs-pattern` to change it. Each worker loads the MODIS input, so increase `--workers` only when sufficient memory is available. The optional `--ocean-only` filters VIIRS before matching; the example retains the default behavior, leaving paired ocean filtering to scripts 02 and 04. MODIS ocean flags must be supplied upstream.

Outputs: `MODIS_matched_all_<year>.csv` and `NPP_matched_all_<year>.csv`. Keep the two files in identical row order. Scripts 02 and 04 also accept the archived `MODIS_matched_<year>.csv` / `NPP_matched_<year>.csv` naming convention. Avoid keeping competing versions of the same annual pair in one directory because file selection priorities differ between analyses.

## 3. Step 02 — Model training and independent evaluation

Script: [`pipeline/02_model_training.py`](./pipeline/02_model_training.py)

```bash
python pipeline/02_model_training.py \
    --data-dir data/matched \
    --test-data-dir data/matched \
    --output-dir results/trained_model \
    --years 2012 2013 2014 2015 2016 2018 \
    --batch-size 2048 --epochs 20000 --lr 0.0001 \
    --patience 10 --seed 42 --device auto
```

The MLP uses seven predictors in this order: `nd21_90`, `satZ`, `solZ`, `lat`, `lon`, `tau90`, `re21_90`. Its hidden layers contain 256, 128 and 64 units. The target is VIIRS `nd21_90`. The script applies paired ocean filtering, an 80/20 random training/validation split, training-only scaler fitting, cosine-latitude-weighted MSE, and early stopping. No additional multiplicative Nd adjustment is applied.

The independent 2017 evaluation includes all valid paired observations and a subset excluding March, June, September and December. Do not include 2017 in `--years` when reproducing the independent evaluation.

Outputs in `results/trained_model/`:

- `best_model.pth`, `x_scaler.save`, `y_scaler.save`
- `train_metrics.csv`, `training_config.json`
- `four_dataset_eval_mlp_7feat.png`, `evaluation_metrics.csv`, `evaluation_config.json`

Use `--device cpu` or an available GPU such as `--device cuda:0` if needed. `--skip-evaluation` disables the independent evaluation. The example saves retrained artifacts separately to avoid overwriting the released files in `lib/`.

## 4. Step 03 — Historical MODIS harmonization

Script: [`pipeline/03_harmonization.py`](./pipeline/03_harmonization.py)

```bash
python pipeline/03_harmonization.py \
    --data-dir data/modis_filtered \
    --model-dir lib \
    --output-dir results/harmonized_csv \
    --start-year 2003 --end-year 2018 \
    --batch-size 2048 --device auto --ocean-only
```

Use the released model and both scalers from `lib/` to apply the published checkpoint. To use a newly trained model instead, change `--model-dir` to `results/trained_model` in both steps 03 and 04. Do not mix artifacts from different training runs.

The historical input files must contain all seven predictors, `Year`, `Day`, `Time`, and (when using `--ocean-only`) `ocean_mask`. `Time` must be UTC HHMM and `Day` must be one-based day of year for subsequent NetCDF conversion. These historical files are separate inputs, not the collocated CSV outputs of step 01. If they are already ocean-filtered and have no mask column, omit `--ocean-only` only after verifying that condition.

Output: `Model_<year>.csv` for 2003–2018, containing `predicted_nd`, coordinates, date/time fields and original predictors. No additional Nd scaling is applied.

## 5. Step 04 — Spatial and interannual analysis

Script: [`pipeline/04_analysis.py`](./pipeline/04_analysis.py)

```bash
python pipeline/04_analysis.py \
    --data-dir data/matched \
    --test-data-dir data/matched \
    --model-dir lib \
    --output-dir results/analysis \
    --batch-size 2048 --device auto
```

This step uses paired annual observations for every year from 2012 through 2018 and the model/scalers. It does not require the historical CSV output of step 03. The 2017 spatial comparison uses 1° × 1° grids and percentage differences relative to VIIRS. Annual means are cosine-latitude-weighted means of valid collocated observations, not equal-area means of annual grid cells.

Outputs:

- `Nd_2x2_comparison_2017.png`
- `Nd_2017_grids.npz`
- `annual_mean_nd_2012_2018.png`
- `annual_mean_nd_2012_2018.csv`

Cartopy may need Natural Earth data on first use.

## 6. Step 05 — NetCDF conversion

Script: [`pipeline/05_data_format.py`](./pipeline/05_data_format.py)

```bash
python pipeline/05_data_format.py \
    --input-dir results/harmonized_csv \
    --output-dir results/netcdf \
    --start-year 2003 --end-year 2018
```

The input must already be ocean-filtered. The script removes negative and non-finite predicted Nd, validates geographic and temporal fields, normalizes longitude, and writes compressed NetCDF4 files with CF-oriented metadata and a decoded UTC time coordinate.

Output: `Harmonized_nd_<year>.nc` for 2003–2018. Variables include `Harmonized_nd` (cm-3), `lat`, `lon`, `Year`, `Day`, `Time`, and `time`, indexed by `obs`. This is an observation-based representation, not a regular latitude–longitude grid. No spatial aggregation is performed. Check the generated files with a CF compliance checker before publication.

## 7. Execution alternatives and scope

- Full model reproduction: run 01 and 02, then 03 and 04 using the same newly trained artifacts, followed by 05 after 03.
- Apply the released model: skip 02 if the three released artifacts are available. Run 03 and 05 for historical harmonization; run 04 separately if paired data are available. Step 01 can be skipped when the required paired inputs already exist.
- Steps 03 and 04 are independent once their respective inputs and model artifacts are available. Step 05 depends on step 03.

The five scripts cover collocation of precomputed retrievals, model training and evaluation, historical MODIS harmonization, selected analyses, and historical NetCDF conversion. They do not implement upstream raw satellite Nd retrieval, preparation of all historical filtered inputs, or conversion of the 2019–2023 VIIRS continuation. Those procedures must be documented or supplied separately to reproduce the complete 2003–2023 dataset. See the repository README and dataset documentation for the published product scope.

## 8. Reproducibility checks

Confirm the input versions, annual file completeness, row alignment of paired observations, predictor order, ocean filtering, and model/scaler provenance before running. Record the software environment, command-line arguments and training configuration. Compare the generated metrics and figures against the published results. Fixed random seeds improve repeatability but do not guarantee bitwise-identical GPU training across hardware and software configurations. The commands in this guide have been checked against the released script interfaces; end-to-end execution on the original research data has not been verified here.
