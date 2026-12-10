# Final dataset structure

## 1. Overview

The MODIS–VIIRS Nd record covers 2003–2023. The 2003–2018 segment contains MLP-harmonized MODIS cloud droplet number concentration (Nd), and the 2019–2023 segment contains filtered SNPP VIIRS Nd. The intended coverage is the global ocean, with observations aggregated to 1° × 1° grid cells upstream. The annual files retain individual observation records rather than a dense latitude–longitude–time array.

| Property | Description |
| --- | --- |
| Temporal coverage | 2003–2023 |
| Spatial aggregation scale | 1° × 1° |
| Format | NetCDF4 |
| Organization | One file per year (21 expected files) |
| Dimension | `obs` |
| Compression | zlib, level 4, for data variables |
| Declared convention | CF-1.8 (not independently validated) |

## 2. File naming and data sources

| Period | Filename | Nd variable | Source |
| --- | --- | --- | --- |
| 2003–2018 | `Harmonized_nd_{year}.nc` | `Harmonized_nd` | MODIS with machine-learning harmonization |
| 2019–2023 | `VIIRS_filtered_all_{year}.nc` | `viirs_nd` | SNPP VIIRS |

## 3. Dimensions and variables

Each annual file contains an `obs` dimension of length N, where N is the number of retained observations, and a zero-based observation index. Each file contains six data variables. The two Nd variable names are alternatives, not simultaneous variables in a single file.

| Variable | Dimensions | MODIS dtype | VIIRS dtype | Units | Description |
| --- | --- | --- | --- | --- | --- |
| `Harmonized_nd` | obs | float32 | — | cm-3 | Harmonized MODIS Nd |
| `viirs_nd` | obs | — | float32 | cm-3 | Filtered VIIRS Nd |
| `lat` | obs | float32 | float32 | degrees_north | Latitude |
| `lon` | obs | float32 | float32 | degrees_east | Longitude |
| `Year` | obs | int16 | int16 | — | Calendar year |
| `Day` | obs | int16 | int16 | — | Day of year |
| `Time` | obs | float32 | int16 | HHMM | UTC observation time |
| `obs` | obs | integer (typically int64) | integer (typically int64) | — | Observation index |

Illustrative structure (N varies by year):

```text
Dimensions: obs: N
Coordinates: obs(obs)
Data variables:
    Harmonized_nd(obs) or viirs_nd(obs)
    lat(obs)
    lon(obs)
    Year(obs)
    Day(obs)
    Time(obs)
```

The VIIRS Nd variable additionally declares `coordinates = "lat lon"`; xarray may therefore expose these variables as auxiliary coordinates when decoding the file.

## 4. Time representation

`Day` is the day of year (declared range 1–366). `Time` is a numeric HHMM code, not decimal hours. For example, 55 represents 00:55 UTC and 1330 represents 13:30 UTC. MODIS time is cast to integer before storage as float32. VIIRS decimal hours are rounded to the nearest minute and converted to HHMM (2.2 → 0212, 13.5 → 1330, 8.75 → 0845). Leading zeros are not stored in numeric variables. No combined CF time coordinate is written by these scripts.

## 5. Metadata and quality control

Both segments declare `Conventions = "CF-1.8"` and include `title`, `summary`, `source`, and UTC creation `history` attributes. Latitude and longitude have declared ranges of −90 to 90 and −180 to 180 degrees, respectively. The MODIS Nd variable declares `valid_min = 0` and `valid_max = 9999`. VIIRS Nd declares `valid_min = 0`, `valid_max` equal to the retained data maximum, and a hard-coded `actual_range = [0, 9999]`. Both Nd variables declare `standard_name = "cloud_droplet_number_concentration"`.

The MODIS conversion retains rows with nonnegative predicted Nd and skips empty years. The VIIRS conversion first drops rows with missing values across the original columns, then selects the required variables and retains nonnegative Nd. The VIIRS conversion explicitly disables `_FillValue` for data variables; the MODIS conversion leaves fill-value handling to the backend defaults. Neither conversion applies an additional Nd multiplier.

## 6. Reading the files

```python
import xarray as xr

with xr.open_dataset("Harmonized_nd_2003.nc") as ds:
    print(ds)
    nd = ds["Harmonized_nd"].values

with xr.open_dataset("VIIRS_filtered_all_2019.nc") as ds:
    print(ds)
    nd = ds["viirs_nd"].values
```

## 7. Implementation limitations and verification

This description is based on the supplied conversion code, not inspection of the published NetCDF files. Actual file counts, observation counts, coverage, and CF compliance should be verified against the released files.

- The ocean mask filter in the VIIRS conversion is commented out; ocean-only coverage must be established upstream. The MODIS input directory is named `only_ocean`, but the converter does not independently verify ocean coverage.
- The converters do not perform spatial aggregation or validate coordinate ranges, dates, or finite values. Declared valid ranges are metadata, not evidence of filtering.
- `HHMM` is not a CF-compatible physical time unit. The declared Nd standard name should be checked against the applicable CF standard-name table.
- The VIIRS `actual_range` is hard-coded rather than calculated from the stored values and should be verified or corrected. Rounding a late-night VIIRS time to midnight wraps the hour to zero without advancing the date.
- The two segments differ in Nd variable names and time data types; readers should account for these differences.

See [raw_data.md](./raw_data.md) and [model_training_data.md](./model_training_data.md) for upstream data and training methodology.
