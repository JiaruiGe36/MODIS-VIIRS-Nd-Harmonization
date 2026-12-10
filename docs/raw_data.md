# Raw Data and Preprocessing

This document describes the primary satellite datasets, auxiliary meteorological datasets, spatial aggregation method, and quality-control criteria used to construct the harmonized MODIS–VIIRS cloud droplet number concentration (Nd) dataset.

## 1. Primary satellite datasets

The primary input and reference datasets used in this study are:

| Dataset | Instrument / platform | Role |
| --- | --- | --- |
| `MYD06_L2` | MODIS / Aqua | Cloud property retrievals used to derive historical MODIS Nd. |
| `CLDPROP_L2_VIIRS_SNPP` | VIIRS / Suomi NPP | Cloud property retrievals used to derive VIIRS Nd and provide the reference for MODIS–VIIRS harmonization. |

Both products provide satellite-derived cloud properties used in Nd retrieval and preprocessing. VIIRS serves as the reference sensor for harmonization rather than an independent ground-truth measurement of Nd.

## 2. Auxiliary meteorological datasets

Two additional meteorological datasets are used to support Nd retrieval and preprocessing:

| Dataset | Spatial resolution | Temporal resolution |
| --- | --- | --- |
| National Centers for Environmental Prediction (NCEP) Final (FNL) atmospheric analysis | 1° × 1° | 6-hourly |
| National Oceanic and Atmospheric Administration (NOAA) sea surface temperature (SST) dataset | 0.25° × 0.25° | Daily |

The atmospheric and SST data are used as auxiliary inputs for Nd retrieval and preprocessing (Kalnay et al., 1996; Reynolds et al., 2007, as cited in the study).

## 3. Nd retrieval and spatial aggregation

The retrieved Nd values are aggregated onto a 1° × 1° grid using the convective-core method described by Zhu et al. (2018). This approach estimates grid-cell Nd by averaging the Nd values of cloud pixels with cloud optical thickness (τ) above the 90th percentile within each grid cell. These pixels represent approximately the optically thickest 10% of cloud pixels and are selected to best approximate adiabatic cloud conditions.

To improve the reliability of the aggregated Nd estimates, pixels with a relative uncertainty in cloud effective radius exceeding 10% are excluded before averaging.

## 4. Quality control and filtering

The following quality-control criteria are applied during spatial aggregation and preprocessing (Grosvenor et al., 2018):

| Criterion | Requirement |
| --- | --- |
| Cloud optical thickness (τ) | Above the grid-cell 90th percentile for convective-core aggregation. |
| Relative uncertainty in cloud effective radius | ≤ 10% for retained pixels. |
| Grid-cell mean solar zenith angle | ≤ 65°. |
| Fraction of mixed-phase or ice-cloud pixels relative to all cloud pixels in a grid cell | ≤ 1%. |

Grid cells exceeding the solar zenith angle or mixed-phase/ice-cloud fraction thresholds are excluded. After applying these criteria, the retained scenes are predominantly composed of liquid-phase clouds.

## 5. Role of auxiliary datasets and scope of the pipeline

The NCEP FNL atmospheric data and NOAA SST data are used exclusively as auxiliary inputs for Nd retrieval and preprocessing. Neither dataset is used as a predictor in the multilayer perceptron (MLP) harmonization model.

The released processing pipeline starts from precomputed Nd retrievals and associated cloud properties. The upstream retrieval and convective-core aggregation procedures described here provide the scientific context for these inputs; they are not fully implemented in the released pipeline scripts.

For subsequent processing steps, see [run_order.md](../run_order.md). For software dependencies and environment configuration, see [environment_notes.md](../environment_notes.md).

## References

The author–year citations used in this document correspond to the references in the accompanying manuscript:

- Zhu et al. (2018): convective-core aggregation method.
- Grosvenor et al. (2018): Nd retrieval and quality-control methodology.
- Kalnay et al. (1996): atmospheric data reference cited in the study.
- Reynolds et al. (2007): daily SST dataset.
