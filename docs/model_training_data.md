# Model training data and methodology

This document describes the input and target variables, construction of collocated samples, dataset partitioning, and training strategy for the MODIS–VIIRS Nd harmonization model. For upstream retrieval and filtering, see [raw_data.md](./raw_data.md).

## 1. Model inputs and output

The multilayer perceptron (MLP) uses seven MODIS-derived predictors and VIIRS-derived cloud droplet number concentration (Nd) as the regression target. Both sensors' retrievals are aggregated onto 1° × 1° grid cells using the convective core method (Zhu et al., 2018).

**Table 1. Data used in the model.**

| Data used | Variable | Units | Data source | Horizontal resolution |
| --- | --- | --- | --- | --- |
| Model input | Longitude (`lon`) | ° | MYD06_L2 | 1° × 1° |
| Model input | Latitude (`lat`) | ° | MYD06_L2 | 1° × 1° |
| Model input | Solar zenith angle (`solZ`) | ° | MYD06_L2 | 1° × 1° |
| Model input | Satellite zenith angle (`satZ`) | ° | MYD06_L2 | 1° × 1° |
| Model input | Cloud optical thickness (`tau90`, τ) | Dimensionless | MYD06_L2 | 1° × 1° |
| Model input | Cloud droplet effective radius (`re21_90`, re) | μm | MYD06_L2 | 1° × 1° |
| Model input | Cloud droplet number concentration (`nd21_90`, Nd) | cm⁻³ | MYD06_L2 | 1° × 1° |
| Model output (training target) | Cloud droplet number concentration (`nd21_90`, Nd) | cm⁻³ | CLDPROP_L2_VIIRS_SNPP | 1° × 1° |

The predictor order used by the released training script is:

```python
['nd21_90', 'satZ', 'solZ', 'lat', 'lon', 'tau90', 're21_90']
```

Nd is derived from the satellite cloud retrievals rather than supplied as a native Level-2 Nd variable. NCEP and NOAA SST are auxiliary inputs to retrieval and preprocessing, not MLP predictors. No additional multiplicative adjustment is applied to MODIS Nd in the released training pipeline. The model predicts Nd on a VIIRS-consistent scale; VIIRS is the reference sensor, not an independent ground-truth measurement.

## 2. Construction of collocated samples

The sample dataset spans 2012–2018, excluding 2017 from training and validation. MODIS and VIIRS Nd retrievals are first aggregated using the convective core method (Zhu et al., 2018). The sample size is determined by the number of valid collocated observations.

Collocation is performed on a daily basis using a KD-tree nearest-neighbor search in combined latitude–longitude–time space. For each MODIS observation, the nearest VIIRS candidate is identified. The manuscript specifies the following acceptance criteria:

| Criterion | Threshold |
| --- | --- |
| Absolute latitude difference | ≤ 0.2° |
| Absolute longitude difference | ≤ 0.2° |
| Absolute observation-time difference | ≤ 30 min |
| Ocean screening | Completely ocean within a 0.5° buffer |

Invalid observations are excluded before model training. The released training script retains pairs for which both sensors have a true ocean-mask flag and the required predictors and target are valid.

**Implementation note:** The current [preprocessing script](../pipeline/01_preprocessing.py) uses strict inequalities (`< 0.2°` and `< 30 min`) rather than the inclusive thresholds stated in the manuscript. Its VIIRS ocean mask checks the four corners of a nominal 1° scene; this is a proxy for complete ocean coverage, not an exhaustive check of every location within the cell. The manuscript and production implementation should be reconciled before publication. The KD-tree uses latitude and longitude in degrees and time in minutes without rescaling; the thresholds are applied after nearest-neighbor selection.

## 3. Training, validation, and test datasets

| Dataset | Years | Selection |
| --- | --- | --- |
| Training | 2012–2016 and 2018 | 80% of valid collocated samples |
| Validation | 2012–2016 and 2018 | Remaining 20% of valid collocated samples |
| Independent temporal test | 2017 | Full-year valid collocated observations |

The training and validation sets are obtained by randomly splitting the pooled samples at an 8:2 ratio. The released script uses random seed 42. Feature and target standardization parameters are fitted on the training subset only and subsequently applied to validation and test samples. The 2017 observations are excluded from model fitting and validation-based early stopping.

## 4. Model architecture and training

An MLP with three hidden layers containing 256, 128, and 64 neurons, respectively, is adopted (Lara-Benítez et al., 2021). The released model uses ReLU hidden-layer activations and a single regression output.

```text
7 input features → 256 → 128 → 64 → 1 predicted Nd
```

Mean squared error (MSE) with cosine-latitude weighting is used to reduce the disproportionate influence of high-latitude observations associated with the smaller surface areas of latitude–longitude grid cells. For a batch of standardized target values, the loss is

$$
L = \\frac{\\sum_i w_i(\\hat{y}_i-y_i)^2}{\\sum_i w_i}, \\qquad w_i=\\max(\\cos(\\phi_i),10^{-3}),
$$

where $\\phi_i$ is the MODIS observation latitude in radians. The weight floor reflects the released implementation. This is a sample-weighted loss, not an explicit equal-area gridding procedure.

The Adam optimizer (Kingma and Ba, 2017) is used to optimize the model parameters. Validation performance is monitored after each epoch, and early stopping is used to mitigate overfitting. The manuscript reports training for over 200 epochs; the actual stopping epoch depends on the validation history.

| Training setting | Released script default |
| --- | --- |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Batch size | 2048 |
| Maximum epochs | 20000 |
| Early stopping patience | 10 epochs |
| Random seed | 42 |

After training, the full-year 2017 dataset is used for independent temporal evaluation. The training script also supports an additional 2017 evaluation excluding March, June, September, and December. The reported evaluation metrics include RMSE and R².

## 5. Related scripts and files

- [01_preprocessing.py](../pipeline/01_preprocessing.py): filtering and collocation.
- [02_model_training.py](../pipeline/02_model_training.py): model fitting, validation and independent evaluation.
- `lib/best_model.pth`: trained model parameters.
- `lib/x_scaler.save` and `lib/y_scaler.save`: fitted predictor and target standardization parameters.
- [run_order.md](../run_order.md): execution commands and file requirements.
- [environment_notes.md](../environment_notes.md): software environment.

## 6. References

Author–year citations follow the manuscript: Zhu et al. (2018); Lara-Benítez et al. (2021); Kingma and Ba (2017). Consult the manuscript bibliography for complete bibliographic information.
