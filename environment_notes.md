# Environment notes

## 1. Reference software environment

The following environment was recorded from the Linux research server for the MODIS–VIIRS Nd harmonization project.

| Component | Version |
| --- | --- |
| Operating system | Linux |
| Python | 3.9.18 |
| pip | 22.1.2 |
| PyTorch | 2.0.1 |
| CUDA version reported by PyTorch | 11.7 |

The CUDA version refers to the PyTorch build, not necessarily the system CUDA toolkit. GPU model, driver version and CUDA availability were not recorded in the supplied environment report.

## 2. Core Python dependencies

| Package | Version | Purpose |
| --- | --- | --- |
| numpy | 1.24.4 | Numerical computation |
| pandas | 2.2.1 | Tabular data processing |
| scipy | 1.11.4 | MATLAB file reading and spatial matching |
| torch | 2.0.1 | MLP training and inference |
| scikit-learn | 1.3.0 | Standardization and evaluation |
| joblib | 1.2.0 | Scaler serialization |
| matplotlib | 3.8.0 | Scientific visualization |
| Cartopy | 0.22.0 | Geographic visualization |
| global-land-mask | 1.0.0 | Land–ocean masking |
| tqdm | 4.65.0 | Progress reporting |
| xarray | 2023.6.0 | Dataset construction |
| netCDF4 | 1.6.2 | NetCDF input/output |

## 3. Environment setup

From the repository root, create an isolated environment:

```bash
conda create -n modis_viirs_nd python=3.9.18 pip=22.1.2
conda activate modis_viirs_nd
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements.txt
```

For CPU-only execution, replace the PyTorch installation command with:

```bash
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu
```

GPU execution requires a compatible NVIDIA driver. Cartopy may require access to Natural Earth geographic data when producing maps for the first time.

## 4. Model artifacts

The `lib/` directory contains the trained model (`best_model.pth`) and fitted input and target scalers (`x_scaler.save` and `y_scaler.save`). Use the same feature order and preprocessing as in model training. Matching the recorded scikit-learn and joblib versions is recommended for loading the serialized scalers. Only load trusted model artifacts.

## 5. Pipeline execution

See [run_order.md](./run_order.md) for the execution sequence and script arguments. Input data paths and output directories must be configured for the local system. CPU or GPU execution can be selected using the device arguments of the relevant scripts.

## 6. Environment verification

```bash
python --version
python -m pip check
python -c "import numpy, pandas, scipy, torch, sklearn, joblib, matplotlib, cartopy, global_land_mask, tqdm, xarray, netCDF4; print('Core imports successful')"
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

## 7. Reproducibility limitations

The listed versions are taken from the supplied server environment report. The requirements file pins direct project dependencies, not every transitive dependency or system library. The installation commands are proposed reconstruction instructions and have not been tested in a clean environment. End-to-end reproduction of the dataset and figures has not been verified here. CPU/GPU hardware, numerical libraries and driver differences may affect numerical reproducibility.
