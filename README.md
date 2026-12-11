# MODIS-VIIRS-Nd-Harmonization
# Overview
This repository contains the source code used to build a harmonized global ocean cloud droplet number concentration (Nd) record based on MODIS and VIIRS satellite observations.
The harmonization framework employs a multilayer perceptron (MLP) to reduce the systematic differences between MODIS- and VIIRS-retrieved Nd, thereby improving the temporal consistency of the combined satellite record.

# Dataset availability
The MODIS-VIIRS-Nd harmonized dataset is publicly available on Zenodo:  
Dataset version: v4  
Temporal coverage: 2003–2023  
Spatial coverage: Global ocean  
Spatial resolution: 1°×1°  
Data format: NetCDF  
Dataset DOI: https://doi.org/10.5281/zenodo.24974832  
Version 4 of the dataset chooses to transition to VIIRS observations in 2019 and thereafter, in order to avoid errors in MODIS-retrieved Nd caused by instrument aging in the later stages of the mission, while switching the data before satellite drift occurs.  
The dataset and source code are maintained as independent research outputs.  

# Repository Structure
pipeline/: Main runnable Python scripts representing the canonical Harmonization workflow.  
lib/: Trained model (.pth) and the data normalization parameters used during training(.save).  
docs/: Raw data sources, description of the variables used, and description of the final files.    
run_order.md: Recommended execution order of the pipeline scripts.  
environment_notes.md: Dependencies and guidance for configuring the runtime environment.  

# Workflow file descriptions
01_preprocessing.py: Nd data filtering and matching.

02_model_training.py: MLP architecture, model training, and evaluation.

03_harmonization.py: Model inference and generation of the harmonized Nd dataset.

04_analysis.py: Analysis of spatial distribution and interannual variability trends.

05_data_format.py: Conversion of processed data to NetCDF format.

# Getting Started
Before running the pipeline:

1. Obtain the required input datasets from their original data providers.  
2. Configure the Python environment according to `environment_notes.md`.
3. Update the input and output paths in the relevant scripts to match your local computing environment.
4. Follow the recommended execution order provided in `run_order.md`.
5. Refer to the documentation in for stage-specific input and output requirements `docs/`.  

The workflow is designed for large-scale satellite and reanalysis datasets. Computational and storage requirements depend on the temporal coverage and volume of the input data.

# Used Datasets
The main input and reference datasets used in this study include:
1. MODIS MYD06_L2
2. VIIRS CLDPROP_L2_VIIRS_SNPP

In addition, this study uses the following two datasets to assist in filtering during data preprocessing:
1. NCEP
2. NOAA SST

# Citation
If you use harmonized dataset or its associated dataset in your research, please cite the corresponding ESSD publication, dataset, and software release, as appropriate.  
Ge, J., Zhu, Y., Liu, J., Wang, Y., Zheng, B., Rosenfeld, D., Wang, M., Zheng, Y., & Shi, J. (2026). Harmonized MODIS-VIIRS Global Ocean Cloud Droplet Number Concentration Long-Term Dataset [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.24974832  

# License
The source code in this repository is distributed under the MIT License.   

# Acknowledgements
We acknowledge the teams of VIIRS, MODIS, NCEP and NOAA for providing the datasets used in this study. 
