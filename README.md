# TEMA AIIA NDM MODELS AND INFERENCE

This repository contains the TEMA AIIA Natural Disaster Management(NDM) models and inference scripts built for the **TEMA** project, covering the following computer vision tasks:

* **Fire Segmentation**
* **Burnt Area Segmentation**
* **Smoke Segmentation**
* **Flood Segmentation**

### System Environment

All models and inference pipelines were developed, tested, and validated on the following hardware and software configuration:

* **Operating System:** Ubuntu 20.04.6 LTS
* **GPU Hardware:** NVIDIA RTX A6000


## Overview

* **Data Directories (`input_data/`, `output_data/`)**: Stores raw input media/data and generated inference outputs.
* **Model Modules (`src/models/`)**: Contains task-specific model implementations(`BurntSegmentation`, `FireSegmentation`, `FloodSegmentation`, `SmokeSegmentation`).
* **Model Weights (`src/weights/`)**: Holds weight directories for each task (`BurntSegmentation`, `FireSegmentation`, `FloodSegmentation`, `SmokeSegmentation`).
* **Root Entrypoints (`*_inference.py`)**: Top-level scripts for running inference per task (`burnt_inference.py`, `fire_inference.py`, `flood_inference.py`, `smoke_inference.py`), alongside `requirements.txt` and `README.md`.


## How to Run
To run the inference scripts, clone the repository, create a Conda environment with Python 3.12, and install the required dependencies.

```bash
conda create -n tema_techs python=3.12 -y
```

```bash
conda activate tema_techs && pip install -r requirements.txt
```

Default sample images for each technology are provided in the input_data/ directory. Execute any of the following scripts to run inference; the resulting outputs (including masks and overlay images) will be written to output_data/:

```bash
python burnt_inference.py
python fire_inference.py
python smoke_inference.py
python flood_inference.py
```


## Model Datasets

The primary datasets used across the models are **FLAME2**, **TEMA_AIIA_wildfire**, **TEMA_AIIA_flood**, and **Flood_Master**, distributed as follows:

* **Burnt Area Segmentation:** `TEMA_AIIA_wildfire`
* **Fire Segmentation:** `FLAME2` along with subsets `Ras1`, `Ras2`, `Kahy1`, and `Kahy2` from `TEMA_AIIA_wildfire`
* **Smoke Segmentation:** `FLAME2` along with subsets `Ras1`, `Ras2`, `Kahy1`, and `Kahy2` from `TEMA_AIIA_wildfire`
* **Flood Segmentation:** `Flood_Master` and `TEMA_AIIA_flood`


The **TEMA_AIIA_wildfire**, **TEMA_AIIA_flood**, and **Flood_Master** datasets are available through the [AIIA Public Datasets](https://aiia.csd.auth.gr/auth-aiia-cvml-public-datasets/) repository.


Researchers utilizing any of the datasets in their work are kindly requested to cite the corresponding publication(s) below:

#### TEMA_AIIA_flood and TEMA_AIIA_wildfire Datasets
> Vlachos Evgenios and Zamioudis Alexandros and Apostolidis Apostolos and Siavrakas Michael and Mygdalis Vasileios and Pitas Ioannis, TEMA-AIIA: Two Aerial Drone Image Datasets for Natural Disaster Management. Available at SSRN: https://ssrn.com/abstract=6877525 or http://dx.doi.org/10.2139/ssrn.6877525.


#### Flood_Master Dataset
> A. Gerontopoulos, D. Papaioannou, C. Papaioannidis and I.Pitas, "Real-Time Flood Water Segmentation with Deep Neural Networks", IEEE 25th International Symposium on Cluster, Cloud and Internet Computing Workshops (CCGridW), Tromsø, Norway, pp. 85-91, 2025. https://ieeexplore.ieee.org/abstract/document/11044745

>P. Mentesidis, V. Mygdalis and I.Pitas, “Improve Real-time flood segmentation by encoding and distilling foreground information”, IEEE International Conference on Image Processing (ICIP), Anchorage, Alaska, USA, 13-17 September, 2025. https://doi.org/10.1109/ICIP55913.2025.11084431

>Y. Liang, X. Li, B. Tsai, Q. Chen, and N. Jafari, “V-FloodNet: A video segmentation system for urban flood detection and quantification,” Environmental Modelling & Software, vol. 160, p. 105586, 2023. https://doi.org/10.1016/j.envsoft.2022.105586

>S. Shahane, Roadway Flooding Image Dataset [Dataset]. Kaggle, 2019. [Online]. Available: https://www.kaggle.com/datasets/saurabhshahane/roadway-flooding-image-dataset


#### FLAME2
> Bryce Hopkins, Leo O'Neill, Fatemeh Afghah, Abolfazl Razi, Eric Rowell, Adam Watts, Peter Fule and Janice Coen, FLAME 2: Fire detection and modeLing: Aerial Multi-spectral imagE dataset, https://dx.doi.org/10.21227/swyw-6j78

## License

The source code in this repository is distributed under the **MIT License**.

The **Models (Burnt Area, Fire, Smoke, and Flood):** are based on [PIDNet](https://github.com/xujiacong/pidnet), following the original repository license.


The **Datasets** follow the licenses of their original providers:

- **TEMA_AIIA_wildfire:** Licensed under the terms specified in its [Zenodo repository](https://zenodo.org/records/19048073).
- **TEMA_AIIA_flood:** Licensed under the terms specified in its [Zenodo repository](https://zenodo.org/records/18377521).
- **Flood_Master:** Licensed under the terms specified in its [Zenodo repository](https://zenodo.org/records/11501494).
- **FLAME2:** Licensed under the terms specified in its [GitHub repository](https://github.com/xiwenc1/Flame_2_dataset).


> **Note:** The MIT License applies **strictly** to the inference and utility code in this repository. Users are responsible for complying with the individual licensing terms of the upstream models and datasets.

> **Pre-trained Model Weights (src/weights/):** The pre-trained model weights are excluded from the MIT License and are subject to the licensing terms of the respective datasets on which they were trained (see Model Datasets above). For non-academic or commercial use of weights trained on AIIA datasets, please contact Prof. Ioannis Pitas (pitas@csd.auth.gr).