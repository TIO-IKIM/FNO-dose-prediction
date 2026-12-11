# FNO-dose-prediction
FiLM-Conditioned 3D Fourier Neural Operators for Range-Shifter-Aware Pencil-Beam Proton Dose Prediction


## Overview

This repository provides the PyTorch implementation of **FiLM-FNO**, a Feature-wise Linear Modulation-conditioned 3D Fourier Neural Operator surrogate for single-pencil-beam proton therapy dose calculation with upstream range-shifter (RS) awareness. Given a volumetric input tensor on a spot-centric Beam's-Eye-View (BEV) grid ($1.5\text{ mm}$ isotropic spacing, $96 \times 96 \times 336\text{ mm}^3$) — comprising the planning CT stopping power ratio map ($\mathbf{S}$), analytical residual water-equivalent path length ($\mathbf{W}$), and transverse radial distance ($\mathbf{R}$) — alongside a six-element beamline and nozzle-geometry vector $\mathbf{p} = [E, \text{WET}_{\text{RS}}, z_{\text{RS}}, \sigma, z_{\text{snout}}, z_{\text{origin}}]^T$, the network predicts the 3D relative physical dose distribution $\hat{\mathbf{D}}$ (normalized to the 99.9th-percentile Monte Carlo reference dose) in a single end-to-end differentiable forward pass.

The backbone combines a global 3D spectral FNO branch, a local three-level 3D U-Net branch, and a weighted identity skip connection across four layers, dynamically modulated at each layer by channel-wise affine transformations ($\boldsymbol{\gamma}^{(l)}, \boldsymbol{\beta}^{(l)}$) predicted from $\mathbf{p}$. To benchmark performance against an established deep learning dose engine, this repository also integrates the **Dose Transformer Algorithm (DoTA)** baseline (`configs/requirements_dota.yaml`, operating on a $24 \times 24 \times 150$ grid at $2.0\text{ mm}$ spacing) alongside standardized evaluation pipelines for voxel-wise high-dose $\text{MAE}_{>50\%}$, masked 3D SSIM, distal $R_{80}$ range accuracy, and 3D volumetric $\Gamma$ index analysis across heterogeneous (All-Data) and range-shifter-free (Non-RS) clinical cohorts.


## Repository Structure

```text
FNO-dose-prediction/
├── checkpoints/                     # Saved model weights and training checkpoints (auto-generated)
├── configs/
│   ├── config_example.yaml          # Template for dataset paths, grid geometry, and hyperparameters
│   ├── requirements_FNO.yaml        # Conda environment specification for FiLM-FNO (PyTorch)
│   └── requirements_dota.yaml       # Conda environment specification for DoTA baseline (TensorFlow)
├── data/
│   ├── CT_calibration/              # Stoichiometric HU-to-SPR lookup tables
│   └── cache/                       # Cached preprocessed BEV stopping-power tensors (auto-generated)
├── dota-main/                       # Adapted Dose Transformer Algorithm (DoTA) baseline
│   ├── src/                         # Core DoTA model architecture and training routines
│   ├── utils/                       # Baseline data helpers and grid utilities
│   ├── converted_data/              # Cached HDF5 volumes resampled to 2.0 mm DoTA grid (auto-generated)
│   ├── convert_npy_to_h5_sorted.py  # Converts BEV data into DoTA-compatible HDF5 format (before training)
│   ├── train_dota.py                # Fine-tunes DoTA on identical patient-level splits (convert_npy_to_h5_sorted.py needed)
│   ├── inference.py                 # Generates DoTA test-cohort dose predictions
│   ├── inference_speed.py           # Benchmarks XLA-compiled DoTA latency and VRAM
│   └── overall_metrics.py           # Computes best median worst examples according to FNO (../evaluation/prepare_overall_metrics.py needed)
├── evaluation/                      # Cohort evaluation, bootstrap CI, and publication plotting scripts
├── functions/
│   ├── data_loading.py              # DICOM/S3 loading, BEV resampling, and beamline metadata extraction
│   ├── dose_distribution_cut.py     # PyTorch Dataset with on-the-fly R and residual WEPL synthesis
│   ├── training_functions.py        # Training epoch, validation, and checkpointing routines
│   └── evaluation.py                # High-dose MAE, masked 3D SSIM, R80 range, and 3D Gamma metrics
├── model/
│   └── general_model.py             # 4-layer 3D FNO + 3D U-Net + FiLM architecture and weighted MSE loss
├── results/                         # Model predicted doses and evaluation CSVs (auto-generated)
├── LICENSE
├── main.py                          # Main entry point for training and validating FiLM-FNO
└── README.md
```


## Prerequisites

* **Software & Hardware:** [Conda](https://docs.conda.io/en/latest/miniconda.html) (or Mamba) and an NVIDIA GPU with CUDA support ($\ge 12\text{ GB}$ VRAM for batched inference; $\ge 40\text{–}80\text{ GB}$ VRAM for full 200-epoch training).
* **Input Data:** Planning CT, RT Structure Set, RT Ion Plan, and Monte Carlo reference dose distributions in DICOM format (accessible via an S3-compatible MinIO object store).
* **DoTA Pre-Trained Weights:** Publicly released pre-trained weights for the 12.6M-parameter [Dose Transformer Algorithm (DoTA)](https://github.com/opastorserrano/dota) required when fine-tuning the baseline (`dota-main/train_dota.py`)[cite: 6].

## Environment Setup

Two separate Conda environments are provided to isolate the PyTorch-based FiLM-FNO pipeline from the TensorFlow-based DoTA baseline.

### Main Environment (`configs/requirements_FNO.yaml`)
Use this environment for data preprocessing, FiLM-FNO training, inference, and all cohort-level evaluation and plotting scripts:

```bash
conda env create -f configs/requirements_FNO.yaml
conda activate FNO
```

### Baseline Environment (`configs/requirements_dota.yaml`)
Use this environment for DoTA fine-tuning, and baseline inference (dota-main/):

```bash
conda env create -f configs/requirements_dota.yaml
conda activate dota
```


## Configuration

All dataset paths, MinIO/S3 credentials, BEV grid parameters, and training settings are documented inline in `configs/config_example.yaml`.

Create your local configuration file before running the pipeline (do not commit `config.yaml` with credentials):

```bash
cp configs/config_example.yaml config.yaml
```

Update config.yaml with your local storage paths, MinIO/S3 endpoint credentials, and desired experimental setup.

## Usage

### Running the Main Pipeline (FiLM-FNO)

Activate the FiLM-FNO environment (`FNO`) and run training/validation using your local `config.yaml`:

```bash
conda activate FNO
python main.py 
cd evaluation

# save metric results in results/
python inference.py
cd ..
```

* **Data Caching:** On the first run, `functions/data_loading.py` resamples DICOM CT volumes onto the spot-centric BEV grid ($64 \times 64 \times 224$ at $1.5\text{ mm}$ spacing) and caches the stopping-power ratio ($\mathbf{S}$) tensors in `data/cache/`. Radial distance ($\mathbf{R}$) and residual WEPL ($\mathbf{W}$) tensors are synthesized on the fly during training and inference.
* **Outputs:** Model checkpoints, test-set predictions, and evaluation metrics are saved under `checkpoints/`.

### Running the Baseline (DoTA)

The DoTA baseline requires converting the cached BEV data into $2.0\text{ mm}$ isotropic HDF5 volumes ($24 \times 24 \times 150$) before training:

```bash
cd dota-main

# 1. Convert cached BEV volumes to DoTA-compatible HDF5 format
conda activate FNO
python convert_npy_to_h5_sorted.py

# 2. Fine-tune DoTA on the identical patient-level splits
conda activate dota
python train_dota.py

# save metric results in results/
python inference.py
cd ..
```

### Running the evaluation code

Once test-set inference has been completed for both models, generate the bootstrap confidence intervals, cohort boxplots, and best/median/worst spatial comparisons:

```bash
conda activate FNO
cd evaluation

# 1. Compute 95% bootstrap confidence intervals
python bootstrapping.py

# 2. Generate cohort-level metric boxplots
python boxplots.py

# 3. Extract best, median, and worst test cases according to FiLM-FNO
python prepare_overall_metrics.py

# 4. Generate aligned best, median, and worst comparisons for DoTA
conda activate dota
cd ../dota-main
python overall_metrics.py
cd ..
```


## Acknowledgements & Baseline Attribution

* **Baseline Implementation:** The `dota-main/` directory adapts the official [Dose Transformer Algorithm (DoTA)](https://github.com/opastorserrano/dota) implementation by Pastor-Serrano and Perkó (*Physics in Medicine & Biology*, 2022).
* **Funding:** This work was supported by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) GRK 3043 (AMTEC-PRO, Project No. 527826293), the Cancer Research Center Cologne Essen (CCCE), and KITE (Plattform für KI-Translation Essen, REACT-EU).

## License

This project is licensed under the MIT License — see the `LICENSE` file for details.