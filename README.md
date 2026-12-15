# CellKAFC

Biological-Prior-Guided Conditional Flow Matching for Single-Cell Perturbation Prediction

CellKAFC predicts single-cell gene-expression responses to unseen genetic and chemical interventions. Perturbation screens measure control and treated cell populations separately, leaving no cell-level correspondence. The model uses information about each intervention to transport control cells into a predicted treated population.

## Overview

CellKAFC combines biological priors, conditional flow matching, and residual mean correction. It uses scGPT, coexpression-graph, and ESM2 features for genetic interventions, and molecular-structure, drug-target, and external response features for drugs. Source-specific adapters and a learned router combine the features available for each intervention.

The model separates each control cell's background from its perturbation effect in a PCA–ICA representation. A conditional flow updates the effect coordinates, and a decoder maps that change back to gene expression. A pair term handles two-component interventions. Finally, a similarity-weighted correction uses residuals from training conditions to adjust the predicted population mean.

The accompanying manuscript evaluates Norman Additive, Norman Holdout, Replogle RPE1, and ComboSciPlex (COM). This repository provides the core CellKAFC model, training and prediction functions, and final settings for these protocols. It does not include expression datasets, frozen prior features, trained checkpoints, or scripts that reproduce the manuscript tables directly.

## Model architecture

![CellKAFC model overview](figures/CellKAFC_model_overview.png)

## Installation

```bash
git clone https://github.com/zhyzhy12512/CellKAFC.git
cd CellKAFC
```

The code was developed on Linux with Python 3.11.13 and PyTorch 2.7.1. Install a PyTorch build suitable for your CUDA driver, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

Run Python from the repository root so that `import cellkafc` resolves to the local package.

## Data and prior features

No expression dataset is included. The public download locations are:

| Protocol | Source |
| --- | --- |
| Norman Additive and Holdout | [Norman et al., GEO GSE133344](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE133344) |
| RPE1 | [Replogle RPE1 h5ad, scPerturb Zenodo](https://zenodo.org/records/10044268) |
| ComboSciPlex (COM) | [Processed ComboSciPlex h5ad](https://drive.google.com/uc?export=download&id=1RRV0_qYKGTvD3oCklKfoZQFYqKJy4l6t) |

See [DATA_SOURCES.md](DATA_SOURCES.md) for filenames and source notes. Downloaded expression files alone are not model inputs: training also requires aligned prior feature tables, train-only selected gene panels, and fitted PCA–ICA and optimal-transport assets. These derived assets are not included here.

## Training

Select the relevant protocol settings from `configs/`. Prepare training-only control and perturbed expression arrays, aligned prior features, a fitted PCA–ICA decomposition, and a control-to-target coupling. Use `ControlOTSampler` and `fit_flow` to train the conditional flow. For two-component interventions, train the pair head with `fit_pair_head`. Finally, fit the residual correction on training-condition predictions with `fit_reference_krr`.

These are Python APIs; this repository does not include a command that trains directly from the downloaded datasets.

## Prediction

Use `predict_expression` with a fitted model, preprocessed control cells, intervention features, and the fitted decoder to obtain cell-level expression predictions. Add the fitted pair-head output for two-component interventions. `predict_reference` supplies a shared residual offset for the condition; adding it to all predicted cells adjusts their mean while preserving cell-to-cell differences. Use the same gene order and fitted assets as in training.
