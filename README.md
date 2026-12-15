# CellKAFC

Biological-Prior-Guided Conditional Flow Matching for Single-Cell Perturbation Prediction

CellKAFC predicts single-cell gene-expression responses to unseen genetic and chemical interventions. Perturbation screens measure control and treated cell populations separately, leaving no cell-level correspondence. The model uses information about each intervention to transport control cells into a predicted treated population.

## Overview

CellKAFC combines biological priors, conditional flow matching, and residual mean correction. It uses scGPT, coexpression-graph, and ESM2 features for genetic interventions, and molecular-structure, drug-target, and external response features for drugs. Source-specific adapters and a learned router combine the features available for each intervention.

The model separates each control cell's background from its perturbation effect in a PCA–ICA representation. A conditional flow updates the effect coordinates, and a decoder maps that change back to gene expression. A pair term handles two-component interventions. Finally, a similarity-weighted correction uses residuals from training conditions to adjust the predicted population mean.

The accompanying manuscript evaluates Norman Additive, Norman Holdout, Replogle RPE1, and ComboSciPlex (COM). This repository provides the core CellKAFC model and the adopted protocol settings. It does not include expression datasets, frozen prior features, fitted preprocessing assets, or trained checkpoints.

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

See [DATA_SOURCES.md](DATA_SOURCES.md) for filenames and source notes. Downloaded expression files alone are not model inputs: training also requires aligned prior feature tables, train-only selected gene panels, and fitted PCA–ICA and optimal-transport assets. These derived assets are not included here. The COM commands below use a prepared asset directory containing `shared/train_data.joblib`, `seeds/seedN/latent/`, `chemical_assets/com_priors.pt`, `assets/target_scgpt.pt`, and `assets/subject_bird_lincs_response512.pt`. The `cp_cfm` package supplies compatibility class names for loading the saved decomposition; it does not contain another model.

## Training

With the prepared COM assets available, train the adopted flow, pair term, and residual correction using:

```bash
python -m cellkafc.com_cli train \
  --assets-root /path/to/prepared_com_assets \
  --output-dir /path/to/com_run \
  --seed 7 --device cuda
```

The command saves `flow_model.pt`, `pair.pt`, and `reference.pt` in the output directory. COM flow training uses the fixed 6,000-step setting. The same command can be run with other seeds in separate output directories. The Norman and RPE1 implementations are available as Python modules with their settings in `configs/`; they do not yet have command-line runners in this repository.

If flow training completed but the later fit was interrupted, run `python -m cellkafc.com_cli postprocess` with the same `--assets-root`, `--seed`, `--device`, and `--checkpoint-dir /path/to/com_run`.

## Prediction

Predict named COM conditions with the fitted files and the same prepared assets:

```bash
python -m cellkafc.com_cli predict \
  --assets-root /path/to/prepared_com_assets \
  --checkpoint-dir /path/to/com_run \
  --seed 7 --device cuda \
  --condition 'Panobinostat+Crizotinib' \
  --condition 'control+Dacinostat' \
  --output /path/to/com_predictions.npz
```

The NPZ file contains `conditions`, `gene_names`, and `expression` (conditions × 128 control cells × 1,000 evaluation genes). Prediction reads no held-out expression. Other protocols can use the `predict_expression` and `predict_reference` Python functions with their matching fitted assets.
