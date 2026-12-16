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

See [DATA_SOURCES.md](DATA_SOURCES.md) for filenames and source notes. Downloaded expression files alone are not model inputs: training also requires aligned prior feature tables, train-only selected gene panels, and fitted PCA–ICA and optimal-transport assets. These derived assets are not included here. The `cp_cfm` package supplies compatibility class names for loading the saved decomposition; it does not contain another model.

The commands below start from prepared assets rather than raw downloads. The required files are:

| Protocol | Prepared asset layout |
| --- | --- |
| Norman Additive / Holdout | `train_data.joblib`, `decomposition.joblib`, `base_config.json`, `train_scores.npy`, `control_scores.npy`, `control_given_target_cdf.npy`, `coexpr_native.pt`, `coexpression_neighborhoods.pt`, plus an ESM2 embedding cache |
| RPE1 | Under `--assets-root`: `shared/train_data.joblib`, `shared/rpe1_graph_primary_trainonly.pt`, `three_prior/seedN/run_config.json`, `three_prior/seedN/coexpression_neighborhoods.pt`, plus an ESM2 embedding cache. Under `--latent-root`: `seeds/seedN/latent/decomposition.joblib`, `train_scores.npy`, `control_scores.npy`, and `control_given_target_cdf.npy` |
| COM | `shared/train_data.joblib`, `seeds/seedN/latent/`, `chemical_assets/com_priors.pt`, `assets/target_scgpt.pt`, and `assets/subject_bird_lincs_response512.pt` |

For Norman and RPE1, use `--esm2-cache /path/to/cache.npz` if the cache path recorded in `base_config.json` or `run_config.json` is not valid on your machine. Each protocol needs its own prepared training split and fitted assets.

## Training

Train Norman Additive or Holdout from its prepared fold directory:

```bash
python -m cellkafc.gene_cli train \
  --protocol norman-additive \
  --assets-root /path/to/norman_additive/fold0/assets \
  --checkpoint-dir /path/to/norman_additive_run \
  --seed 7 --device cuda
```

Use `--protocol norman-holdout` and the matching Holdout assets for that protocol. Train RPE1 with its prepared prior and latent roots:

```bash
python -m cellkafc.gene_cli train \
  --protocol rpe1 \
  --assets-root /path/to/rpe1_prior_assets \
  --latent-root /path/to/rpe1_latent_assets \
  --checkpoint-dir /path/to/rpe1_run \
  --seed 7 --device cuda
```

Train COM with its prepared assets:

```bash
python -m cellkafc.com_cli train \
  --assets-root /path/to/prepared_com_assets \
  --output-dir /path/to/com_run \
  --seed 7 --device cuda
```

Each training command saves `flow_model.pt` and `reference.pt`; Norman and COM also save `pair.pt`. The fixed flow schedules are 5,000 steps for Norman, 500 for RPE1, and 6,000 for COM. Use a separate output directory for every protocol and seed. RPE1 has only single interventions, so its pair term is inactive.

If flow training completed but postprocessing was interrupted, run `python -m cellkafc.gene_cli postprocess` or `python -m cellkafc.com_cli postprocess` with the same arguments and checkpoint directory. Postprocessing fits only on training conditions.

## Prediction

Predict named Norman or RPE1 interventions with `cellkafc.gene_cli predict`, using the same protocol, asset roots, seed, and checkpoint directory as training:

```bash
python -m cellkafc.gene_cli predict \
  --protocol norman-additive \
  --assets-root /path/to/norman_additive/fold0/assets \
  --checkpoint-dir /path/to/norman_additive_run \
  --seed 7 --device cuda \
  --condition 'CEBPB+ctrl' \
  --output /path/to/norman_predictions.npz
```

For RPE1, use its prepared roots and a single-gene condition from its vocabulary:

```bash
python -m cellkafc.gene_cli predict \
  --protocol rpe1 \
  --assets-root /path/to/rpe1_prior_assets \
  --latent-root /path/to/rpe1_latent_assets \
  --checkpoint-dir /path/to/rpe1_run \
  --seed 7 --device cuda \
  --condition 'AASDHPPT+ctrl' \
  --output /path/to/rpe1_predictions.npz
```

Predict named COM drug conditions with:

```bash
python -m cellkafc.com_cli predict \
  --assets-root /path/to/prepared_com_assets \
  --checkpoint-dir /path/to/com_run \
  --seed 7 --device cuda \
  --condition 'Panobinostat+Crizotinib' \
  --condition 'control+Dacinostat' \
  --output /path/to/com_predictions.npz
```

Each NPZ file contains `conditions`, `gene_names`, and `expression` (conditions × 128 control cells × 1,000 evaluation genes). Prediction reads no held-out expression. The conditions must be present in the corresponding frozen perturbation vocabulary.
