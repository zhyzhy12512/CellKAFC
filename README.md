# CellKAFC

**Biological-Prior-Guided Conditional Flow Matching for Single-Cell Perturbation Prediction**

CellKAFC predicts single-cell gene-expression responses to unseen genetic and chemical interventions. Perturbation screens measure control and treated cell populations separately, leaving no cell-level correspondence. The model uses information about each intervention to transport control cells into a predicted treated population.

## Overview

CellKAFC combines biological-prior fusion, conditional flow matching in a PCA–ICA effect space, and residual mean correction in gene-expression space. For genetic interventions, the available priors are scGPT gene embeddings, coexpression-graph features, and ESM2 protein embeddings. For drugs, ChemBERTa and Morgan features describe molecular structure, while drug-target and external response features form a biological branch. A learned router combines the available sources for each intervention.

The flow updates effect coordinates while retaining a separate representation of each control cell's background state. A fixed decoder maps the effect displacement back to expression space. For two-component interventions, a symmetric pair term models interactions. Finally, a similarity-weighted correction uses residuals from training conditions to adjust the predicted population mean.

The accompanying manuscript evaluates Norman Additive, Norman Holdout, Replogle RPE1, and ComboSciPlex (COM). This package contains the CellKAFC model components, training objectives, prediction functions, and the adopted parameter settings for these four protocols. It contains no expression datasets, frozen prior tables, trained checkpoints, experiment logs, test code, parameter-search scripts, or comparison-model implementations.

## Model architecture

![CellKAFC model overview](figures/CellKAFC_model_overview.png)

The diagram above is the model overview used as Figure 1 in the manuscript. A [PDF version](figures/CellKAFC_model_overview.pdf) is also available for viewing and download.

```text
intervention priors -> source adapters and router -> condition representation
control expression -> PCA/ICA -> background and effect coordinates
effect coordinates + condition -> conditional flow -> decoded expression change
decoded prediction + pair term + training-residual offset -> predicted cells
```

The main implementation is in `cellkafc/model.py`, `gene_priors.py`, `gene_model.py`, and `drug_priors.py`. `decomposition.py` handles the effect-space projection; `control_transport.py` contains the control-start flow objective and prediction function; `pair.py` and `pair_training.py` implement the two-component term; and `residual_mean.py` fits and applies the final mean correction.

## Installation

The source environment on server 170 used Linux, Python 3.11.13, and CUDA-enabled PyTorch 2.7.1. Install a PyTorch build suitable for your CUDA driver, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

Run Python from the repository root, or add this directory to `PYTHONPATH`, so that `import cellkafc` resolves to the local package.

## Data and prior features

No expression dataset is included. The public download locations are:

| Protocol | Source |
| --- | --- |
| Norman Additive and Holdout | [Norman et al., GEO GSE133344](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE133344) |
| RPE1 | [Replogle RPE1 h5ad, scPerturb Zenodo](https://zenodo.org/records/10044268) |
| ComboSciPlex (COM) | [Processed ComboSciPlex h5ad](https://drive.google.com/uc?export=download&id=1RRV0_qYKGTvD3oCklKfoZQFYqKJy4l6t) |

See [DATA_SOURCES.md](DATA_SOURCES.md) for filenames and source notes. The models require vocabulary-aligned, frozen prior feature tables. These tables, the train-only selected gene panels, and the ICA/optimal-transport assets from the formal runs are not part of this archive.

## Training

The `configs/` directory records the adopted settings. Norman Additive uses scGPT and ESM2; Norman Holdout uses scGPT, coexpression graph, and ESM2; RPE1 uses coexpression graph and ESM2; COM uses ChemBERTa, Morgan, and the biological branch. The configuration files contain final parameter values without the historical search runs.

| Configuration | Flow steps | Background / effect dimensions | ODE steps | Pair steps |
| --- | ---: | ---: | ---: | ---: |
| `norman_additive.json` | 5,000 | 64 / 64 | 24 | 500 |
| `norman_holdout.json` | 5,000 | 64 / 64 | 24 | 500 |
| `rpe1.json` | 500 | 64 / 64 | 24 | 0 |
| `com.json` | 6,000 | 24 / 40 | 36 | 250 |

Training uses `ControlOTSampler` to draw a training-condition target cell and a control source cell, `fit_flow` to learn the conditional transport, and `GeneratedMeanLoss` to constrain the decoded population mean. `fit_pair_head` trains the additional pair term where two-component interventions are present. `fit_reference_krr` fits residual mean correction from training-condition predictions and observed means; its internal leave-one-out calibration is part of the correction procedure.

These APIs expect preprocessed training arrays, a fitted PCA–ICA decomposition, a control-to-target coupling, and frozen prior tables. The archive does not include the asset-building pipeline or a command that recreates the manuscript tables directly from downloaded expression files. It also omits dataset-specific loader variants that were not part of the adopted training path.

## Prediction

`predict_expression` transports a control cell's effect coordinates and decodes the displacement into gene-expression space. The pair head contributes only for two-component interventions. `predict_reference` then produces a condition-level residual offset; adding that offset to every predicted cell changes the population mean while preserving differences between cells.

The gene-prior input slot contains ESM2 features; unused relation channels are masked. Internal ESM2 parameter names were clarified in this source export, so checkpoints saved with the earlier field names need key remapping before loading. Authors should choose a software license before public release.
