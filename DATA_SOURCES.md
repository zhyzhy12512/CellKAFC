# Dataset download locations

No expression matrices are included in this code package.

| CellKAFC protocol | Public source | Notes |
|---|---|---|
| Norman Additive and Norman Holdout | [GEO GSE133344](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE133344) | Original Norman et al. Perturb-seq data; both protocols use this dataset with different condition splits. |
| RPE1 | [scPerturb Zenodo record 10044268](https://zenodo.org/records/10044268) | Download `ReplogleWeissman2022_rpe1.h5ad`; original study also provides data at [GWPS](https://gwps.wi.mit.edu/). |
| ComboSciPlex (COM) | [Processed h5ad download](https://drive.google.com/uc?export=download&id=1RRV0_qYKGTvD3oCklKfoZQFYqKJy4l6t) ([CPA tutorial](https://cpa-tools.readthedocs.io/en/latest/tutorials/combosciplex.html)) | Download `combo_sciplex_prep_hvg_filtered.h5ad`. |

These public files are **sources**, not the train-only filtered matrices, prior embeddings or ICA/OT caches used by the formal CellKAFC runs. The code archive includes none of those generated assets.
