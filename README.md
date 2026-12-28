# stTransfer

## Install or update

```bash
conda create -n sttransfer python=3.12 -y
conda activate sttransfer
python -m pip install --upgrade git+https://github.com/zEpoch/stTransfer.git
```

Restart your notebook kernel after updating.

## Prepare the input files

- Use raw counts in `X` for both H5AD files and matching gene identifiers in `var_names`.
- Store reference cell types in `reference.obs["cell_type"]`.
- Store spatial coordinates in `spatial.obsm["spatial"]` as two columns in cell order.
- For multiple sections, add a section identifier to `spatial.obs["section"]` and pass `section_key="section"`.

## Run annotation

```python
from stTransfer import transfer

adata = transfer(
    sc_adata_path="reference.h5ad",
    sp_adata_path="spatial.h5ad",
    sc_anno="cell_type",
    st_spatial_anno="spatial",
    save_path="results",
    name="sample",
    sp_filter=True,
    spatial_method="graph",
    gpu=None,
)
print(adata.obs["celltype_pred"].value_counts())
```

- Set `gpu=0` to use the first CUDA device for scVI and XGBoost.
- Set `sp_filter=False` to keep cells with fewer than 200 total counts.
- Use `spatial_method="graph"` for a learned correction or `"prior128"` for a fixed neighborhood correction. Both require at least 129 retained cells per section.
- Set `with_spatial_info=False` to use XGBoost alone. Coordinates are optional in this mode.
- For the previous fine-tuning method, install PyTorch Geometric and a matching `torch-cluster` build. Run one section at a time with `spatial_method="legacy"` and a positive `KD_T`. Passing legacy fine-tuning parameters without an explicit method also selects legacy mode.

## Read the output

```python
import anndata as ad

adata = ad.read_h5ad("results/sample/celltype_label.h5ad")
labels = adata.obs["celltype_pred"]
```

Open `results/sample/` for the remaining files.

| File | Contents |
| --- | --- |
| `celltype_label.h5ad` | Retained spatial cells with final labels in `obs["celltype_pred"]` |
| `spd_filtered.h5ad` | Filtered input when `sp_filter=True` |
| `withoutSpatialInfo_class.csv` | XGBoost labels |
| `withoutSpatialInfo_label.csv` | XGBoost probabilities by class |
| `withSpatialInfo_celltype_pred.csv` | Final labels when spatial correction is enabled |
| `outputs.csv` | Spatial probabilities, or raw scores in legacy mode |
| `xgboost_model.pkl` | Fitted classifier and class mapping |

## Correct existing probabilities for one section

Use the same cells in the same order as the probability rows.

```python
import anndata as ad
import pandas as pd
from stTransfer import spatial_refine

adata = ad.read_h5ad("results/sample/spd_filtered.h5ad")
p = pd.read_csv("results/sample/withoutSpatialInfo_label.csv", index_col=0)
q = spatial_refine(p.to_numpy(), adata.obsm["spatial"], strength=1.0, lock=0.9)
adata.obs["celltype_pred"] = p.columns.to_numpy()[q.argmax(axis=1)]
adata.write_h5ad("results/sample/refined.h5ad")
```
