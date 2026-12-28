"""Transfer reference annotations to spatial cells."""

import os.path as osp
import pickle
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch

from .residual import spatial_refine


def xgboost_train(X, y, save_path, n_fold=10, gpu=None, seed=42):
    """Fit all labeled reference cells. n_fold is retained for compatibility."""
    from xgboost import XGBClassifier

    labels, encoded = np.unique(y, return_inverse=True)
    device = f"cuda:{gpu}" if gpu is not None and torch.cuda.is_available() else "cpu"
    model = XGBClassifier(
        objective="multi:softprob", num_class=len(labels), n_estimators=100,
        seed=seed, device=device, booster="gbtree", eval_metric="mlogloss",
    )
    model.fit(X, encoded)
    mapping = dict(enumerate(labels))
    with open(Path(save_path) / "xgboost_model.pkl", "wb") as handle:
        pickle.dump((model, mapping), handle)
    return mapping


def xgboost_fit(X, save_path, dic, model_name="xgboost_model.pkl"):
    """Predict from a trusted, locally trained classifier in bounded batches."""
    with open(Path(save_path) / (model_name or "xgboost_model.pkl"), "rb") as handle:
        model, mapping = pickle.load(handle)
    prob = np.vstack([
        model.predict_proba(X[start:start + 10000])
        for start in range(0, len(X), 10000)
    ])
    return prob, [mapping[i] for i in prob.argmax(1)]


def _train_teacher(ref, target, sc_anno, folder, marker_genes, gpu, seed,
                   batch_size, max_epochs, k_n_fold):
    import anndata as ad
    import scvi

    joint = ad.concat([ref, target], label="sc_sp", keys=["sc", "sp"])
    if marker_genes is not None:
        joint = joint[:, joint.var_names.isin(marker_genes)].copy()
    if not joint.n_vars:
        raise ValueError("No shared genes. Check var_names and marker_genes.")
    scvi.settings.seed = seed
    joint.layers["counts"] = joint.X
    scvi.model.SCVI.setup_anndata(joint, layer="counts", batch_key="sc_sp")
    model = scvi.model.SCVI(
        joint, gene_likelihood="nb", n_layers=2, n_latent=4096,
        n_hidden=1024, dropout_rate=0.3,
    )
    use_gpu = gpu is not None and torch.cuda.is_available()
    model.train(
        train_size=1.0, batch_size=batch_size, max_epochs=max_epochs,
        accelerator="gpu" if use_gpu else "cpu", devices=[int(gpu)] if use_gpu else 1,
    )
    latent = model.get_latent_representation(batch_size=512)
    x_ref, x_target = latent[:ref.n_obs], latent[ref.n_obs:]
    mapping = xgboost_train(
        x_ref, ref.obs[sc_anno].astype(str).to_numpy(), folder,
        n_fold=k_n_fold, gpu=gpu, seed=seed,
    )
    prob, labels = xgboost_fit(x_target, folder, mapping)
    return x_target, mapping, prob, labels


def transfer(
    sc_adata_path, sp_adata_path, sc_anno, save_path, sp_filter=True,
    name="stTransfer", k_n_fold=3, st_spatial_anno="spatial",
    finetune_epochs=None, finutune_pca_dim=None, gpu=None, finutune_w_cls=None,
    finutune_w_gae=None, finutune_w_dae=None, KD_T=None, marker_genes=None,
    with_spatial_info=True, *, spatial_method=None, section_key=None,
    strength=None, lock=None, seed=42, batch_size=1024, max_epochs=None, sp_anno=None,
):
    """Annotate spatial cells and return the same AnnData saved to celltype_label.h5ad.

    Set spatial_method to graph, prior128 or legacy. Old fine-tuning arguments
    select legacy automatically when spatial_method is omitted.
    """
    import anndata as ad
    import scanpy as sc

    legacy_args = (finetune_epochs, finutune_pca_dim, finutune_w_cls,
                   finutune_w_gae, finutune_w_dae, KD_T)
    if spatial_method is None:
        spatial_method = "legacy" if any(x is not None for x in legacy_args) else "graph"
    if spatial_method not in {"graph", "prior128", "legacy"}:
        raise ValueError("Unknown spatial_method")
    folder = Path(save_path) / name
    folder.mkdir(parents=True, exist_ok=True)
    ref = ad.read_h5ad(sc_adata_path)
    target = ad.read_h5ad(sp_adata_path)
    if ref.obs[sc_anno].isna().any() or ref.obs[sc_anno].nunique() < 2:
        raise ValueError("Provide at least two reference classes and no missing labels")
    if sp_filter:
        sc.pp.filter_cells(target, min_counts=200)
    if not target.n_obs:
        raise ValueError("No spatial cells retained. Check counts or set sp_filter=False.")
    ref.var_names_make_unique()
    target.var_names_make_unique()
    if with_spatial_info:
        xy = np.asarray(target.obsm[st_spatial_anno])
        if xy.shape != (target.n_obs, 2) or not np.isfinite(xy).all():
            raise ValueError("Provide an N x 2 matrix of finite spatial coordinates")
        groups = [np.arange(target.n_obs)]
        if section_key is not None:
            sections = target.obs[section_key]
            if sections.isna().any():
                raise ValueError("Missing section identifiers")
            groups = list(target.obs.groupby(section_key, observed=True).indices.values())
        if spatial_method == "legacy":
            if len(groups) != 1:
                raise ValueError("Run legacy mode separately for each section")
            if KD_T is not None and KD_T <= 0:
                raise ValueError("KD_T must be positive")
        elif any(len(ix) <= 128 for ix in groups):
            raise ValueError("Spatial correction requires at least 129 cells per section")
    if sp_filter:
        target.write_h5ad(folder / "spd_filtered.h5ad")

    latent, mapping, prob, labels = _train_teacher(
        ref, target, sc_anno, folder, marker_genes, gpu, seed,
        batch_size, max_epochs, k_n_fold,
    )
    names = np.array(list(mapping.values()))
    pd.DataFrame(prob, columns=names).to_csv(folder / "withoutSpatialInfo_label.csv")
    pd.DataFrame(labels).to_csv(folder / "withoutSpatialInfo_class.csv")
    target.obs["celltype_withoutSpatialInfo_class"] = labels
    if with_spatial_info:
        if spatial_method == "legacy":
            args = [v if v is not None else default
                    for v, default in zip(legacy_args, (50, 0, 10, 1, 1, 1.0))]
            distribution_fine_tune(
                latent, xy, prob, mapping, save_path=str(folder), gpu=gpu,
                epochs=args[0], pca_dim=args[1], w_cls=args[2], w_gae=args[3],
                w_dae=args[4], KD_T=args[5],
            )
            labels = pd.read_csv(
                folder / "withSpatialInfo_celltype_pred.csv", index_col=0,
                dtype=str, keep_default_na=False,
            ).iloc[:, 0].to_numpy()
        else:
            q = np.empty_like(prob)
            for ix in groups:
                q[ix] = spatial_refine(
                    prob[ix], xy[ix], method=spatial_method, seed=seed,
                    strength=strength, lock=lock,
                )
            labels = names[q.argmax(1)]
            pd.DataFrame(q, columns=names).to_csv(folder / "outputs.csv")
            pd.DataFrame(labels).to_csv(folder / "withSpatialInfo_celltype_pred.csv")
        target.obs["celltype_withSpatialInformation"] = labels
    target.obs["celltype_pred"] = labels
    target.write_h5ad(folder / "celltype_label.h5ad")
    return target


def distribution_fine_tune(X: np.ndarray,
                           cell_coo: np.ndarray,
                           withoutSpatialInfo_label: np.ndarray,
                           withoutSpatialInfo_class: Dict,
                           pca_dim: int = 500,
                           k_graph: int = 30,
                           edge_weight: bool = True,
                           epochs: int = 200,
                           w_cls: int = 50,
                           w_dae: int = 1,
                           w_gae: int = 1,
                           KD_T: float = 1.0,
                           gpu: Optional[str] = None,
                           save_path: str = "./output"):
    """
    :param adata:
    :param pca_dim: PCA dims, default=200
    :param k_graph: neighbors number, default=30
    :param edge_weight: Add edge weight to the graph model, default=True
    :param epochs: GCN training epochs, default=200
    :param w_cls: class num weight, default=20
    :param w_dae: dnn weight
    :param w_gae: gcn weight
    :param gpu: gpu number or None for cpu
    :param save_path: results save path
    :return:
    """
    import torch_geometric
    from .cell_type_ann_model import SpatialModelTrainer
    if KD_T <= 0:
        raise ValueError('KD_T must be positive')
    if gpu is not None and torch.cuda.is_available():
        device = torch.device("cuda:{}".format(gpu))
    else:
        device = torch.device("cpu")

    print("========> Model Training...")

    gene_mat = torch.Tensor(X)
    if pca_dim:
        u, s, v = torch.pca_lowrank(gene_mat, pca_dim)
        gene_mat = torch.matmul(gene_mat, v)
    # u, s, v = torch.pca_lowrank(gene_mat, pca_dim)
    # gene_mat = torch.matmul(gene_mat, v)
    cell_coo = torch.Tensor(cell_coo) # type: ignore
    data = torch_geometric.data.Data(x=gene_mat, pos=cell_coo) # type: ignore
    data = torch_geometric.transforms.KNNGraph(k=k_graph, loop=True)(data) # type: ignore
    data.y = torch.as_tensor(np.asarray(withoutSpatialInfo_label), dtype=torch.float32)

    # Make distances as edge weights.
    if edge_weight:
        data = torch_geometric.transforms.Distance()(data) # type: ignore
        data.edge_weight = 1 - data.edge_attr[:, 0]
    else:
        data.edge_weight = torch.ones(data.edge_index.size(1))

    # Train self-supervision model.
    input_dim = data.num_features
    num_classes = len(withoutSpatialInfo_class)
    trainer = SpatialModelTrainer(input_dim, num_classes, device=device, KD_T = KD_T)
    trainer.train(data, epochs, w_cls, w_dae, w_gae)
    trainer.save_checkpoint(osp.join(save_path, "graph_finetune.bgi"))

    # Inference.
    print('\n==> Inferencing...')
    predictions, outputs = trainer.valid(data)
    pd.DataFrame(outputs, columns=list(withoutSpatialInfo_class.values())).to_csv(osp.join(save_path, 'outputs.csv'))
    pd.DataFrame([withoutSpatialInfo_class[i] for i in predictions]).to_csv(osp.join(save_path, 'withSpatialInfo_celltype_pred.csv'))
    # celltype_pred.to_csv(osp.join(save_path, 'celltype_pred.csv'))
    return None
