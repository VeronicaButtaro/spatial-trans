import argparse
import time
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from annoy import AnnoyIndex
from sklearn.neighbors import NearestNeighbors

# Colonne di metadati non-feature presenti nei CSV
META_COLS = [
    "label_custom", "Patient_Id", "patient_id", "slide_id",
    "xcoord", "ycoord", "X", "Y", "lab", "tumor"
]


def _build_spatial_adata_from_csv(img_df: pd.DataFrame, expr_df: pd.DataFrame) -> sc.AnnData:
    """
    Costruisce al volo un oggetto AnnData minimale con coordinate spaziali e slide_id
    estraendoli direttamente dai CSV del fold (senza richiedere file .h5ad esterni).
    """
    common_idx = expr_df.index.intersection(img_df.index)
    img_sub = img_df.loc[common_idx]
    expr_sub = expr_df.loc[common_idx]

    # Cerca le coordinate spaziali in img_df (o in fallback in expr_df)
    coord_pairs = [("X", "Y"), ("xcoord", "ycoord"), ("x", "y")]
    coords = None
    for cx, cy in coord_pairs:
        if {cx, cy}.issubset(img_sub.columns):
            coords = img_sub[[cx, cy]].to_numpy(dtype=np.float32)
            break
        elif {cx, cy}.issubset(expr_sub.columns):
            coords = expr_sub[[cx, cy]].to_numpy(dtype=np.float32)
            break

    if coords is None:
        raise KeyError(
            f"Coordinate spaziali non trovate nei CSV (cercate {coord_pairs}). "
            f"Colonne img: {list(img_sub.columns[:15])}"
        )

    obs = pd.DataFrame(index=common_idx.astype(str))
    obs["X"] = coords[:, 0]
    obs["Y"] = coords[:, 1]

    if "slide_id" in img_sub.columns:
        obs["slide_id"] = img_sub["slide_id"].astype(str).values
    elif "slide_id" in expr_sub.columns:
        obs["slide_id"] = expr_sub["slide_id"].astype(str).values

    adata = sc.AnnData(obs=obs)
    adata.obsm["spatial"] = coords
    return adata


def load_fold_files(fold: int, data_root: Path):
    """Carica espressione, embedding UNI e costruisce i metadati spaziali dai nuovi CSV."""
    csv_dir = data_root / "processed_data" if (data_root / "processed_data").exists() else data_root

    expr_tr = pd.read_csv(csv_dir / f"train_{fold}.csv", index_col=0)
    expr_te = pd.read_csv(csv_dir / f"test_{fold}.csv", index_col=0)

    img_tr = pd.read_csv(csv_dir / f"train_{fold}_img.csv", index_col=0)
    img_te = pd.read_csv(csv_dir / f"test_{fold}_img.csv", index_col=0)

    # Rimuove eventuali indici duplicati
    expr_tr = expr_tr[~expr_tr.index.duplicated(keep="first")]
    expr_te = expr_te[~expr_te.index.duplicated(keep="first")]
    img_tr = img_tr[~img_tr.index.duplicated(keep="first")]
    img_te = img_te[~img_te.index.duplicated(keep="first")]

    ad_tr = _build_spatial_adata_from_csv(img_tr, expr_tr)
    ad_te = _build_spatial_adata_from_csv(img_te, expr_te)

    return expr_tr, expr_te, img_tr, img_te, ad_tr, ad_te


def check_alignment(expr, img, adata, split: str, fold: int, print_timing: bool = True):
    """
    Verifica che espressione, embedding e dati spaziali condividano gli stessi indici.
    Restituisce l'indice comune preservando l'ordine originale.
    """
    idx_expr = set(expr.index.astype(str))
    idx_img = set(img.index.astype(str))
    idx_sp = set(adata.obs_names.astype(str))

    common_expr_img = idx_expr.intersection(idx_img)
    common_all = common_expr_img.intersection(idx_sp)

    if print_timing:
        print(
            f"[Fold {fold} {split}] expr={len(idx_expr)} img={len(idx_img)} "
            f"spatial={len(idx_sp)} common_expr_img={len(common_expr_img)} "
            f"common_all={len(common_all)}"
        )

    assert len(common_expr_img) > 0, "expr e img non condividono indici comuni"
    assert common_expr_img.issubset(idx_sp), "gli indici expr/img devono essere sottoinsieme di spatial"
    assert idx_expr == idx_img, "expr e img devono avere esattamente gli stessi indici"

    ordered_common = [idx for idx in expr.index.astype(str) if idx in common_all]
    return pd.Index(ordered_common)


def load_and_align_fold(fold: int, data_root: Path, print_timing: bool = True):
    """
    Carica i file del fold e allinea gli indici tra espressione, immagine e spaziale.
    Restituisce i dataframe/adata filtrati sugli indici comuni.
    """
    t0 = time.time()
    expr_tr, expr_te, img_tr, img_te, ad_tr, ad_te = load_fold_files(fold, data_root)

    common_tr = check_alignment(expr_tr, img_tr, ad_tr, "train", fold, print_timing)
    common_te = check_alignment(expr_te, img_te, ad_te, "test", fold, print_timing)

    expr_tr = expr_tr.loc[common_tr]; img_tr = img_tr.loc[common_tr]; ad_tr = ad_tr[common_tr].copy()
    expr_te = expr_te.loc[common_te]; img_te = img_te.loc[common_te]; ad_te = ad_te[common_te].copy()

    if print_timing:
        print(f"[Fold {fold}] Load + check done in {time.time() - t0:.2f}s")

    return expr_tr, expr_te, img_tr, img_te, ad_tr, ad_te


# =======================
# NODI: FEATURE UNI
# =======================

def extract_uni_features(img_df: pd.DataFrame):
    """Estrae la matrice di embedding UNI (rimuove tutte le colonne di metadati)."""
    cols_to_drop = [c for c in META_COLS if c in img_df.columns]
    X = img_df.drop(columns=cols_to_drop).select_dtypes(include=[np.number]).values.astype("float32")
    node_ids = img_df.index.astype(str)
    return X, node_ids


# =======================
# ARCHI LIVELLO 1: SPAZIALI
# =======================

def build_spatial_edges(adata, node_ids, k_spatial: int = 8, metric: str = "euclidean"):
    """
    Costruisce gli archi spaziali KNN all'interno di ogni slide.
    Restituisce (rows, cols, weights) come array numpy di ID stringa.
    """
    if "spatial" in adata.obsm:
        raw_coords = adata.obsm["spatial"]
    elif {"X", "Y"}.issubset(adata.obs.columns):
        raw_coords = adata.obs[["X", "Y"]].to_numpy(dtype=np.float32)
    else:
        raise KeyError("Coordinate spaziali non trovate né in adata.obsm['spatial'] né in adata.obs[['X', 'Y']].")

    coords = pd.DataFrame(
        raw_coords,
        index=adata.obs_names.astype(str),
        columns=["spatial_x", "spatial_y"],
    ).loc[node_ids]

    # Usa direttamente slide_id da adata.obs se presente, altrimenti estrae 'HE_BCxxxxx_xx'
    if "slide_id" in adata.obs.columns:
        slides = adata.obs.loc[node_ids, "slide_id"].astype(str)
    else:
        slides = pd.Index(node_ids).to_series().str.split("_", n=1).str[1]

    rows, cols, weights = [], [], []

    for slide_id, idx in slides.groupby(slides).groups.items():
        local_ids = idx.values
        local_coords = coords.loc[local_ids].values

        if len(local_ids) <= 1:
            continue

        n_neighbors = min(k_spatial + 1, len(local_ids))
        nn = NearestNeighbors(n_neighbors=n_neighbors, metric=metric)
        nn.fit(local_coords)
        dists, nbrs = nn.kneighbors(local_coords)

        for i, (nbr_idx, dist_vec) in enumerate(zip(nbrs, dists)):
            src = local_ids[i]
            for j, d in zip(nbr_idx[1:], dist_vec[1:]):
                dst = local_ids[j]
                w = (1.0 / (d + 1e-8)) if metric == "euclidean" else (1.0 - d)
                rows.append(src); cols.append(dst); weights.append(float(w))
                rows.append(dst); cols.append(src); weights.append(float(w))

    return np.array(rows), np.array(cols), np.array(weights, dtype="float32")


# =======================
# ARCHI LIVELLO 2: ESPRESSIONE GENICA (ANNOY)
# =======================

def extract_expression_matrix(expr_df: pd.DataFrame):
    """Estrae la matrice di espressione (rimuove tutte le colonne di metadati)."""
    cols_to_drop = [c for c in META_COLS if c in expr_df.columns]
    X = expr_df.drop(columns=cols_to_drop).select_dtypes(include=[np.number]).values.astype("float32")
    spot_ids = expr_df.index.astype(str).to_list()
    return X, spot_ids


def build_long_edges_with_annoy(expr_df: pd.DataFrame, k_gene: int = 10, gene_intra_img: bool = True):
    """
    Costruisce gli archi a lungo raggio basati sulla similarità di espressione genica,
    usando AnnoyIndex (metrica angolare).
    Restituisce (rows, cols, weights) come array numpy di ID stringa.
    """
    gene_mat, spot_ids = extract_expression_matrix(expr_df)
    n_genes = gene_mat.shape[1]

    ann = AnnoyIndex(n_genes, metric="angular")
    for i, v in enumerate(gene_mat):
        ann.add_item(i, v)
    ann.build(50)

    if "slide_id" in expr_df.columns:
        spot_to_slide = expr_df["slide_id"].astype(str).to_dict()
    else:
        spot_to_slide = {sid: sid.split("_", 1)[1] for sid in spot_ids}

    rows, cols, weights = [], [], []

    for i, src_spot in enumerate(spot_ids):
        src_slide = spot_to_slide[src_spot]
        nbr_ids, dists = ann.get_nns_by_item(i, 3 * k_gene + 1, include_distances=True)

        kept = 0
        for j, d in zip(nbr_ids[1:], dists[1:]):
            dst_spot = spot_ids[j]
            if (not gene_intra_img) and (spot_to_slide[dst_spot] == src_slide):
                continue
            sim = max(0.0, 1.0 - (d ** 2) / 2.0)
            rows.append(src_spot); cols.append(dst_spot); weights.append(float(sim))
            rows.append(dst_spot); cols.append(src_spot); weights.append(float(sim))
            kept += 1
            if kept >= k_gene:
                break

    return np.array(rows), np.array(cols), np.array(weights, dtype="float32")


# =======================
# COSTRUZIONE GRAFO COMPLETO PER SPLIT
# =======================

def build_graph_for_split(
    expr_df, img_df, adata,
    k_spatial, k_gene, metric, gene_intra_img,
    target_classes=("tumor", "non"),
):
    X_uni, node_ids = extract_uni_features(img_df)
    node_ids = np.array(node_ids)

    # ── Filtra solo le classi target (gestisce sia 0/1 numerici sia "non"/"tumor") ──
    target_col_name = "tumor" if "tumor" in img_df.columns else "label_custom"
    raw_label = img_df[target_col_name]

    if pd.api.types.is_numeric_dtype(raw_label):
        keep_mask = raw_label.isin([0, 1]).values
        if keep_mask.sum() == 0:
            raise RuntimeError(f"Nessun nodo con label in [0, 1] — controlla '{target_col_name}'.")
        if keep_mask.sum() < len(node_ids):
            dropped = len(node_ids) - keep_mask.sum()
            print(f"  ⚠️ Filtrate {dropped} celle con label fuori da [0, 1]")
        node_ids = node_ids[keep_mask]
        X_uni = X_uni[keep_mask]
        labels = raw_label.iloc[keep_mask].values.astype("int64")
    else:
        label_col = raw_label.astype(str).str.strip().str.lower()
        keep_mask = label_col.isin(target_classes).values
        if keep_mask.sum() == 0:
            raise RuntimeError(f"Nessun nodo con label in {target_classes} — valori trovati: {label_col.unique()}")
        if keep_mask.sum() < len(node_ids):
            dropped = len(node_ids) - keep_mask.sum()
            print(f"  ⚠️ Filtrate {dropped} celle con label fuori da {target_classes}")
        node_ids = node_ids[keep_mask]
        X_uni = X_uni[keep_mask]
        label_col = label_col.iloc[keep_mask]

        # Mappa esplicita: non=0, tumor=1
        label_map = {"non": 0, "tumor": 1}
        labels = label_col.map(label_map).values.astype("int64")

    if np.any(np.isnan(labels.astype(float))):
        raise RuntimeError(f"Alcune label non mappate — controlla i valori di '{target_col_name}'.")

    # Filtra anche expr_df e adata agli stessi nodi
    expr_df = expr_df.loc[node_ids]
    adata = adata[node_ids].copy()

    id2idx = {sid: i for i, sid in enumerate(node_ids)}

    # Archi spaziali (tipo 0)
    r1, c1, w1 = build_spatial_edges(adata, node_ids, k_spatial, metric)
    e1_src = np.vectorize(id2idx.get)(r1)
    e1_dst = np.vectorize(id2idx.get)(c1)

    # Archi genici (tipo 1)
    r2, c2, w2 = build_long_edges_with_annoy(expr_df, k_gene, gene_intra_img)
    e2_src = np.vectorize(id2idx.get)(r2)
    e2_dst = np.vectorize(id2idx.get)(c2)

    edge_index = np.vstack([
        np.concatenate([e1_src, e2_src]),
        np.concatenate([e1_dst, e2_dst])
    ])
    edge_weight = np.concatenate([w1, w2]).astype("float32")
    edge_type = np.concatenate([
        np.zeros(len(w1), dtype="int64"),
        np.ones(len(w2), dtype="int64")
    ])

    return dict(
        node_ids=node_ids,
        node_features=X_uni,
        labels=labels,
        edge_index=edge_index,
        edge_weight=edge_weight,
        edge_type=edge_type,
    )


# =======================
# SALVATAGGIO
# =======================

def save_graph_tensors(graph_dict: dict, out_path: Path):
    """Salva il grafo come file .pt (PyTorch tensors)."""
    torch_dict = {
        "node_ids": graph_dict["node_ids"],
        "node_features": torch.tensor(graph_dict["node_features"]),
        "labels": torch.tensor(graph_dict["labels"], dtype=torch.long),
        "edge_index": torch.tensor(graph_dict["edge_index"], dtype=torch.long),
        "edge_weight": torch.tensor(graph_dict["edge_weight"]),
        "edge_type": torch.tensor(graph_dict["edge_type"], dtype=torch.long),
    }
    torch.save(torch_dict, out_path)


def zip_output_folder(out_root: Path, zip_path: Path):
    """Comprimi tutti i file .pt dell'output in uno zip."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for pt_file in sorted(out_root.glob("*.pt")):
            zf.write(pt_file, arcname=pt_file.name)
    print(f"Archivio creato: {zip_path}")


# =======================
# PIPELINE PER SINGOLO FOLD
# =======================

def process_fold(
    fold: int,
    data_root: Path,
    out_root: Path,
    k_spatial: int,
    k_gene: int,
    spatial_metric: str,
    gene_intra_img: bool,
    print_timing: bool
):
    """Esegue l'intera pipeline di costruzione grafo per un singolo fold."""
    t_fold = time.time()
    print(f"\n=== FOLD {fold}: build graphs ===")

    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    expr_tr, expr_te, img_tr, img_te, ad_tr, ad_te = load_and_align_fold(fold, data_root, print_timing)

    for split, (expr_df, img_df, adata) in [
        ("train", (expr_tr, img_tr, ad_tr)),
        ("test", (expr_te, img_te, ad_te)),
    ]:
        t0 = time.time()
        graph = build_graph_for_split(expr_df, img_df, adata, k_spatial, k_gene, spatial_metric, gene_intra_img)

        n_nodes = len(graph["node_ids"])
        n_edges = graph["edge_index"].shape[1]
        if print_timing:
            print(
                f"[Fold {fold} {split}] graph built in {time.time() - t0:.2f}s "
                f"(nodes={n_nodes}, edges={n_edges})"
            )
            print(f"{split.capitalize()} edge_type counts: {np.bincount(graph['edge_type'])}")

        # Salva .pt
        out_path = out_root / f"fold_{fold}_{split}.pt"
        save_graph_tensors(graph, out_path)

        # Salva .npz per Graph_training.py
        prefix = f"{split}_fold{fold}"
        np.savez_compressed(
            out_root / f"{prefix}_nodes.npz",
            node_features=graph["node_features"],
            labels=graph["labels"],
            node_ids=graph["node_ids"],
        )
        np.savez_compressed(
            out_root / f"{prefix}_edges.npz",
            edge_index=graph["edge_index"],
            edge_type=graph["edge_type"],
            edge_weight=graph["edge_weight"],
        )
        if print_timing:
            print(f"  [Fold {fold} {split}] .npz salvati -> {prefix}_nodes.npz + _edges.npz")

    if print_timing:
        print(f"[Fold {fold}] total time {time.time() - t_fold:.2f}s")