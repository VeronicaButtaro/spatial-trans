# =======================
# graph_construction.py
# Multimodal graph construction
# =======================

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


def load_fold_files(fold: int, data_root: Path):
    """Carica espressione, embedding UNI e dati spaziali per un dato fold."""
    expr_tr = pd.read_csv(data_root / f"train_{fold}.csv", index_col=0)
    expr_te = pd.read_csv(data_root / f"test_{fold}.csv",  index_col=0)

    img_tr  = pd.read_csv(data_root / f"train_{fold}_img.csv", index_col=0)
    img_te  = pd.read_csv(data_root / f"test_{fold}_img.csv",  index_col=0)

    ad_tr = sc.read_h5ad(data_root / f"train_{fold}_aligned.h5ad")
    ad_te = sc.read_h5ad(data_root / f"test_{fold}_aligned.h5ad")

    return expr_tr, expr_te, img_tr, img_te, ad_tr, ad_te


def check_alignment(expr, img, adata, split: str, fold: int, print_timing: bool = True):
    """
    Verifica che espressione, embedding e dati spaziali condividano gli stessi indici.
    Restituisce l'indice comune ordinato.
    """
    idx_expr = set(expr.index.astype(str))
    idx_img  = set(img.index.astype(str))
    idx_sp   = set(adata.obs_names.astype(str))

    common_expr_img = idx_expr.intersection(idx_img)
    common_all      = common_expr_img.intersection(idx_sp)

    if print_timing:
        print(
            f"[Fold {fold} {split}] expr={len(idx_expr)} img={len(idx_img)} "
            f"spatial={len(idx_sp)} common_expr_img={len(common_expr_img)} "
            f"common_all={len(common_all)}"
        )

    assert len(common_expr_img) > 0, "expr e img non condividono indici comuni"
    assert common_expr_img.issubset(idx_sp), "gli indici expr/img devono essere sottoinsieme di spatial"
    assert idx_expr == idx_img, "expr e img devono avere esattamente gli stessi indici"

    return pd.Index(sorted(common_all))


def load_and_align_fold(fold: int, data_root: Path, print_timing: bool = True):
    """
    Carica i file del fold e allinea gli indici tra espressione, immagine e spaziale.
    Restituisce i dataframe/adata filtrati sugli indici comuni.
    """
    t0 = time.time()
    expr_tr, expr_te, img_tr, img_te, ad_tr, ad_te = load_fold_files(fold, data_root)

    common_tr = check_alignment(expr_tr, img_tr, ad_tr, "train", fold, print_timing)
    common_te = check_alignment(expr_te, img_te, ad_te, "test",  fold, print_timing)

    expr_tr = expr_tr.loc[common_tr]; img_tr = img_tr.loc[common_tr]; ad_tr = ad_tr[common_tr].copy()
    expr_te = expr_te.loc[common_te]; img_te = img_te.loc[common_te]; ad_te = ad_te[common_te].copy()

    if print_timing:
        print(f"[Fold {fold}] Load + check done in {time.time() - t0:.2f}s")

    return expr_tr, expr_te, img_tr, img_te, ad_tr, ad_te


# =======================
# NODI: FEATURE UNI
# =======================

def extract_uni_features(img_df: pd.DataFrame):
    """Estrae la matrice di embedding UNI (rimuove colonne di metadati)."""
    cols_to_drop = [c for c in ["label_custom", "Patient_Id"] if c in img_df.columns]
    X= img_df.drop(columns=cols_to_drop).values.astype("float32")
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
    coords = pd.DataFrame(
        adata.obsm["spatial"],
        index=adata.obs_names.astype(str),
        columns=["spatial_x", "spatial_y"],
    ).loc[node_ids]

    slides = pd.Index(node_ids).to_series().str.extract(r"(ZEN\d{2})", expand=False)
    rows, cols, weights = [], [], []

    for slide_id, idx in slides.groupby(slides).groups.items():
        local_ids    = idx.values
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
                w   = (1.0 / (d + 1e-8)) if metric == "euclidean" else (1.0 - d)
                rows.append(src);    cols.append(dst);    weights.append(float(w))
                rows.append(dst);    cols.append(src);    weights.append(float(w))

    return np.array(rows), np.array(cols), np.array(weights, dtype="float32")


# =======================
# ARCHI LIVELLO 2: ESPRESSIONE GENICA (ANNOY)
# =======================

def extract_expression_matrix(expr_df: pd.DataFrame):
    """Estrae la matrice di espressione (rimuove la colonna label)."""
    X        = expr_df.drop(columns=["label_custom"]).values.astype("float32")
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

    spot_to_slide = pd.Index(spot_ids).to_series().str.extract(r"(ZEN\d{2})", expand=False).to_dict()
    rows, cols, weights = [], [], []

    for i, src_spot in enumerate(spot_ids):
        src_slide  = spot_to_slide[src_spot]
        nbr_ids, dists = ann.get_nns_by_item(i, 3 * k_gene + 1, include_distances=True)

        kept = 0
        for j, d in zip(nbr_ids[1:], dists[1:]):
            dst_spot = spot_ids[j]
            if (not gene_intra_img) and (spot_to_slide[dst_spot] == src_slide):
                continue
            sim = max(0.0, 1.0 - (d ** 2) / 2.0)
            rows.append(src_spot);    cols.append(dst_spot);    weights.append(float(sim))
            rows.append(dst_spot);    cols.append(src_spot);    weights.append(float(sim))
            kept += 1
            if kept >= k_gene:
                break

    return np.array(rows), np.array(cols), np.array(weights, dtype="float32")


# =======================
# COSTRUZIONE GRAFO COMPLETO PER SPLIT
# =======================
# =======================
# COSTRUZIONE GRAFO COMPLETO PER SPLIT (SOLO ESPRESSIONE GENICA)
# =======================
import numpy as np


def build_graph_for_split(
        expr_df, img_df, adata,
        k_spatial, k_gene, metric, gene_intra_img,
        target_classes=("tumor", "stroma_group"),
):
    # ── 1. Allineamento iniziale basato sull'indice dell'espressione ──
    # Assumiamo che gli indici (node_ids) siano gli ID degli spot
    # (es. barcodes 'AAACAAGTATCTCCGT-1') e che img_df e expr_df li condividano.
    node_ids = expr_df.index.values

    # ── 2. Filtra solo le classi target ───────────────────────────────
    # Assicurati che img_df contenga gli stessi spot di expr_df
    label_col = img_df.loc[node_ids, "label_custom"]

    keep_mask = label_col.isin(target_classes).values
    if keep_mask.sum() == 0:
        raise RuntimeError(f"Nessun nodo con label in {target_classes} — controlla label_custom.")
    if keep_mask.sum() < len(node_ids):
        dropped = len(node_ids) - keep_mask.sum()
        print(f"  ⚠️ Filtrate {dropped} celle con label fuori da {target_classes}")

    # Applica la maschera di filtraggio
    node_ids = node_ids[keep_mask]
    label_col = label_col.iloc[keep_mask]

    # Mappa esplicita: stroma_group=0, tumor=1
    label_map = {"stroma_group": 0, "tumor": 1}
    labels = label_col.map(label_map).values.astype("int64")

    if np.any(np.isnan(labels.astype(float))):
        raise RuntimeError("Alcune label non mappate — controlla i valori di label_custom.")

    # ── 3. Estrai le node_features SOLTANTO dall'espressione genica ───
    expr_df = expr_df.loc[node_ids]
    X_genes = expr_df.select_dtypes(include=[np.number]).values.astype(np.float32)

    # Filtra anche l'oggetto adata agli stessi nodi
    adata = adata[node_ids].copy()

    id2idx = {sid: i for i, sid in enumerate(node_ids)}

    # ── 4. Costruzione Archi ──────────────────────────────────────────
    # Archi spaziali (tipo 0)
    r1, c1, w1 = build_spatial_edges(adata, node_ids, k_spatial, metric)
    e1_src = np.vectorize(id2idx.get)(r1)
    e1_dst = np.vectorize(id2idx.get)(c1)

    # Archi genici (tipo 1)
    r2, c2, w2 = build_long_edges_with_annoy(expr_df, k_gene, gene_intra_img)
    e2_src = np.vectorize(id2idx.get)(r2)
    e2_dst = np.vectorize(id2idx.get)(c2)

    edge_index = np.vstack([np.concatenate([e1_src, e2_src]),
                            np.concatenate([e1_dst, e2_dst])])
    edge_weight = np.concatenate([w1, w2]).astype("float32")
    edge_type = np.concatenate([np.zeros(len(w1), dtype="int64"),
                                np.ones(len(w2), dtype="int64")])

    return dict(
        node_ids=node_ids,
        node_features=X_genes,  # <-- Feature esclusive di espressione genica (es. 3000 HVG)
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
        "node_ids":       graph_dict["node_ids"],
        "node_features":  torch.tensor(graph_dict["node_features"]),
        "labels":         torch.tensor(graph_dict["labels"],      dtype=torch.long),
        "edge_index":     torch.tensor(graph_dict["edge_index"],  dtype=torch.long),
        "edge_weight":    torch.tensor(graph_dict["edge_weight"]),
        "edge_type":      torch.tensor(graph_dict["edge_type"],   dtype=torch.long),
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

    # ── mkdir una volta sola, fuori dal loop ──────────────────────────
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    expr_tr, expr_te, img_tr, img_te, ad_tr, ad_te = load_and_align_fold(fold, data_root, print_timing)

    for split, (expr_df, img_df, adata) in [
        ("train", (expr_tr, img_tr, ad_tr)),
        ("test",  (expr_te, img_te, ad_te)),
    ]:
        t0 = time.time()
        graph = build_graph_for_split(expr_df, img_df, adata, k_spatial, k_gene, spatial_metric, gene_intra_img)

        n_nodes = len(graph["node_ids"])
        n_edges = graph["edge_index"].shape[1]
        if print_timing:
            print(f"[Fold {fold} {split}] graph built in {time.time() - t0:.2f}s "
                  f"(nodes={n_nodes}, edges={n_edges})")
            print(f"{split.capitalize()} edge_type counts: {np.bincount(graph['edge_type'])}")

        # ── salva .pt (come prima) ────────────────────────────────────
        out_path = out_root / f"fold_{fold}_{split}.pt"
        save_graph_tensors(graph, out_path)

        # ── salva .npz per Graph_training.py ─────────────────────────
        prefix = f"{split}_fold{fold}"          # ← usa split del loop corrente, non graphs[fold]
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
            print(f"  [Fold {fold} {split}] .npz salvati → {prefix}_nodes.npz + _edges.npz")

    if print_timing:
        print(f"[Fold {fold}] total time {time.time() - t_fold:.2f}s")
