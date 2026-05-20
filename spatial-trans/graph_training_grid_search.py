#!/usr/bin/env python3
# =============================================================================
# graph_training.py
# Conversione completa del notebook graph_training.ipynb in un unico file Python.
# Tutte le sezioni sono funzioni richiamabili da main().
#
# Utilizzo:
#   python graph_training.py                        # pipeline completa
#   python graph_training.py --mode search          # solo hyperparameter search
#   python graph_training.py --mode final           # solo final training
#   python graph_training.py --mode ensemble        # solo ensemble evaluation
#   python graph_training.py --data-root /path/folds --seed 0 --no-rgat
# =============================================================================

import argparse
import gc
import importlib
import json
import math
import os
import random
import subprocess
import sys
import warnings
from copy import deepcopy
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.nn import RGCNConv, GATv2Conv, RGATConv
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore")
torch.set_float32_matmul_precision("high")

# =============================================================================
# SETUP
# =============================================================================

def ensure_pkg(pkg: str, pip_name: str = None) -> None:
    """Installa il pacchetto pip se non disponibile nell'ambiente."""
    pip_name = pip_name or pkg
    try:
        importlib.import_module(pkg)
        print(f"✅ {pkg} already available")
    except Exception:
        print(f"🔧 Installing {pip_name}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])


def seed_everything(seed: int = 42) -> None:
    """Fissa tutti i seed per riproducibilità."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# =============================================================================
# CONFIGURAZIONE GLOBALE
# =============================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_ROOT = Path("/data/graph_folds")
OUT_DIR   = Path("output/graph_results")
MODELS_DIR = OUT_DIR / "saved_models"
SEARCH_DIR = OUT_DIR / "search"
EVAL_DIR   = OUT_DIR / "eval"
FINAL_DIR  = OUT_DIR / "final"

FOLDS         = list(range(6))
NUM_CLASSES   = 2
NUM_RELATIONS = 2
SEED          = 42

LABEL_MAP     = {"stroma_group": 0, "tumor": 1}
INV_LABEL_MAP = {0: "stroma_group", 1: "tumor"}

RUN_MAIN_SEARCH  = True
RUN_RGAT_SEARCH  = True
SEARCH_MODELS    = ["RGCN", "GATv2","GATv2Het"]
MAIN_SEARCH_FOLDS = FOLDS
RGAT_SEARCH_FOLDS = FOLDS

SEARCH_STD_PENALTY      = 0.25
ENSEMBLE_MIN_IMPROVEMENT = 0.002
ENSEMBLE_STD_TOL         = 0.01
REFERENCE_FOLD           = 0

GRID_SEARCH_LIMIT = None  # None = valuta tutte le combinazioni valide della griglia

EDGE_TYPE_INFO = {0: "intra", 1: "inter"}
DEFAULT_INFERENCE_RELATION_TYPE = 0

MODEL_SEED_OFFSETS = {"RGCN": 101, "GATv2": 202, "RGAT": 303}

MODEL_DEFAULTS = {
    "RGCN": {
        "hidden_dim": 128, "num_layers": 3, "dropout": 0.2,
        "lr": 1e-3, "weight_decay": 1e-4, "optimizer_name": "AdamW",
        "loss_type": "focal", "focal_gamma": 2.0,
        "epochs": 150, "patience": 20, "eval_every": 10, "grad_clip": 1.0,
    },
    "GATv2": {
        "hidden_dim": 128, "num_layers": 3, "heads": 4, "dropout": 0.2,
        "lr": 1e-3, "weight_decay": 1e-4, "optimizer_name": "AdamW",
        "loss_type": "focal", "focal_gamma": 2.0,
        "epochs": 150, "patience": 20, "eval_every": 10, "grad_clip": 1.0,
    },

    "RGAT": {
        "hidden_dim": 64, "num_layers": 3, "heads": 2, "dropout": 0.1,
        "lr": 5e-4, "weight_decay": 1e-4, "optimizer_name": "AdamW",
        "loss_type": "focal", "focal_gamma": 2.0,
        "epochs": 120, "patience": 15, "eval_every": 10, "grad_clip": 1.0,
    }
}
GRID_SEARCH_SPACE = {
    "RGCN": {
        "hidden_dim":      [64, 128],
        "num_layers":      [2, 3],
        "dropout":         [0.1, 0.3],
        "lr":              [1e-4, 1e-3],
        "weight_decay":    [0.0, 1e-4],
        "optimizer_name":  ["Adam", "AdamW"],
        "loss_type":       ["ce", "focal"],
        # --- parametri fissi ---
        "focal_gamma":     [2.0],       # standard literature value
        "epochs":          [200],       # alto, early stopping lo limita
        "patience":        [20],        # ~10% di epochs
        "eval_every":      [5],
        "grad_clip":       [1.0],       # valore sicuro standard
    },
    "GATv2": {
        "hidden_dim":      [64, 128],
        "num_layers":      [2, 3],
        "heads":           [2, 4,8],
        "dropout":         [0.1, 0.3],
        "lr":              [1e-4, 1e-3],
        "weight_decay":    [0.0, 1e-4],
        "optimizer_name":  ["Adam", "AdamW"],
        "loss_type":       ["ce", "focal"],
        "focal_gamma":     [2.0],
        "epochs":          [200],
        "patience":        [20],
        "eval_every":      [5],
        "grad_clip":       [1.0],
    },

    "RGAT": {
        "hidden_dim":      [32, 64,128],
        "num_layers":      [2, 3],
        "heads":           [2, 4],
        "dropout":         [0.1, 0.2],
        "lr":              [5e-4, 1e-3],
        "weight_decay":    [0.0, 1e-4],
        "optimizer_name":  ["Adam", "AdamW"],
        "loss_type":       ["ce", "focal"],
        "focal_gamma":     [2.0],
        "epochs":          [160],
        "patience":        [15],
        "eval_every":      [5],
        "grad_clip":       [1.0],
    },
}
GRID_SEARCH_SPACE["GATv2Het"] = {
    **GRID_SEARCH_SPACE["GATv2"],    # stessa griglia di GATv2
    "edge_type_emb_dim": [4, 8, 16], # + sweep sull'embedding
}

MODEL_DEFAULTS["GATv2Het"] = {
    **MODEL_DEFAULTS["GATv2"],       # eredita tutti i default di GATv2
    "edge_type_emb_dim": 8,          # solo questo in più
}

NUMERIC_KEYS = {
    "hidden_dim", "num_layers", "heads", "dropout", "lr",
    "weight_decay", "focal_gamma", "epochs", "patience",
    "eval_every", "grad_clip",
}

# Stato globale (dati + maschere) – popolato da setup_data()
graphs: dict = {}
MASKS: dict  = {}
IN_DIM: int  = 0


# =============================================================================
# DATI
# =============================================================================

def infer_available_folds(data_root: Path) -> list:
    """Rileva automaticamente i fold disponibili nella cartella dati."""
    train_folds = sorted({
        int(p.stem.split("_fold")[1].split("_")[0])
        for p in data_root.glob("train_fold*_nodes.npz")
    })
    test_folds = sorted({
        int(p.stem.split("_fold")[1].split("_")[0])
        for p in data_root.glob("test_fold*_nodes.npz")
    })
    folds = sorted(set(train_folds).intersection(test_folds))
    if not folds:
        raise RuntimeError(f"No folds found in {data_root}")
    return folds


def load_graph_npz(fold: int, split: str, data_root: Path = None) -> Data:
    """
    Carica un grafo da file .npz (nodes + edges).

    Args:
        fold:      indice del fold (es. 0..5)
        split:     "train" o "test"
        data_root: cartella radice dei dati (default: DATA_ROOT globale)

    Returns:
        torch_geometric.data.Data con x, y, edge_index, edge_type, edge_weight
    """
    root = data_root or DATA_ROOT
    prefix = f"{split}_fold{fold}"
    nodes  = np.load(root / f"{prefix}_nodes.npz", allow_pickle=True)
    edges  = np.load(root / f"{prefix}_edges.npz", allow_pickle=True)

    data = Data(
        x=torch.as_tensor(nodes["node_features"], dtype=torch.float32),
        y=torch.as_tensor(nodes["labels"],        dtype=torch.long),
        edge_index=torch.as_tensor(edges["edge_index"], dtype=torch.long),
        edge_type  =torch.as_tensor(edges["edge_type"],   dtype=torch.long),
        edge_weight=torch.as_tensor(edges["edge_weight"],  dtype=torch.float32),
    )
    if "node_ids" in nodes.files:
        data.node_ids = np.array(nodes["node_ids"]).astype(str)

    print(f"✓ {prefix}: {data.num_nodes:5d} nodes | {data.edge_index.shape[1]:7d} edges ✓")
    nodes.close(); edges.close()
    return data


def make_train_val_masks_stratified(
    y, train_ratio: float = 0.8, seed: int = 42
):
    """
    Genera maschere train/val stratificate per classe.

    Args:
        y:           label tensor o array
        train_ratio: frazione di nodi per il training
        seed:        seed per il generatore

    Returns:
        (train_mask, val_mask) come tensori bool
    """
    y = torch.as_tensor(y, dtype=torch.long)
    n = y.numel()
    g = torch.Generator()
    g.manual_seed(seed)

    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask   = torch.zeros(n, dtype=torch.bool)

    for cls in torch.unique(y).tolist():
        idx  = torch.where(y == cls)[0]
        perm = idx[torch.randperm(idx.numel(), generator=g)]
        n_train = max(1, int(train_ratio * perm.numel()))
        n_train = min(n_train, perm.numel() - 1) if perm.numel() > 1 else perm.numel()
        train_mask[perm[:n_train]] = True
        val_mask[perm[n_train:]]   = True

    if val_mask.sum() == 0:
        raise RuntimeError("Empty validation mask: check train_ratio or class distribution.")
    return train_mask, val_mask


def setup_data(data_root: Path = None, seed: int = None) -> None:
    """
    Carica tutti i grafi e genera le maschere stratificate.
    Popola le variabili globali graphs, MASKS, IN_DIM, FOLDS.

    Args:
        data_root: cartella radice (sovrascrive DATA_ROOT)
        seed:      seed base (sovrascrive SEED)
    """
    global graphs, MASKS, IN_DIM, FOLDS, MAIN_SEARCH_FOLDS, RGAT_SEARCH_FOLDS

    root = data_root or DATA_ROOT
    s    = seed if seed is not None else SEED

    FOLDS = infer_available_folds(root)
    MAIN_SEARCH_FOLDS = FOLDS
    RGAT_SEARCH_FOLDS = FOLDS
    print("Folds found:", FOLDS)

    graphs = {
        fold: {
            "train": load_graph_npz(fold, "train", root),
            "test":  load_graph_npz(fold, "test",  root),
        }
        for fold in FOLDS
    }

    IN_DIM = graphs[FOLDS[0]]["train"].x.shape[1]
    print("Input dim:", IN_DIM)

    MASKS = {
        fold: make_train_val_masks_stratified(
            graphs[fold]["train"].y, train_ratio=0.8, seed=s + fold
        )
        for fold in FOLDS
    }
    print("✅ Fixed stratified train/val masks for all folds")


def cosine_similarity_matrix(A, B, eps: float = 1e-8) -> np.ndarray:
    """Matrice di similarità coseno tra righe di A e righe di B."""
    A = np.asarray(A, dtype=np.float32)
    B = np.asarray(B, dtype=np.float32)
    A = A / np.clip(np.linalg.norm(A, axis=1, keepdims=True), eps, None)
    B = B / np.clip(np.linalg.norm(B, axis=1, keepdims=True), eps, None)
    return A @ B.T


# =============================================================================
# LOSS
# =============================================================================

class FocalLoss(nn.Module):
    """Focal Loss con alpha per bilanciamento classi."""

    def __init__(self, alpha=None, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha     = alpha
        self.gamma     = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)

        if self.alpha is None:
            alpha_t = torch.ones_like(ce)
        else:
            alpha   = self.alpha.to(logits.device)
            alpha_t = alpha[targets]

        loss = alpha_t * ((1 - pt) ** self.gamma) * ce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def make_focal_alpha(y_train: torch.Tensor) -> torch.Tensor:
    """Calcola alpha inversamente proporzionale alla frequenza di classe."""
    counts = torch.bincount(y_train, minlength=NUM_CLASSES).float()
    counts = torch.clamp(counts, min=1.0)
    inv    = 1.0 / counts
    return inv / inv.sum()


def build_criterion(cfg: dict, y_train: torch.Tensor) -> nn.Module:
    """
    Istanzia la loss in base al campo cfg["loss_type"].

    Args:
        cfg:     dizionario di configurazione del modello
        y_train: label del set di training per calcolare alpha

    Returns:
        FocalLoss o CrossEntropyLoss
    """
    if cfg["loss_type"] == "focal":
        return FocalLoss(alpha=make_focal_alpha(y_train), gamma=cfg["focal_gamma"])
    return nn.CrossEntropyLoss()


# =============================================================================
# MODELLI
# =============================================================================

class WeightedRGCNConv(RGCNConv):
    """RGCNConv con supporto ai pesi degli archi (edge_weight)."""
    propagate_type = {"x": torch.Tensor, "edge_weight": torch.Tensor}

    def forward(self, x, edge_index, edge_type, edge_weight):
        if isinstance(x, tuple):
            raise NotImplementedError("Solo x come Tensor, non tuple.")
        if self.num_bases is not None or self.num_blocks is not None:
            raise NotImplementedError("Non supporta bases/blocks.")

        out = torch.zeros(x.size(0), self.out_channels, device=x.device, dtype=x.dtype)
        for rel in range(self.num_relations):
            mask = (edge_type == rel)
            if not torch.any(mask):
                continue
            h   = x @ self.weight[rel]
            out = out + self.propagate(
                edge_index[:, mask], x=h, edge_weight=edge_weight[mask], size=None
            )
        if self.root  is not None: out = out + x @ self.root
        if self.bias  is not None: out = out + self.bias
        return out

    def message(self, x_j, edge_weight):
        return x_j * edge_weight.view(-1, 1)


class RGCNModel(nn.Module):
    """RGCN multi-layer con edge weights."""


    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int,
        num_relations: int = 2, num_layers: int = 3, dropout: float = 0.2
    ):
        super().__init__()
        assert num_layers >= 2
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.convs = nn.ModuleList([
            WeightedRGCNConv(dims[i], dims[i + 1], num_relations=num_relations)
            for i in range(num_layers)
        ])
        self.dropout = dropout

    def forward(self, x, edge_index, edge_type, edge_weight):
        for conv in self.convs[:-1]:
            x = F.relu(conv(x, edge_index, edge_type, edge_weight))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.convs[-1](x, edge_index, edge_type, edge_weight)


class GATv2Model(nn.Module):
    """GATv2 multi-layer con edge features."""

    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int,
        num_layers: int = 3, heads: int = 4, dropout: float = 0.2
    ):
        super().__init__()
        assert num_layers >= 2
        assert hidden_dim % heads == 0, "hidden_dim deve essere divisibile per heads"

        def make_conv(in_ch, out_ch, n_heads, concat):
            return GATv2Conv(
                in_channels=in_ch, out_channels=out_ch, heads=n_heads,
                concat=concat, dropout=dropout, edge_dim=1, add_self_loops=False,
            )

        self.hidden_layers = nn.ModuleList()
        self.hidden_layers.append(make_conv(in_dim, hidden_dim // heads, heads, True))
        for _ in range(num_layers - 2):
            self.hidden_layers.append(make_conv(hidden_dim, hidden_dim // heads, heads, True))
        self.out_conv = make_conv(hidden_dim, out_dim, 1, False)
        self.dropout  = dropout

    def forward(self, x, edge_index, edge_attr):
        for conv in self.hidden_layers:
            x = F.relu(conv(x, edge_index, edge_attr))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.out_conv(x, edge_index, edge_attr)

class GATv2Het(nn.Module):
    """GATv2 multi-layer con edge features: peso + tipo arco (spaziale/genico)."""

    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int,
        num_layers: int = 3, heads: int = 4, dropout: float = 0.2,
        edge_type_emb_dim: int = 8,   # ← nuovo: dim embedding tipo arco
    ):
        super().__init__()
        assert num_layers >= 2
        assert hidden_dim % heads == 0

        # Embedding learnable del tipo di arco (0=spaziale, 1=genico)
        self.edge_type_emb = nn.Embedding(2, edge_type_emb_dim)

        # edge_dim = 1 (peso) + edge_type_emb_dim (tipo)
        edge_dim = 1 + edge_type_emb_dim

        def make_conv(in_ch, out_ch, n_heads, concat):
            return GATv2Conv(
                in_channels=in_ch, out_channels=out_ch, heads=n_heads,
                concat=concat, dropout=dropout,
                edge_dim=edge_dim,          # ← aggiornato
                add_self_loops=False,
            )

        self.hidden_layers = nn.ModuleList()
        self.hidden_layers.append(make_conv(in_dim, hidden_dim // heads, heads, True))
        for _ in range(num_layers - 2):
            self.hidden_layers.append(make_conv(hidden_dim, hidden_dim // heads, heads, True))
        self.out_conv = make_conv(hidden_dim, out_dim, 1, False)
        self.dropout  = dropout

    def forward(self, x, edge_index, edge_weight, edge_type):
        # Costruisce edge_attr: [E, 1 + edge_type_emb_dim]
        type_emb  = self.edge_type_emb(edge_type)              # [E, emb_dim]
        edge_attr = torch.cat([edge_weight.unsqueeze(-1),       # [E, 1]
                               type_emb], dim=1)               # [E, 1+emb_dim]

        for conv in self.hidden_layers:
            x = F.relu(conv(x, edge_index, edge_attr))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.out_conv(x, edge_index, edge_attr)






class RGATModel(nn.Module):
    """RGAT multi-layer con proiezione iniziale e LayerNorm."""

    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int,
        num_relations: int = 2, num_layers: int = 3,
        heads: int = 2, dropout: float = 0.2
    ):
        super().__init__()
        assert num_layers >= 2
        self.input_proj = nn.Linear(in_dim, hidden_dim, bias=False)
        self.input_norm = nn.LayerNorm(hidden_dim)

        def make_rgat(in_ch, out_ch, n_heads):
            return RGATConv(
                in_channels=in_ch, out_channels=out_ch,
                num_relations=num_relations, heads=n_heads,
                concat=False, edge_dim=1, dropout=0.0,
                attention_mechanism="across-relation",
                attention_mode="additive-self-attention",
            )

        self.hidden_layers = nn.ModuleList([
            make_rgat(hidden_dim, hidden_dim, heads)
            for _ in range(num_layers - 1)
        ])
        self.out_conv = make_rgat(hidden_dim, out_dim, 1)
        self.dropout  = dropout

    def forward(self, x, edge_index, edge_type, edge_attr):
        x = F.dropout(self.input_norm(F.relu(self.input_proj(x))), p=self.dropout, training=self.training)
        for conv in self.hidden_layers:
            x = F.relu(conv(x, edge_index, edge_type=edge_type, edge_attr=edge_attr))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.out_conv(x, edge_index, edge_type=edge_type, edge_attr=edge_attr)


# =============================================================================
# CONFIG HELPERS
# =============================================================================

def stable_model_seed(model_name: str, base_seed: int = None) -> int:
    """Seed stabile e unico per ogni architettura."""
    return (base_seed or SEED) + MODEL_SEED_OFFSETS[model_name]


def normalize_cfg(model_name: str, cfg: dict) -> dict:
    """Combina i defaults del modello con la cfg fornita."""
    out = deepcopy(MODEL_DEFAULTS[model_name])
    out.update(cfg)
    return out


def valid_cfg(model_name: str, cfg: dict) -> bool:
    """Verifica che la configurazione sia valida (patience < epochs, heads divisibile, ecc.)."""
    cfg = normalize_cfg(model_name, cfg)
    if cfg["patience"] >= cfg["epochs"]:
        return False
    if model_name == "GATv2" and (cfg["hidden_dim"] % cfg["heads"] != 0):
        return False
    return True


def cfg_to_key(model_name: str, cfg: dict) -> str:
    """Serializza la configurazione in stringa univoca per deduplicazione."""
    return json.dumps({"model": model_name, **normalize_cfg(model_name, cfg)}, sort_keys=True)


def cfg_to_short_name(model_name: str, cfg: dict) -> str:
    """Nome breve della configurazione per logging."""
    cfg = normalize_cfg(model_name, cfg)
    return "__".join([model_name] + [f"{k}={cfg[k]}" for k in sorted(cfg)])


def make_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """Istanzia Adam o AdamW in base a cfg["optimizer_name"]."""
    kwargs = {"lr": cfg["lr"], "weight_decay": cfg["weight_decay"]}
    if cfg["optimizer_name"] == "Adam":
        return torch.optim.Adam(model.parameters(), **kwargs)
    if cfg["optimizer_name"] == "AdamW":
        return torch.optim.AdamW(model.parameters(), **kwargs)
    raise ValueError(cfg["optimizer_name"])


def build_model(model_name: str, in_dim: int, out_dim: int, cfg: dict) -> nn.Module:
    """
    Factory per la costruzione del modello GNN.

    Args:
        model_name: "RGCN", "GATv2" o "RGAT"
        in_dim:     dimensione delle feature in ingresso
        out_dim:    numero di classi
        cfg:        dizionario di iperparametri

    Returns:
        nn.Module istanziato
    """
    cfg = normalize_cfg(model_name, cfg)
    if model_name == "RGCN":
        return RGCNModel(
            in_dim=in_dim, hidden_dim=cfg["hidden_dim"], out_dim=out_dim,
            num_relations=NUM_RELATIONS, num_layers=cfg["num_layers"], dropout=cfg["dropout"],
        )
    if model_name == "GATv2":
        return GATv2Model(
            in_dim=in_dim, hidden_dim=cfg["hidden_dim"], out_dim=out_dim,
            num_layers=cfg["num_layers"], heads=cfg["heads"], dropout=cfg["dropout"],
        )
    if model_name == "RGAT":
        return RGATModel(
            in_dim=in_dim, hidden_dim=cfg["hidden_dim"], out_dim=out_dim,
            num_relations=NUM_RELATIONS, num_layers=cfg["num_layers"],
            heads=cfg["heads"], dropout=cfg["dropout"],
        )
    if model_name == "GATv2Het":
        return GATv2Het(
            in_dim=in_dim, hidden_dim=cfg["hidden_dim"], out_dim=out_dim,
            num_layers=cfg["num_layers"], heads=cfg["heads"], dropout=cfg["dropout"],
            edge_type_emb_dim=cfg.get("edge_type_emb_dim", 8),
        )
    raise ValueError(f"Unknown model: {model_name}")


# =============================================================================
# UTILITY TRAINING
# =============================================================================

def cleanup() -> None:
    """Libera memoria CPU e GPU."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def move_data_to_device(data: Data, device) -> Data:
    """Sposta tutti i tensori del grafo sul device specificato."""
    data = data.clone()
    for attr in ("x", "y", "edge_index", "edge_type", "edge_weight", "train_mask", "val_mask"):
        if hasattr(data, attr) and getattr(data, attr) is not None:
            setattr(data, attr, getattr(data, attr).to(device))
    return data


def forward_by_model(model_name: str, model: nn.Module, data: Data) -> torch.Tensor:
    """Esegue il forward pass con la firma corretta per ogni architettura."""
    if model_name == "RGCN":
        return model(data.x, data.edge_index, data.edge_type, data.edge_weight)
    if model_name == "GATv2":
        return model(data.x, data.edge_index, data.edge_weight.unsqueeze(-1))
    if model_name == "RGAT":
        return model(data.x, data.edge_index, data.edge_type, data.edge_weight.unsqueeze(-1))
    if model_name == "GATv2Het":
        # ora passa edge_weight e edge_type separatamente
        return model(data.x, data.edge_index, data.edge_weight, data.edge_type)
    raise ValueError(model_name)


def compute_metrics_from_logits(logits: torch.Tensor, y_true: torch.Tensor) -> dict:
    """Calcola accuracy, precision, recall, F1 dai logit grezzi."""
    pred = logits.argmax(dim=1).detach().cpu().numpy()
    y_np = y_true.detach().cpu().numpy()
    acc  = accuracy_score(y_np, pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_np, pred, average="binary", pos_label=1, zero_division=0
    )
    # ── Metriche per classe ───────────────────────────────────────────
    prec_pc, rec_pc, f1_pc, support_pc = precision_recall_fscore_support(
        y_np, pred, average=None, labels=list(range(NUM_CLASSES)), zero_division=0
    )
    per_class = {
        INV_LABEL_MAP[i]: {
            "precision": float(prec_pc[i]),
            "recall": float(rec_pc[i]),
            "f1": float(f1_pc[i]),
            "support": int(support_pc[i]),
        }
        for i in range(NUM_CLASSES)
    }
    return {"acc": float(acc), "precision": float(prec), "recall": float(rec), "f1": float(f1),"per_class": per_class}


def evaluate_split(
    model_name: str, model: nn.Module, data: Data, mask=None
) -> dict:
    """
    Valuta il modello su un'intera partizione (o subset tramite mask).

    Args:
        model_name: nome architettura
        model:      modello PyTorch
        data:       grafo su device
        mask:       maschera bool opzionale (None = tutti i nodi)

    Returns:
        dizionario con acc, precision, recall, f1
    """
    model.eval()
    with torch.no_grad():
        logits = forward_by_model(model_name, model, data)
        if mask is not None:
            logits = logits[mask]
            y_true = data.y[mask]
        else:
            y_true = data.y
    return compute_metrics_from_logits(logits, y_true)


def get_probabilities(
    model_name: str, model: nn.Module, data: Data, mask=None
) -> torch.Tensor:
    """
    Restituisce probabilità softmax (N, NUM_CLASSES) su CPU.

    Args:
        model_name: nome architettura
        model:      modello PyTorch
        data:       grafo su device
        mask:       maschera opzionale

    Returns:
        Tensor di probabilità
    """
    model.eval()
    with torch.no_grad():
        logits = forward_by_model(model_name, model, data)
        if mask is not None:
            logits = logits[mask]
        return torch.softmax(logits, dim=1).cpu()


def print_confusion_report(
    title: str,
    probs_list: list,
    ytrue_list: list,
) -> None:
    """
    Stampa matrice di confusione + metriche per classe aggregando su tutti i fold.

    Args:
        title:      titolo della tabella
        probs_list: lista di Tensor (N, NUM_CLASSES) – uno per fold
        ytrue_list: lista di Tensor (N,) – uno per fold
    """
    all_pred = torch.cat([p.argmax(dim=1) for p in probs_list]).numpy()
    all_true = torch.cat(ytrue_list).numpy()

    cm    = confusion_matrix(all_true, all_pred, labels=list(range(NUM_CLASSES)))
    total = cm.sum()
    prec, rec, f1, support = precision_recall_fscore_support(
        all_true, all_pred, labels=list(range(NUM_CLASSES)),
        average=None, zero_division=0,
    )
    acc_global  = accuracy_score(all_true, all_pred)
    class_names = [INV_LABEL_MAP[i] for i in range(NUM_CLASSES)]

    col_w = 20
    print("=" * 72)
    print(f" CONFUSION MATRIX - {title}")
    print("=" * 72)
    print(f" {'':<22s}" + "".join(f"{'pred_' + c:<{col_w}s}" for c in class_names))
    for i, cname in enumerate(class_names):
        row = "".join(f"{cm[i, j]:<{col_w}d}" for j in range(NUM_CLASSES))
        print(f" {'true_' + cname:<22s}{row}")

    print()
    print(f" {'Label':<22s} {'Support':>8s} {'Accuracy':>10s} {'Recall':>10s} {'Precision':>12s} {'F1':>10s}")
    print(f" {'-' * 74}")
    for i, cname in enumerate(class_names):
        tp     = cm[i, i]
        fn     = cm[i, :].sum() - tp
        fp     = cm[:, i].sum() - tp
        tn     = total - tp - fn - fp
        cls_acc = (tp + tn) / total if total > 0 else float("nan")
        print(f" {cname:<22s} {int(support[i]):>8d} {cls_acc:>10.4f} {rec[i]:>10.4f} {prec[i]:>12.4f} {f1[i]:>10.4f}")

    print(f"\n {'OVERALL':<22s} {int(total):>8d} {acc_global:>10.4f}")
    print("=" * 72)


# =============================================================================
# SAVE / LOAD MODELLI
# =============================================================================

def save_state_dict_cpu(model: nn.Module, path: Path) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)


def save_cfg_json(cfg: dict, path: Path) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)


def load_cfg_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def get_model_dir(model_name: str, tag: str) -> Path:
    return MODELS_DIR / model_name / tag


def get_model_path(model_name: str, tag: str, fold: int) -> Path:
    return get_model_dir(model_name, tag) / f"{model_name.lower()}_fold{fold}.pt"


def get_cfg_path(model_name: str, tag: str) -> Path:
    return get_model_dir(model_name, tag) / "config.json"


def save_fold_model(
    model_name: str, tag: str, fold: int, cfg: dict, model: nn.Module
) -> None:
    """Salva state_dict e config JSON di un modello addestrato su un fold."""
    save_state_dict_cpu(model, get_model_path(model_name, tag, fold))
    save_cfg_json(cfg, get_cfg_path(model_name, tag))


def load_saved_fold_model(
    model_name: str, tag: str, fold: int,
    in_dim: int, out_dim: int = None, device: str = "cpu"
) -> tuple:
    """
    Carica da disco un modello precedentemente salvato.

    Returns:
        (model, cfg) con modello già in eval mode sul device
    """
    out_dim = out_dim or NUM_CLASSES
    cfg     = load_cfg_json(get_cfg_path(model_name, tag))
    model   = build_model(model_name, in_dim, out_dim, cfg)
    state   = torch.load(get_model_path(model_name, tag, fold), map_location=device)
    model.load_state_dict(state)
    return model.to(device).eval(), cfg


# =============================================================================
# METRICHE AGGREGATE
# =============================================================================

def summarize_cv(df: pd.DataFrame) -> dict:
    """Calcola statistiche aggregate su un DataFrame di risultati cross-validation."""
    ok = df[df["status"] == "OK"].copy()
    if len(ok) == 0:
        return {k: np.nan for k in [
            "n_folds_ok", "mean_val_acc", "std_val_acc",
            "mean_val_f1", "std_val_f1", "mean_test_acc", "std_test_acc",
            "mean_test_f1", "std_test_f1", "median_best_epoch",
        ]} | {"n_folds_ok": 0}

    out = {
        "n_folds_ok":        int(len(ok)),
        "mean_val_acc":      float(ok["val_acc"].mean()),
        "std_val_acc":       float(ok["val_acc"].std(ddof=1)) if len(ok) > 1 else 0.0,
        "mean_val_f1":       float(ok["val_f1"].mean()),
        "std_val_f1":        float(ok["val_f1"].std(ddof=1)) if len(ok) > 1 else 0.0,
        "median_best_epoch": int(np.median(ok["best_epoch"])) if len(ok) > 0 else np.nan,
    }
    for metric in ("test_acc", "test_f1"):
        if metric in ok.columns and ok[metric].notna().any():
            out[f"mean_{metric}"] = float(ok[metric].mean())
            out[f"std_{metric}"]  = float(ok[metric].std(ddof=1)) if len(ok) > 1 else 0.0
        else:
            out[f"mean_{metric}"] = np.nan
            out[f"std_{metric}"]  = np.nan
    return out


def compute_search_score(summary: dict) -> float:
    """Compatibilità retroattiva: restituisce il mean_val_f1 usato per la selezione."""
    if summary["n_folds_ok"] == 0 or math.isnan(summary["mean_val_f1"]):
        return -1e9
    return summary["mean_val_f1"]


def print_and_save_full_metrics(
    df: pd.DataFrame, out_path: Path, title: str
) -> None:
    """Salva CSV e stampa colonne principali del DataFrame di metriche."""
    out_path.parent.mkdir(exist_ok=True, parents=True)
    df.to_csv(out_path, index=False)
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)
    cols = [c for c in df.columns
            if c in ("model", "fold", "status")
            or c.endswith("_acc") or c.endswith("_recall") or c.endswith("_f1")]
    print(df[cols or df.columns.tolist()].round(4).to_string(index=False))


# =============================================================================
# TRAINING
# =============================================================================

def train_single_fold(
    model_name: str,
    fold: int,
    cfg: dict,
    evaluate_test: bool = False,
    verbose: bool = False,
    save_tag: str = None,
) -> dict:
    """
    Addestra il modello su un singolo fold con early stopping su val_f1.

    Args:
        model_name:    "RGCN", "GATv2" o "RGAT"
        fold:          indice del fold
        cfg:           dizionario di iperparametri
        evaluate_test: se True calcola metriche sul test set
        verbose:       se True stampa log per ogni eval_every
        save_tag:      se fornito, salva il modello con questo tag

    Returns:
        dizionario con status, best_epoch, val_*, test_*
    """
    cleanup()
    cfg = normalize_cfg(model_name, cfg)

    train_data = graphs[fold]["train"].clone()
    test_data  = graphs[fold]["test"].clone()
    train_mask, val_mask = MASKS[fold]
    train_data.train_mask = train_mask.clone()
    train_data.val_mask   = val_mask.clone()
    train_data = move_data_to_device(train_data, DEVICE)
    test_data  = move_data_to_device(test_data,  DEVICE)

    model     = build_model(model_name, train_data.x.shape[1], NUM_CLASSES, cfg).to(DEVICE)
    optimizer = make_optimizer(model, cfg)
    y_train   = train_data.y[train_data.train_mask]
    criterion = build_criterion(cfg, y_train)

    best_state, best_epoch, best_val_f1, patience_count = None, -1, -1.0, 0

    if verbose:
        print(f"\n{'='*80}")
        print(f"{model_name} | fold={fold} | cfg={cfg}")
        print(f"Tumor ratio train: {(train_data.y == 1).float().mean().item():.1%}")

    try:
        for epoch in range(cfg["epochs"]):
            model.train()
            optimizer.zero_grad()
            logits = forward_by_model(model_name, model, train_data)
            loss   = criterion(logits[train_data.train_mask], train_data.y[train_data.train_mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()

            if epoch % cfg["eval_every"] == 0:
                val_m = evaluate_split(model_name, model, train_data, train_data.val_mask)
                if verbose:
                    print(f"E {epoch:3d} | L:{loss.item():.4f} | ValAcc:{val_m['acc']:.4f} | ValF1:{val_m['f1']:.4f}")
                if val_m["f1"] > best_val_f1:
                    best_val_f1    = val_m["f1"]
                    best_epoch     = epoch
                    best_state     = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    patience_count = 0
                else:
                    patience_count += 1
                    if patience_count >= cfg["patience"]:
                        if verbose: print(f"Early stop @ epoch {epoch}")
                        break

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            cleanup()
            if verbose: print(f"❌ OOM on {model_name}, fold {fold}")
            return {
                "model": model_name, "fold": fold, "status": "OOM",
                "best_epoch": None,
                **{k: np.nan for k in ("val_acc","val_precision","val_recall","val_f1",
                                        "test_acc","test_precision","test_recall","test_f1")},
            }
        raise

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = cfg["epochs"] - 1

    model.load_state_dict(best_state)
    if save_tag is not None:
        save_fold_model(model_name, save_tag, fold, cfg, model)

    val_m  = evaluate_split(model_name, model, train_data, train_data.val_mask)
    test_m = evaluate_split(model_name, model, test_data, mask=None) if evaluate_test else {
        k: np.nan for k in ("acc","precision","recall","f1")
    }
    cleanup()

    def _flatten_per_class(metrics: dict, prefix: str) -> dict:
        """Trasforma per_class in colonne flat: {prefix}_{metric}_{class}."""
        out = {}
        for cls_name, cls_m in metrics.get("per_class", {}).items():
            for metric_name, val in cls_m.items():
                out[f"{prefix}_{metric_name}_{cls_name}"] = val
        return out

    return {
        "model": model_name, "fold": fold, "status": "OK",
        "best_epoch": int(best_epoch),
        # metriche aggregate val
        "val_acc": val_m["acc"], "val_precision": val_m["precision"],
        "val_recall": val_m["recall"], "val_f1": val_m["f1"],
        # metriche aggregate test
        "test_acc": test_m["acc"], "test_precision": test_m["precision"],
        "test_recall": test_m["recall"], "test_f1": test_m["f1"],
        # ── per classe ──────────────────────────────────────────────────
        **_flatten_per_class(val_m, "val"),
        **_flatten_per_class(test_m, "test"),
    }


def run_cv_for_config(
    model_name: str,
    cfg: dict,
    folds: list = None,
    evaluate_test: bool = False,
    verbose: bool = False,
    save_tag: str = None,
    stop_on_oom: bool = False,
) -> pd.DataFrame:
    """
    Addestra il modello su tutti i fold e restituisce un DataFrame con i risultati.

    Args:
        model_name:    architettura GNN
        cfg:           iperparametri
        folds:         lista fold da eseguire (default: tutti)
        evaluate_test: include metriche test
        verbose:       log dettagliato
        save_tag:      tag di salvataggio modello
        stop_on_oom:   interrompe al primo OOM

    Returns:
        pd.DataFrame con una riga per fold
    """
    folds = folds or FOLDS
    rows  = []
    for fold in folds:
        row = train_single_fold(
            model_name=model_name, fold=fold, cfg=cfg,
            evaluate_test=evaluate_test, verbose=verbose, save_tag=save_tag,
        )
        rows.append(row)
        if row["status"] != "OK" and stop_on_oom:
            break
    return pd.DataFrame(rows)


# =============================================================================
# HYPERPARAMETER SEARCH
# =============================================================================

def generate_grid_configs(
    model_name: str,
    search_space: dict,
    max_configs: int = None,
) -> list:
    """
    Genera tutte le configurazioni valide della griglia.

    Args:
        model_name: architettura
        search_space: dizionario {param: [valori]}
        max_configs: limite opzionale per debugging

    Returns:
        lista di dizionari cfg validi e unici
    """
    keys = sorted(search_space)
    values = [search_space[k] for k in keys]
    out, seen = [], set()
    for combo in product(*values):
        cfg = dict(zip(keys, combo))
        if not valid_cfg(model_name, cfg):
            continue
        key = cfg_to_key(model_name, cfg)
        if key in seen:
            continue
        seen.add(key)
        out.append(cfg)
        if max_configs is not None and len(out) >= max_configs:
            break
    return out


def evaluate_config_for_search(
    model_name: str,
    cfg: dict,
    stage_name: str,
    folds: list = None,
    verbose: bool = False,
) -> tuple:
    """
    Esegue CV per una singola configurazione e restituisce la riga di ricerca.

    La selezione della configurazione migliore avviene rispetto al mean_val_f1
    massimo sulla validation, senza penalizzazione sulla deviazione standard.

    Returns:
        (row_dict, fold_df)
    """
    folds = folds or FOLDS
    df = run_cv_for_config(
        model_name=model_name, cfg=cfg, folds=folds,
        evaluate_test=False, verbose=verbose, save_tag=None,
        stop_on_oom=(model_name == "RGAT"),
    )

    summary = summarize_cv(df)
    row = {
        "model": model_name,
        "stage": stage_name,
        "status": "OK" if summary["n_folds_ok"] > 0 else "FAIL",
        "selection_metric": summary["mean_val_f1"],
        "n_folds_ok": summary["n_folds_ok"],
        "mean_val_acc": summary["mean_val_acc"],
        "std_val_acc": summary["std_val_acc"],
        "mean_val_f1": summary["mean_val_f1"],
        "std_val_f1": summary["std_val_f1"],
        "median_best_epoch": summary["median_best_epoch"],
        "cfg_json": json.dumps(normalize_cfg(model_name, cfg), sort_keys=True),
    }
    if len(df) > 0 and (df["status"] != "OK").any():
        row["status"] = df[df["status"] != "OK"]["status"].iloc[0]
    return row, df


def run_grid_search(
    model_name: str,
    folds: list = None,
    verbose: bool = False,
    max_configs: int = None,
) -> dict:
    """
    Esegue una grid search canonica esaustiva.

    La best configuration viene scelta massimizzando il mean validation F1.
    Il learning rate è incluso esplicitamente nella griglia tramite il parametro lr.
    """
    folds = folds or FOLDS
    print(f"{'='*100}")
    print(f"🔎 GRID SEARCH | {model_name}")
    print(f"{'='*100}")

    all_cfgs = generate_grid_configs(
        model_name=model_name,
        search_space=GRID_SEARCH_SPACE[model_name],
        max_configs=max_configs,
    )
    print(f"Configurazioni valide totali: {len(all_cfgs)}")
    if len(all_cfgs) == 0:
        raise RuntimeError(f"No valid grid configurations for {model_name}")

    rows = []
    for i, cfg in enumerate(all_cfgs, 1):
        print(f"[{model_name}] Grid trial {i}/{len(all_cfgs)}")
        row, _ = evaluate_config_for_search(model_name, cfg, "grid", folds, verbose)
        rows.append(row)

    grid_df = pd.DataFrame(rows).sort_values(
        ["mean_val_f1", "std_val_f1", "mean_val_acc"],
        ascending=[False, True, False]
    ).reset_index(drop=True)
    grid_df.to_csv(SEARCH_DIR / f"{model_name.lower()}_grid_results.csv", index=False)

    best_cfg = json.loads(grid_df.iloc[0]["cfg_json"])
    save_cfg_json(best_cfg, SEARCH_DIR / f"{model_name.lower()}_best_cfg.json")
    print(f"Best cfg {model_name}:")
    print(json.dumps(best_cfg, indent=2))
    print(f"best mean_val_f1 = {grid_df.iloc[0]['mean_val_f1']:.6f}")

    return {
        "model": model_name,
        "best_cfg": best_cfg,
        "grid_df": grid_df,
    }


def train_final_models(

    search_results: dict,
    folds: list = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Addestra i modelli finali con le best config trovate durante la search.
    Salva i modelli su disco con tag "final".

    Args:
        search_results: dizionario {model_name: {"best_cfg": ...}}
        folds:          fold su cui addestrare (default: tutti)
        verbose:        log dettagliato

    Returns:
        pd.DataFrame con metriche val+test per fold e modello
    """
    folds = folds or FOLDS
    all_rows = []
    for model_name, res in search_results.items():
        best_cfg = res["best_cfg"]
        print(f"\n🏋 Final training | {model_name}")
        df = run_cv_for_config(
            model_name=model_name, cfg=best_cfg, folds=folds,
            evaluate_test=True, verbose=verbose, save_tag="final",
        )
        all_rows.append(df)

    final_df = pd.concat(all_rows, ignore_index=True)
    print_and_save_full_metrics(final_df, FINAL_DIR / "final_cv_results.csv", "FINAL CV RESULTS")

    per_class_cols = [c for c in final_df.columns
                      if any(cls in c for cls in INV_LABEL_MAP.values())]
    if per_class_cols:
        pc_df = final_df[["model", "fold", "status"] + per_class_cols].copy()
        pc_path = FINAL_DIR / "final_per_class_metrics.csv"
        pc_df.to_csv(pc_path, index=False)
        print("\n📊 Per-class metrics:")
        print(pc_df.round(4).to_string(index=False))
        print(f"✅ Saved → {pc_path}")
    # ─────────────────────────────────────────────────────────────────

    return final_df




# =============================================================================
# ENSEMBLE
# =============================================================================

def collect_probabilities(
    model_names_tags: list,
    folds: list = None,
    in_dim: int = None,
    split: str = "val",
) -> dict:
    """
    Raccoglie le probabilità di ogni modello su ogni fold.

    Args:
        model_names_tags: lista di tuple (model_name, tag)
        folds:            fold da considerare
        in_dim:           dimensione input (default: IN_DIM globale)
        split:            "val" per validation set, "test" per test set

    Returns:
        dizionario {fold: {(model_name, tag): probs_tensor}}
    """
    folds  = folds  or FOLDS
    in_dim = in_dim or IN_DIM
    result = {fold: {} for fold in folds}

    for fold in folds:
        train_data = graphs[fold]["train"].clone()
        test_data  = graphs[fold]["test"].clone()
        train_mask, val_mask = MASKS[fold]
        train_data.train_mask = train_mask.clone()
        train_data.val_mask   = val_mask.clone()
        train_data = move_data_to_device(train_data, DEVICE)
        test_data  = move_data_to_device(test_data,  DEVICE)

        for model_name, tag in model_names_tags:
            cfg_path = get_cfg_path(model_name, tag)
            if not cfg_path.exists():
                print(f"⚠️  Skipping {model_name}/{tag} fold {fold}: config not found")
                continue
            model, _ = load_saved_fold_model(model_name, tag, fold, in_dim, device=str(DEVICE))

            if split == "val":
                probs = get_probabilities(model_name, model, train_data, val_mask.to(DEVICE))
            else:
                probs = get_probabilities(model_name, model, test_data, mask=None)

            result[fold][(model_name, tag)] = probs
            del model
            cleanup()
    return result


def build_greedy_ensemble(
    probs_by_fold: dict,
    ytrue_by_fold: dict,
    min_improvement: float = None,
) -> list:
    """
    Costruisce un ensemble greedy selezionando iterativamente i modelli
    che massimizzano l'F1 medio sulle validation.

    Args:
        probs_by_fold:   {fold: {(model_name, tag): probs_tensor}}
        ytrue_by_fold:   {fold: y_true_tensor}
        min_improvement: soglia minima di miglioramento F1 (default: ENSEMBLE_MIN_IMPROVEMENT)

    Returns:
        lista di (model_name, tag) selezionati
    """
    min_imp   = min_improvement or ENSEMBLE_MIN_IMPROVEMENT
    folds     = list(probs_by_fold.keys())
    all_keys  = list(next(iter(probs_by_fold.values())).keys())
    selected  = []
    best_f1   = -1.0

    def avg_f1(keys):
        fold_f1s = []
        for fold in folds:
            if not all(k in probs_by_fold[fold] for k in keys):
                continue
            avg_p = torch.stack([probs_by_fold[fold][k] for k in keys]).mean(dim=0)
            pred  = avg_p.argmax(dim=1).numpy()
            y_np  = ytrue_by_fold[fold].numpy()
            _, _, f1, _ = precision_recall_fscore_support(
                y_np, pred, average="binary", pos_label=1, zero_division=0
            )
            fold_f1s.append(f1)
        return float(np.mean(fold_f1s)) if fold_f1s else -1.0

    for _ in range(len(all_keys)):
        best_candidate = None
        for k in all_keys:
            if k in selected:
                continue
            candidate_set = selected + [k]
            score = avg_f1(candidate_set)
            if score > best_f1 + min_imp:
                best_f1        = score
                best_candidate = k
        if best_candidate is None:
            break
        selected.append(best_candidate)
        print(f"  ➕ Ensemble: aggiunto {best_candidate} → avg_val_f1={best_f1:.4f}")

    return selected


def evaluate_ensemble_all_folds(
    ensemble_keys: list,
    split: str = "test",
    in_dim: int = None,
) -> pd.DataFrame:
    """
    Valuta l'ensemble finale su tutti i fold per il split specificato.

    Args:
        ensemble_keys: lista di (model_name, tag) selezionati dal greedy
        split:         "test" o "val"
        in_dim:        dimensione input (default: IN_DIM globale)

    Returns:
        pd.DataFrame con metriche per fold
    """
    in_dim = in_dim or IN_DIM
    rows   = []
    probs_list, ytrue_list = [], []

    for fold in FOLDS:
        test_data  = graphs[fold]["test"].clone()
        train_data = graphs[fold]["train"].clone()
        _, val_mask = MASKS[fold]

        test_data  = move_data_to_device(test_data,  DEVICE)
        train_data = move_data_to_device(train_data, DEVICE)

        fold_probs = []
        for model_name, tag in ensemble_keys:
            cfg_path = get_cfg_path(model_name, tag)
            if not cfg_path.exists():
                continue
            model, _ = load_saved_fold_model(model_name, tag, fold, in_dim, device=str(DEVICE))
            if split == "test":
                p = get_probabilities(model_name, model, test_data)
            else:
                p = get_probabilities(model_name, model, train_data, val_mask.to(DEVICE))
            fold_probs.append(p)
            del model; cleanup()

        if not fold_probs:
            continue

        avg_p  = torch.stack(fold_probs).mean(dim=0)
        y_true = test_data.y.cpu() if split == "test" else train_data.y[val_mask].cpu()
        probs_list.append(avg_p)
        ytrue_list.append(y_true)

        metrics = compute_metrics_from_logits(avg_p, y_true)
        rows.append({
            "fold":      fold,
            "model":     "+".join(f"{m}/{t}" for m, t in ensemble_keys),
            "status":    "OK",
            "test_acc":    metrics["acc"],
            "test_precision": metrics["precision"],
            "test_recall":    metrics["recall"],
            "test_f1":        metrics["f1"],
        })

    df = pd.DataFrame(rows)
    if len(df) > 0:
        print_confusion_report("ENSEMBLE", probs_list, ytrue_list)
        print_and_save_full_metrics(df, EVAL_DIR / "ensemble_results.csv", "ENSEMBLE EVAL")
    return df


# =============================================================================
# PIPELINE PRINCIPALE
# =============================================================================

def run_search_pipeline(search_models: list = None, run_rgat: bool = True, folds: list = None) -> dict:
    """
    Esegue la pipeline di grid search per tutti i modelli.

    La selezione finale è basata sul massimo mean_val_f1 sulla validation.
    """
    for p in (OUT_DIR, MODELS_DIR, SEARCH_DIR, EVAL_DIR, FINAL_DIR):
        p.mkdir(exist_ok=True, parents=True)

    models = list(search_models or SEARCH_MODELS)
    if run_rgat and "RGAT" not in models:
        models.append("RGAT")

    results = {}
    for model_name in models:
        results[model_name] = run_grid_search(
            model_name=model_name,
            folds=folds,
            verbose=False,
            max_configs=GRID_SEARCH_LIMIT,
        )
    return results


def run_final_pipeline(folds: list = None, search_dir=None) :
    """
    Carica le best config dalla search e addestra i modelli finali.
    Richiede che run_search_pipeline() sia già stato eseguito.

    Returns:
        pd.DataFrame con risultati finali
    """


    search_dir = Path(search_dir) if search_dir else SEARCH_DIR
    search_results = {}
    for cfg_path in search_dir.glob("*_best_cfg.json"):
        model_name = cfg_path.stem.replace("_best_cfg", "").upper()
        # normalizza nomi (es. "gatv2" → "GATv2")
        for m in ("RGCN", "GATv2","GATv2Het", "RGAT"):
            if model_name == m.upper():
                model_name = m
                break
        search_results[model_name] = {"best_cfg": load_cfg_json(cfg_path)}
        print(f"Loaded best cfg for {model_name}: {cfg_path}")

    if not search_results:
        raise RuntimeError("Nessuna best cfg trovata. Esegui prima run_search_pipeline().")

    return train_final_models(search_results, folds=folds, verbose=True)


def run_ensemble_pipeline(in_dim: int = None) -> pd.DataFrame:
    """
    Costruisce l'ensemble greedy dai modelli finali e ne valuta le performance.
    Richiede che run_final_pipeline() sia già stato eseguito.

    Returns:
        pd.DataFrame con metriche ensemble per fold
    """
    in_dim = in_dim or IN_DIM

    # Lista tutti i modelli finali disponibili
    model_tags = []
    for model_dir in MODELS_DIR.iterdir():
        if (model_dir / "final").exists():
            model_name = model_dir.name
            model_tags.append((model_name, "final"))

    if not model_tags:
        raise RuntimeError("Nessun modello finale trovato. Esegui prima run_final_pipeline().")

    print(f"Modelli disponibili per ensemble: {model_tags}")

    # Raccoglie probabilità validation
    probs_val = collect_probabilities(model_tags, split="val", in_dim=in_dim)
    ytrue_val = {fold: graphs[fold]["train"].y[MASKS[fold][1]] for fold in FOLDS}

    # Greedy ensemble
    ensemble_keys = build_greedy_ensemble(probs_val, ytrue_val)
    print(f"\n✅ Ensemble selezionato: {ensemble_keys}")

    # Valutazione test
    return evaluate_ensemble_all_folds(ensemble_keys, split="test", in_dim=in_dim)


