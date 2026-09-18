# main.py

from pathlib import Path
import argparse
import time
import os

import numpy as np
import pandas as pd
import torch

# Import “a pacchetto” dai tuoi moduli
from Processing_data import *
from Graph_construction_AB1 import *

# Modulo di training (accesso esplicito per chiarezza)
import graph_training_grid_search_unirelat as gtr
DATA_DIR = Path(r'../data/processed')
OUT_DIR = Path(r'../data/processed')
OUT_DIR.mkdir(exist_ok=True)

FOLDS = list(range(6))
LABEL_COL = 'label_custom'
DEFAULT_TARGET_CLASSES = ['tumor', 'stroma_group']
SPATIAL_DIR_TEMPLATE = "fold_{fold}_spatial"
SPATIAL_TRAIN_FILES = {
    "filtered": "adata_hvg_filtered.h5ad",
    "log1p" : "adata_hvg_log1p.h5ad",
    "hvg_info": "info_highly_variable_genes.csv"
}

# =======================
# Percorsi e configurazioni di base
# =======================

DATA_ROOT = Path(r"../data/processed")          # dati grezzi / processed
GRAPH_OUT_ROOT = Path(r"../data/processed/graph_folds")  # grafi .pt / .npz
TRAIN_OUT_ROOT = Path(r"output/graph_results")  # risultati training, modelli, log

FOLDS = list(range(6))

# Parametri grafo
K_SPATIAL = 10
SPATIAL_METRIC = "euclidean"

# Debug / timing
DEBUG = False
FOLD_IDX = 0
PRINT_TIMING = True

# Training
SEED = 42
SEARCH_MODELS = ["RGCN", "GATv2", "GATv2Het"]  # RGAT eventualmente aggiunto a parte


# =======================
# Parsing argomenti
# =======================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Multimodal graph construction + GNN training per spatial transcriptomics"
    )

    # Dati e output
    parser.add_argument(
        "--data_root",
        type=str,
        default=str(DATA_ROOT),
        help="Directory con i dati processed (CSV + H5AD)"
    )
    parser.add_argument(
        "--graph_out_root",
        type=str,
        default=str(GRAPH_OUT_ROOT),
        help="Directory dove salvare i grafi (file .pt / .npz)"
    )
    parser.add_argument(
        "--train_out_root",
        type=str,
        default=str(TRAIN_OUT_ROOT),
        help="Directory root per risultati del training (search, final, eval, modelli)"
    )

    # Parametri grafo
    parser.add_argument(
        "--k_spatial",
        type=int,
        default=K_SPATIAL,
        help="Numero di vicini per KNN spaziale"
    )
    parser.add_argument(
        "--spatial_metric",
        type=str,
        default=SPATIAL_METRIC,
        choices=["euclidean", "cosine"],
        help="Metrica per KNN spaziale"
    )

    # Debug / fold
    parser.add_argument(
        "--debug",
        action="store_true",
        default=DEBUG,
        help="Esegue solo su un fold (FOLD_IDX)"
    )
    parser.add_argument(
        "--fold_idx",
        type=int,
        default=FOLD_IDX,
        help="Indice del fold da eseguire in modalità debug"
    )
    parser.add_argument(
        "--print_timing",
        action="store_true",
        default=PRINT_TIMING,
        help="Stampa i tempi di esecuzione per fold e step"
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        default=False,
        help="Crea un archivio zip con tutti i file .pt generati"
    )

    # Training
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Seed per riproducibilità"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "search", "final"],
        help="Quale parte del training eseguire"
    )
    parser.add_argument(
        "--no_search",
        action="store_true",
        default=False,
        help="Salta la grid search (usa best cfg già salvate)"
    )
    parser.add_argument(
        "--no_final",
        action="store_true",
        default=False,
        help="Salta il final training"
    )
    parser.add_argument(
        "--no_ensemble",
        action="store_true",
        default=False,
        help="Salta l'ensemble evaluation"
    )
    parser.add_argument(
        "--no_rgat",
        action="store_true",
        default=False,
        help="Esclude RGAT dalla search"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Lista dei modelli da eseguire (es. --models RGCN GATv2)"
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default=None,
        help="Directory root dove salvare tutti i risultati del training (override di --train_out_root)"
    )

    return parser.parse_args()


# =======================
# Main
# =======================

def main():
    args = parse_args()

    # Percorsi
    data_root = Path(args.data_root)
    graph_out_root = Path(args.graph_out_root)
    train_out_root = Path(args.train_out_root)

    # Se specificato, --results_dir sovrascrive train_out_root per il training
    if args.results_dir is not None:
        train_out_root = Path(args.results_dir)

    # Controlli base
    if not data_root.is_dir():
        raise FileNotFoundError(f"data_root non esiste: {data_root}")

    graph_out_root.mkdir(parents=True, exist_ok=True)
    train_out_root.mkdir(parents=True, exist_ok=True)

    folds_to_run = [args.fold_idx] if args.debug else FOLDS

    # Info ambiente (sicuro anche senza GPU)
    print(f"Working directory: {os.getcwd()}")
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        print(f"CUDA disponibile: {torch.cuda.get_device_name(0)}")
    else:
        print("Nessuna GPU rilevata (CPU mode)")

    t_main = time.time()

    # ── STEP 1: preprocessing spaziale ──────────────────────────────────
    print("\n=== STEP 1: preprocessing spaziale ===")
    for fold in folds_to_run:
        for split in ["train", "test"]:
            adata = load_spatial_fold(
                fold, SPATIAL_TRAIN_FILES, data_root, split=split, kind="filtered"
            )

            # Carica HVG info (solo da train) e filtra i geni del test
            hvg_info = load_hvg_info(fold, SPATIAL_TRAIN_FILES, data_root, split="train")
            if hvg_info is not None:
                hvg_genes = hvg_info["gene_id"].astype(str).tolist()
                adata = adata[:, get_varnames(adata).isin(hvg_genes)].copy()

            # Salva il file allineato dove graph_construction lo aspetta
            out_path = data_root / f"{split}_{fold}_aligned.h5ad"
            adata.write_h5ad(out_path)
            if args.print_timing:
                print(f"[Fold {fold} {split}] spatial saved → {out_path}")

    # ── STEP 2: costruzione grafi ────────────────────────────────────────
    print("\n=== STEP 2: costruzione grafi ===")
    for fold in folds_to_run:
        process_fold(
            fold=fold,
            data_root=data_root,
            out_root=graph_out_root,
            k_spatial=args.k_spatial,
            spatial_metric=args.spatial_metric,
            print_timing=args.print_timing,
        )

    if args.zip:
        zip_output_folder(graph_out_root, graph_out_root / "graph_folds.zip")

    # ── STEP 3: training GNN ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: training GNN")

    # Seed
    global SEED, OUT_ROOT
    SEED = args.seed
    OUT_ROOT = Path(args.out_root) if args.out_root else OUT_ROOT

    seed_everything(SEED)

    print(f"Device: {gtr.DEVICE} | Seed: {args.seed} | Data: {graph_out_root}")
    print(f"Class mapping: {gtr.INV_LABEL_MAP}")

    # Configura percorsi per il training
    OUT_DIR = train_out_root
    MODELS_DIR = train_out_root / "saved_models"
    SEARCH_DIR = train_out_root / "search"
    EVAL_DIR = train_out_root / "eval"
    FINAL_DIR = train_out_root / "final"

    for p in (OUT_DIR, MODELS_DIR, SEARCH_DIR, EVAL_DIR, FINAL_DIR):
        p.mkdir(exist_ok=True, parents=True)

    # Sovrascrivi le variabili globali usate dal modulo di training
    gtr.OUT_DIR = OUT_DIR
    gtr.MODELS_DIR = MODELS_DIR
    gtr.SEARCH_DIR = SEARCH_DIR
    gtr.EVAL_DIR = EVAL_DIR
    gtr.FINAL_DIR = FINAL_DIR

    # Carica dati per il training
    gtr.setup_data(graph_out_root, args.seed)

    # Modelli da eseguire
    run_models = args.models or SEARCH_MODELS
    run_rgat = not args.no_rgat

    # Decisioni su quali step eseguire (logica coerente tra --mode e --no_*)
    do_search = (args.mode in ("all", "search")) and not args.no_search
    do_final = (args.mode in ("all", "final")) and not args.no_final
    do_ensemble = not args.no_ensemble

    if do_search:
        print("\n--- Esecuzione grid search ---")
        gtr.run_search_pipeline(search_models=run_models, run_rgat=run_rgat)

    if do_final:
        print("\n--- Esecuzione final training ---")
        gtr.run_final_pipeline()

    if do_ensemble:
        print("\n--- Esecuzione ensemble evaluation ---")
        gtr.run_ensemble_pipeline()

    print("\nDone.")
    if args.print_timing:
        print(f"Tempo totale main: {time.time() - t_main:.2f}s")


if __name__ == "__main__":
    main()