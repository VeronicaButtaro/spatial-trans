#!/usr/bin/env python3
# =============================================================================
# main.py
# Pipeline completa per i tuoi dati LOPO (5 pazienti):
#   STEP 1 (opzionale, disattivato di default): i file train_fold{k}.h5ad e
#          test_fold{k}.h5ad sono già pronti e allineati sulle 3.000 HVG.
#   STEP 2: costruzione grafi multimodali (.npz) tramite Graph_construction_nd.py
#   STEP 3: grid search, final training ed ensemble tramite graph_training_grid_search.py
# =============================================================================

import argparse
import os
import time
from pathlib import Path

import torch
import Graph_construction_nd as gc_mod
import Graph_training_grid_search_nd as gtr

# =============================================================================
# CONFIGURAZIONE PER I TUOI DATI
# =============================================================================

DATA_ROOT = Path(r"/new_data/ST_DATA/lopo_folds")
OUT_ROOT  = DATA_ROOT / "graph_folds"
RESULTS_ROOT = Path(r"/new_data/ST_DATA/output/graph_results")

FOLDS = list(range(5))  # 5 pazienti: fold 0..4
LABEL_COL = "label_custom"
DEFAULT_TARGET_CLASSES = ["tumor", "non"]

# Opzioni debug & timing
DEBUG = False
FOLD_IDX = 0
PRINT_TIMING = True

# Parametri grafo
K_SPATIAL = 10                  # spatial KNN dentro ogni immagine
K_GENE = 10                     # gene-expression KNN
SPATIAL_METRIC = "euclidean"    # "euclidean" o "cosine"
GENE_INTRA_IMG = True           # True = include anche vicini genici nella stessa slide

# Opzioni training
SEED = 42
SEARCH_MODELS = ["RGCN", "GATv2", "GATv2Het"]


def parse_args():
    parser = argparse.ArgumentParser(description="Multimodal graph pipeline per spatial transcriptomics")
    parser.add_argument("--data_root",      type=str, default=str(DATA_ROOT))
    parser.add_argument("--out_root",       type=str, default=str(OUT_ROOT))
    parser.add_argument("--k_spatial",      type=int, default=K_SPATIAL)
    parser.add_argument("--k_gene",         type=int, default=K_GENE)
    parser.add_argument("--spatial_metric", type=str, default=SPATIAL_METRIC, choices=["euclidean", "cosine"])
    parser.add_argument("--gene_intra_img", action="store_true", default=GENE_INTRA_IMG)
    parser.add_argument("--debug",          action="store_true", default=DEBUG)
    parser.add_argument("--fold_idx",       type=int, default=FOLD_IDX)
    parser.add_argument("--print_timing",   action="store_true", default=PRINT_TIMING)
    parser.add_argument("--zip",            action="store_true", default=False,
                        help="Crea un archivio zip con i file generati")

    # Controllo step
    parser.add_argument("--skip_graph", action="store_true", default=False,
                        help="Salta la costruzione dei grafi se i .npz esistono già")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "search", "final", "ensemble"],
        help="Quale parte del training eseguire",
    )
    parser.add_argument("--no_search",   action="store_true", default=False,
                        help="Salta la search, usa best cfg già salvate su disco")
    parser.add_argument("--no_final",    action="store_true", default=False,
                        help="Salta il final training")
    parser.add_argument("--no_ensemble", action="store_true", default=False,
                        help="Salta l'ensemble evaluation")
    parser.add_argument("--no_rgat",     action="store_true", default=False,
                        help="Esclude RGAT dalla search")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Lista dei modelli da eseguire (es. --models RGCN GATv2Het)",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default=str(RESULTS_ROOT),
        help="Directory root dove salvare tutti i risultati del training",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print(args)

    data_root = Path(args.data_root)
    out_root  = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    folds_to_run = [args.fold_idx] if args.debug else FOLDS
    t_main = time.time()

    print(f"Working dir: {os.getcwd()}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU count: {torch.cuda.device_count()} | Device 0: {torch.cuda.get_device_name(0)}")

    # ── STEP 1 & 2: costruzione grafi direttamente dai tuoi train_fold{k}.h5ad / test_fold{k}.h5ad ──
    if not args.skip_graph:
        print("\n" + "=" * 60)
        print("STEP 2: costruzione grafi multimodali (.npz)")
        print("=" * 60)
        for fold in folds_to_run:
            gc_mod.process_fold(
                fold=fold,
                data_root=data_root,
                out_root=out_root,
                k_spatial=args.k_spatial,
                k_gene=args.k_gene,
                spatial_metric=args.spatial_metric,
                gene_intra_img=args.gene_intra_img,
                print_timing=args.print_timing,
            )

        if args.zip:
            gc_mod.zip_output_folder(out_root, out_root / "graph_folds.zip")

    # ── STEP 3: training GNN ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: training GNN")
    print("=" * 60)

    gtr.SEED = args.seed
    gtr.seed_everything(args.seed)

    results_root   = Path(args.results_dir)
    gtr.DATA_ROOT  = out_root
    gtr.OUT_DIR    = results_root
    gtr.MODELS_DIR = results_root / "saved_models"
    gtr.SEARCH_DIR = results_root / "search"
    gtr.EVAL_DIR   = results_root / "eval"
    gtr.FINAL_DIR  = results_root / "final"

    for p in (gtr.OUT_DIR, gtr.MODELS_DIR, gtr.SEARCH_DIR, gtr.EVAL_DIR, gtr.FINAL_DIR):
        p.mkdir(exist_ok=True, parents=True)

    print(f"Device: {gtr.DEVICE} | Seed: {gtr.SEED} | Data: {out_root}")
    print(f"Class mapping: {gtr.INV_LABEL_MAP}")

    # Carica i grafi .npz e genera le maschere stratificate train/val
    gtr.setup_data(out_root, args.seed)

    run_models = args.models or SEARCH_MODELS
    run_rgat = not args.no_rgat

    if args.mode in ("all", "search") and not args.no_search:
        gtr.run_search_pipeline(
            search_models=run_models,
            run_rgat=run_rgat,
            folds=folds_to_run,
        )

    if args.mode in ("all", "final") and not args.no_final:
        gtr.run_final_pipeline(folds=folds_to_run)

    if args.mode in ("all", "ensemble") and not args.no_ensemble:
        gtr.run_ensemble_pipeline()

    if args.print_timing:
        print(f"\n⏱️ Tempo totale esecuzione: {time.time() - t_main:.2f}s")
    print("\nDone.")


if __name__ == "__main__":
    main()