from Processing_data import *
from Graph_construction import *
from graph_training_grid_search import *
import sys
import torch
import pandas as pd
import numpy as np
import time

DATA_DIR = Path(r'../data/processed')
OUT_DIR = Path(r'../data/processed/k_5')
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


DATA_ROOT = Path(r"../data/processed/k_5")

# DEBUG option: if True, executes only on a single fold (FOLD_IDX) and prints additional info
# if printing timing, the code will print the time taken for each fold and the total time at the end
DEBUG = False
FOLD_IDX = 0
PRINT_TIMING = True

# Graph parameters
K_SPATIAL = 5                  # spatial KNN within each image
K_GENE = 5                     # gene-expression KNN across images
SPATIAL_METRIC = "euclidean"    # "euclidean" or "cosine"
GENE_INTRA_IMG = True           # if True, compute gene KNN within the same image as well

OUT_ROOT = Path(r"../data/processed/k_5/graph_folds")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
folds_to_run = [FOLD_IDX] if DEBUG else list(range(6))  # 6 folds: 0..5

all_results = {}  # store intermediate results if needed
# Training options
TRAINING_OUT = Path(r"output/k_5/graph_results")
SEED         = 42
RUN_SEARCH   = True    # False → salta la search e usa best cfg già salvate
RUN_FINAL    = True    # False → salta il final training
RUN_ENSEMBLE = False    # False → salta l'ensemble evaluation
SEARCH_MODELS = ["RGCN","GATv2","GATv2Het"]
USE_RGAT     = False    # aggiunge RGAT (più lento)

# =======================

def parse_args():
    parser = argparse.ArgumentParser(description="Multimodal graph construction per spatial transcriptomics")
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
                        help="Crea un archivio zip con tutti i file .pt generati")
    # Training
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "search", "final"],
        help="Quale parte del training eseguire"
    )
    parser.add_argument("--no_search", action="store_true", default=False,
                        help="Salta la search, usa best cfg già salvate su disco")
    parser.add_argument(
        "--models",
        nargs="+",  # accetta uno o più valori
        default=None,  # se non specificato, usa SEARCH_MODELS come fallback
        help="Lista dei modelli da eseguire (es. --models GCN GAT)"
    )
    parser.add_argument("--no_final", action="store_true", default=False,
                        help="Salta il final training")
    parser.add_argument("--no_ensemble", action="store_true", default=False,
                        help="Salta l'ensemble evaluation")
    parser.add_argument("--no_rgat", action="store_true", default=False,
                        help="Esclude RGAT dalla search")
    parser.add_argument(
        "--results_dir",
        type=str,
        default="output/k_5/graph_results",
        help="Directory root dove salvare tutti i risultati del training"
    )
    return parser.parse_args()


def setup_gpu(require_gpu: bool = True, gpu_index: int = 0) -> torch.device:
    """
    Verifica la disponibilità della GPU, stampa le informazioni diagnostiche
    e restituisce il torch.device pronto per l'uso.
    """
    if not torch.cuda.is_available():
        print("CUDA non disponibile su questo nodo.")
        print(f"PyTorch {torch.__version__}, compilato per CUDA {torch.version.cuda}")
        if require_gpu:
            sys.exit(1)
        return torch.device("cpu")

    num_gpus = torch.cuda.device_count()
    if gpu_index >= num_gpus:
        print(f"Errore: richiesta GPU {gpu_index}, ma solo {num_gpus} visibili.")
        sys.exit(1)

    device = torch.device(f"cuda:{gpu_index}")
    print(f"CUDA disponibile: versione {torch.version.cuda}")
    print(f"PyTorch {torch.__version__}")
    print(f"GPU in uso: {torch.cuda.get_device_name(gpu_index)} ({num_gpus} visibili)")

    return device


def main():
    device = setup_gpu(require_gpu=True)
    print(f"Avvio esperimento su: {device}")


    args = parse_args()
    print(args)

    data_root = Path(args.data_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    folds_to_run = [args.fold_idx] if args.debug else FOLDS
    t_main = time.time()

    ##### togli da qui
    import os
    import torch
    print(f"il path è {os.getcwd()}")
    # Verifica se CUDA è disponibile
    print(torch.cuda.is_available())  # True se la GPU è rilevata
    # Quante GPU sono disponibili
    print(torch.cuda.device_count())
    # Nome della GPU
    print(torch.cuda.get_device_name(0))
    ##### fino qui

    # ── STEP 1: preprocessing spaziale ──────────────────────────────────
    for fold in folds_to_run:
        for split in ["train", "test"]:
            adata = load_spatial_fold(fold,SPATIAL_TRAIN_FILES,DATA_DIR, split=split, kind="filtered")

            # Carica HVG info (solo da train) e filtra i geni del test
            hvg_info = load_hvg_info(fold, SPATIAL_TRAIN_FILES,DATA_DIR, split="train")
            if hvg_info is not None:
                hvg_genes = hvg_info["gene_id"].astype(str).tolist()  # adatta al tuo schema
                adata = adata[:, get_varnames(adata).isin(hvg_genes)].copy()

            # Salva il file allineato dove graph_construction lo aspetta
            out_path = data_root / f"{split}_{fold}_aligned.h5ad"
            adata.write_h5ad(out_path)
            if args.print_timing:
                print(f"[Fold {fold} {split}] spatial saved → {out_path}")

    # ── STEP 2: costruzione grafi ────────────────────────────────────────
    for fold in folds_to_run:
        process_fold(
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
        zip_output_folder(out_root, out_root / "graph_folds.zip")
    # ── STEP 3: training GNN ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: training GNN")

    global SEED, OUT_ROOT

    SEED = args.seed
    OUT_ROOT = Path(args.out_root) if args.out_root else OUT_ROOT

    seed_everything(SEED)


    print(f"Device: {DEVICE} | Seed: {SEED} | Data: {OUT_ROOT}")
    print(f"Class mapping: {INV_LABEL_MAP}")
    import graph_training_grid_search as gtr
    results_root = Path(args.results_dir)
    gtr.OUT_DIR = results_root
    gtr.MODELS_DIR = results_root / "saved_models"
    gtr.SEARCH_DIR = results_root / "search"
    gtr.EVAL_DIR = results_root / "eval"
    gtr.FINAL_DIR = results_root / "final"

    OUT_DIR = gtr.OUT_DIR
    MODELS_DIR = gtr.MODELS_DIR
    SEARCH_DIR = gtr.SEARCH_DIR
    EVAL_DIR = gtr.EVAL_DIR
    FINAL_DIR = gtr.FINAL_DIR

    # Crea directory output
    for p in (OUT_DIR, MODELS_DIR, SEARCH_DIR, EVAL_DIR, FINAL_DIR):
        p.mkdir(exist_ok=True, parents=True)

    # Carica dati
    setup_data(OUT_ROOT, SEED)

    run_models = args.models or SEARCH_MODELS
    run_rgat = not args.no_rgat

    if args.mode in ("all", "search"):
        run_search_pipeline(search_models=run_models, run_rgat=run_rgat)

    if args.mode in ("all", "final"):
        run_final_pipeline()

    if not args.no_ensemble:
        run_ensemble_pipeline()

    print("\nDone.")



if __name__ == "__main__":
    main()
