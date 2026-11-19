from pathlib import Path
import pandas as pd
import scanpy as sc

base_out_dir = Path(r"C:\Users\Tesista\Desktop\spatial-trans\new_data\ST_DATA\lopo_folds")
final_csv_dir = base_out_dir / "processed_data"
final_csv_dir.mkdir(parents=True, exist_ok=True)

# Colonne di metadati da includere (incluse coordinate spaziali X, Y per eventuali modelli spaziali/GNN)
META_COLS = ["patient_id", "slide_id", "xcoord", "ycoord", "X", "Y", "lab", "tumor"]


def export_fold_csvs(adata, split_name, fold_idx, out_dir):
    # 1. File Espressione Genica (HVG log-normalizzati + metadati)
    X_expr = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X
    df_expr = pd.DataFrame(X_expr, index=adata.obs_names, columns=adata.var_names)

    # 2. File Immagini (1536 embeddings UNI2-h + metadati)
    X_uni = adata.obsm["X_uni"]
    uni_cols = [f"UNI_{k}" for k in range(X_uni.shape[1])]
    df_img = pd.DataFrame(X_uni, index=adata.obs_names, columns=uni_cols)

    # Aggiunge le stesse colonne di metadati e target a entrambi
    available_meta = [c for c in META_COLS if c in adata.obs.columns]
    for col in available_meta:
        df_expr[col] = adata.obs[col].values
        df_img[col] = adata.obs[col].values

    # Controllo allineamento indici prima del salvataggio
    assert df_expr.index.equals(df_img.index), f"Disallineamento indici nel fold {fold_idx} ({split_name})!"

    expr_path = out_dir / f"{split_name}_{fold_idx}.csv"
    img_path = out_dir / f"{split_name}_{fold_idx}_img.csv"

    df_expr.to_csv(expr_path)
    df_img.to_csv(img_path)

    return df_expr.shape, df_img.shape


print(f"Esportazione CSV in: {final_csv_dir}\n")

for i in range(5):
    fold_dir = base_out_dir / f"fold_{i}"

    adata_train = sc.read_h5ad(fold_dir / f"adata_train_{i}.h5ad")
    adata_test = sc.read_h5ad(fold_dir / f"adata_test_{i}.h5ad")

    tr_expr_shape, tr_img_shape = export_fold_csvs(adata_train, "train", i, final_csv_dir)
    te_expr_shape, te_img_shape = export_fold_csvs(adata_test, "test", i, final_csv_dir)

    print(f"Fold {i}:")
    print(f"  train_{i}.csv: {tr_expr_shape} | train_{i}_img.csv: {tr_img_shape}")
    print(f"  test_{i}.csv:  {te_expr_shape} | test_{i}_img.csv:  {te_img_shape}")

print("\nEsportazione completata: tutti i file train/test e train_img/test_img sono allineati.")