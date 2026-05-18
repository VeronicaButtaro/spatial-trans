import warnings
import pandas as pd
import numpy as np

import scanpy as sc
warnings.filterwarnings('ignore')



def get_spatial_dir(fold,DATA_DIR, split="train"):
    if split == "train":
        return DATA_DIR / f"fold_{fold}_spatial"
    elif split == "test":
        return DATA_DIR / f"test_{fold}_spatial"
    else:
        raise ValueError("split must be 'train' or 'test'")

def get_spatial_h5ad_path(fold,SPATIAL_TRAIN_FILES, DATA_DIR,split="train", kind="filtered"):
    sdir = get_spatial_dir(fold,DATA_DIR, split)

    if split == "train":
        if kind not in ("filtered", "log1p"):
            raise ValueError("For train, kind must be 'filtered' or 'log1p'")
        return sdir / SPATIAL_TRAIN_FILES[kind]

    if split == "test":
        return sdir / f"adata_test_{fold}.h5ad"
def existing_files_for_fold(fold,DATA_DIR):
    files = {}
    for split in ['train', 'test']:
        for suffix in ['', '_img']:
            path = DATA_DIR / f'{split}_{fold}{suffix}.csv'
            files[path.name] = path.exists()
    return files


def detect_patient_col(df):
    candidates = [c for c in df.columns if 'patient' in c.lower() or 'sample' in c.lower() or 'slide' in c.lower()]
    return candidates[0] if candidates else None


def get_gene_cols(df, label_col):
    cols = []
    for c in df.columns:
        if c == label_col:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def get_uni_cols(df, label_col, patient_col=None):
    exclude = {label_col, 'fold', 'split', 'index', 'level_0', 'Unnamed: 0'}
    if patient_col is not None:
        exclude.add(patient_col)
    cols = []
    for c in df.columns:
        if c in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def maybe_filter(df, label_col, target_classes=None):
    if target_classes is None:
        return df.reset_index(drop=True)
    return df[df[label_col].isin(target_classes)].reset_index(drop=True)


def load_fold(fold,DATA_DIR, split='train', target_classes=None):
    gene_path = DATA_DIR / f'{split}_{fold}.csv'
    img_path  = DATA_DIR / f'{split}_{fold}_img.csv'
    gene = pd.read_csv(gene_path)
    img  = pd.read_csv(img_path)

    patient_col = detect_patient_col(img)
    #gene_cols = get_gene_cols(gene,LABEL_COL)
    #uni_cols = get_uni_cols(img, LABEL_COL, patient_col=patient_col)

    #gene_f = maybe_filter(gene,LABEL_COL, target_classes=target_classes)
    #img_f  = maybe_filter(img,LABEL_COL, target_classes=target_classes)

    out = {
        'fold': fold,
        'split': split,
        'patient_col': patient_col,
        'gene_cols': gene_cols,
        'uni_cols': uni_cols,
        'gene': gene,
        'img': img,
        'gene_f': gene_f,
        'img_f': img_f,
    }

    if len(gene_f) > 0:
        out['X'] = gene_f[gene_cols].values.astype(np.float32)
        out['y'] = gene_f[LABEL_COL].values
    else:
        out['X'] = None
        out['y'] = None

    if len(img_f) > 0:
        out['E'] = img_f[uni_cols].values.astype(np.float32)
    else:
        out['E'] = None

    return out

def load_spatial_fold(fold,SPATIAL_TRAIN_FILES,DATA_DIR, split="train", kind="filtered"):
    path = get_spatial_h5ad_path(fold,SPATIAL_TRAIN_FILES,DATA_DIR, split=split, kind=kind)
    return sc.read_h5ad(path)

def load_hvg_info(fold, SPATIAL_TRAIN_FILES,DATA_DIR, split="train"):
    if split != "train":
        return None
    path = get_spatial_dir(fold, DATA_DIR,) / SPATIAL_TRAIN_FILES["hvg_info"]
    return pd.read_csv(path)

def get_varnames(adata):
    return pd.Index(adata.var_names.astype(str))

def get_obsnames(adata):
    return pd.Index(adata.obs_names.astype(str))