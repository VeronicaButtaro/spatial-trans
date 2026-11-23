import os
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix


# =========================
# Configurazione Percorsi e Metadati
# =========================
DATA_DIR = r"C:\Users\Tesista\Desktop\spatial-trans\new_data\ST_DATA\lopo_folds\processed_data"

RESULTS_BASE_DIR = "results"
NUM_FOLDS = 5  # Fold da 0 a 4

# Colonne di metadati non-feature presenti nei CSV
META_COLS = [
    "label_custom", "Patient_Id", "patient_id", "slide_id",
    "xcoord", "ycoord", "X", "Y", "lab", "tumor"
]

LABEL_MAP     = {"non": 0, "tumor": 1}
INV_LABEL_MAP = {0: "non", 1: "tumor"}


# =========================
# Funzioni di utilità e metriche
# =========================
def aggregate_per_class_metrics(reports, model_key):
    """
    Calcola le metriche per classe mediate sui fold, ignorando i fold
    in cui una certa classe non compare (support = 0).
    """
    all_classes = set()
    for rep_all in reports:
        rep = rep_all[model_key]
        for label in rep.keys():
            if label not in ["accuracy", "macro avg", "micro avg", "weighted avg"]:
                all_classes.add(label)

    aggregated = {}
    for cls in sorted(all_classes):
        metrics_cls = {"precision": [], "recall": [], "f1-score": []}
        for rep_all in reports:
            rep = rep_all[model_key]
            if cls in rep and rep[cls]["support"] > 0:
                for m in metrics_cls.keys():
                    val = rep[cls].get(m, None)
                    if isinstance(val, (int, float)):
                        metrics_cls[m].append(val)

        aggregated[cls] = {
            m: (float(np.mean(vals)) if len(vals) > 0 else None)
            for m, vals in metrics_cls.items()
        }
    return aggregated


def save_per_class_avg_to_csv(avg_dict, model_name, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame.from_dict(avg_dict, orient="index")
    df.index.name = "class"
    save_path = os.path.join(out_dir, f"{model_name}_per_class_avg_metrics.csv")
    df.to_csv(save_path)
    print(f"[OK] Metriche per classe mediate salvate in: {save_path}")


def save_results(y_true, y_pred, model_name, fold_id, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    target_names = [INV_LABEL_MAP[0], INV_LABEL_MAP[1]]

    # 1) Classification report CSV
    report_dict = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=target_names,
        output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report_dict)
    report_path = os.path.join(out_dir, f"{model_name}_fold_{fold_id}_report.csv")
    report_df.to_csv(report_path)

    # 2) Confusion matrix PNG
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cbar=False,
        xticklabels=target_names, yticklabels=target_names
    )
    plt.title(f"{model_name} – Fold {fold_id} – Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")

    cm_path = os.path.join(out_dir, f"{model_name}_fold_{fold_id}_confusion_matrix.png")
    plt.savefig(cm_path, bbox_inches="tight", dpi=150)
    plt.close()


# =========================
# Modelli
# =========================
def train_eval_logreg(X_train, y_train, X_val, y_val,
                      C=1.0, max_iter=4000,
                      class_weight='balanced', n_jobs=-1,
                      save_path=None):
    pipe = make_pipeline(
        # StandardScaler(),
        LogisticRegression(C=C, max_iter=max_iter, class_weight=class_weight, n_jobs=n_jobs)
    )
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_val)
    print("Logistic Regression report:\n", classification_report(
        y_val, y_pred, labels=[0, 1], target_names=[INV_LABEL_MAP[0], INV_LABEL_MAP[1]],
        digits=4, zero_division=0
    ))
    if save_path:
        joblib.dump(pipe, save_path)
    return pipe, y_pred


def train_eval_knn(X_train, y_train, X_val, y_val,
                   n_neighbors=15,
                   weights='distance',
                   metric='euclidean',
                   save_path=None):
    pipe = make_pipeline(
        KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, metric=metric)
    )
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_val)
    print("k-NN report:\n", classification_report(
        y_val, y_pred, labels=[0, 1], target_names=[INV_LABEL_MAP[0], INV_LABEL_MAP[1]],
        digits=4, zero_division=0
    ))
    if save_path:
        joblib.dump(pipe, save_path)
    return pipe, y_pred


def train_eval_rfc(X_train, y_train, X_val, y_val,
                   n_estimators=200,
                   max_depth=None,
                   random_state=42,
                   save_path=None):
    pipe = make_pipeline(
        RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state, n_jobs=-1)
    )
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_val)
    print("RFC report:\n", classification_report(
        y_val, y_pred, labels=[0, 1], target_names=[INV_LABEL_MAP[0], INV_LABEL_MAP[1]],
        digits=4, zero_division=0
    ))
    if save_path:
        joblib.dump(pipe, save_path)
    return pipe, y_pred


# =========================
# Preparazione dataset per ciascuna modalità
# =========================
def clean_df(df):
    """Rimuove eventuali indici duplicati."""
    return df[~df.index.duplicated(keep="first")]


def extract_labels(img_df):
    """
    Estrae il vettore target binario (0 = 'non', 1 = 'tumor') dalla colonna 'tumor'
    (oppure da un'altra colonna candidata se 'tumor' non è presente).
    """
    if "tumor" in img_df.columns:
        col = img_df["tumor"]
    elif "lab" in img_df.columns:
        col = img_df["lab"]
    elif "label_custom" in img_df.columns:
        col = img_df["label_custom"]
    else:
        raise KeyError(f"Colonna target non trovata. Colonne disponibili: {img_df.columns.tolist()}")

    col = col.dropna()

    # Caso 1: valori già numerici (0 e 1)
    if pd.api.types.is_numeric_dtype(col):
        valid_mask = col.isin([0, 1])
        return col.loc[valid_mask].astype(int)

    # Caso 2: valori testuali ("non" / "tumor")
    col_clean = col.astype(str).str.strip().str.lower()
    valid_mask = col_clean.isin(LABEL_MAP.keys())
    if valid_mask.sum() == 0:
        raise ValueError(f"Valori imprevisti nella colonna '{col.name}': {col_clean.unique()}")

    return col_clean.loc[valid_mask].map(LABEL_MAP).astype(int)


def drop_metadata(df):
    """
    Rimuove tutte le colonne in META_COLS (inclusi eventuali suffissi _x / _y post-merge)
    e mantiene solo feature numeriche.
    """
    cols_to_drop = [
        c for c in df.columns
        if c in META_COLS or any(c == f"{m}_x" or c == f"{m}_y" for m in META_COLS)
    ]
    X = df.drop(columns=cols_to_drop)
    return X.select_dtypes(include=[np.number])


def build_datasets_for_fold(fold_id, data_dir):
    """
    Carica i CSV del fold e restituisce (X_train, y_train, X_test, y_test)
    per le 3 modalità: 'expression', 'image', 'concatenation'.
    """
    expr_tr = clean_df(pd.read_csv(os.path.join(data_dir, f"train_{fold_id}.csv"), index_col=0))
    expr_te = clean_df(pd.read_csv(os.path.join(data_dir, f"test_{fold_id}.csv"), index_col=0))

    img_tr = clean_df(pd.read_csv(os.path.join(data_dir, f"train_{fold_id}_img.csv"), index_col=0))
    img_te = clean_df(pd.read_csv(os.path.join(data_dir, f"test_{fold_id}_img.csv"), index_col=0))

    # 1) Estrae le label valide (0/1) dai file di immagini
    y_tr = extract_labels(img_tr)
    y_te = extract_labels(img_te)

    # 2) Interseca gli indici validi tra label, espressione e immagini
    common_tr_idx = y_tr.index.intersection(expr_tr.index).intersection(img_tr.index)
    common_te_idx = y_te.index.intersection(expr_te.index).intersection(img_te.index)

    y_tr = y_tr.loc[common_tr_idx]
    y_te = y_te.loc[common_te_idx]

    # 3) Rimuove tutti i metadati dalle feature di espressione e immagine
    X_tr_expr = drop_metadata(expr_tr.loc[common_tr_idx])
    X_te_expr = drop_metadata(expr_te.loc[common_te_idx])

    X_tr_img = drop_metadata(img_tr.loc[common_tr_idx])
    X_te_img = drop_metadata(img_te.loc[common_te_idx])

    # 4) Concatenazione delle feature pulite (senza duplicare metadati)
    X_tr_cat = pd.concat([X_tr_expr, X_tr_img], axis=1)
    X_te_cat = pd.concat([X_te_expr, X_te_img], axis=1)

    return {
        "expression": (X_tr_expr, y_tr, X_te_expr, y_te),
        "image": (X_tr_img, y_tr, X_te_img, y_te),
        "concatenation": (X_tr_cat, y_tr, X_te_cat, y_te),
    }


# =========================
# Esecuzione principale
# =========================
if __name__ == "__main__":
    modalities = ["expression", "image", "concatenation"]
    reports_by_modality = {mod: [] for mod in modalities}
    target_names = [INV_LABEL_MAP[0], INV_LABEL_MAP[1]]

    for fold_id in range(NUM_FOLDS):
        print(f"\n==========================================")
        print(f"=== ELABORAZIONE FOLD {fold_id} ===")
        print(f"==========================================")

        datasets = build_datasets_for_fold(fold_id, DATA_DIR)

        for mod in modalities:
            out_dir = os.path.join(RESULTS_BASE_DIR, mod)
            os.makedirs(out_dir, exist_ok=True)

            X_train, y_train, X_test, y_test = datasets[mod]
            print(f"\n--- Modalità: {mod.upper()} | X_train: {X_train.shape}, X_test: {X_test.shape} ---")

            # Logistic Regression
            _, pred_logreg = train_eval_logreg(
                X_train, y_train, X_test, y_test,
                save_path=os.path.join(out_dir, f"logreg_model_fold_{fold_id}.joblib")
            )
            save_results(y_test, pred_logreg, "logreg", fold_id, out_dir=out_dir)

            # KNN
            _, pred_knn = train_eval_knn(
                X_train, y_train, X_test, y_test,
                save_path=os.path.join(out_dir, f"knn_model_fold_{fold_id}.joblib")
            )
            save_results(y_test, pred_knn, "knn", fold_id, out_dir=out_dir)

            # Random Forest
            _, pred_rfc = train_eval_rfc(
                X_train, y_train, X_test, y_test,
                save_path=os.path.join(out_dir, f"rfc_model_fold_{fold_id}.joblib")
            )
            save_results(y_test, pred_rfc, "rfc", fold_id, out_dir=out_dir)

            # Salva i report del fold per il calcolo finale delle medie
            reports_by_modality[mod].append({
                "logreg": classification_report(y_test, pred_logreg, labels=[0, 1], target_names=target_names, output_dict=True, zero_division=0),
                "knn": classification_report(y_test, pred_knn, labels=[0, 1], target_names=target_names, output_dict=True, zero_division=0),
                "rfc": classification_report(y_test, pred_rfc, labels=[0, 1], target_names=target_names, output_dict=True, zero_division=0),
            })

    # Calcolo e salvataggio finale delle metriche mediate su tutti i fold
    print("\n==========================================")
    print("=== SALVATAGGIO METRICHE MEDIE FINALI ===")
    print("==========================================")
    for mod in modalities:
        out_dir = os.path.join(RESULTS_BASE_DIR, mod)
        for model_name in ["logreg", "knn", "rfc"]:
            avg_metrics = aggregate_per_class_metrics(reports_by_modality[mod], model_name)
            save_per_class_avg_to_csv(avg_metrics, model_name, out_dir=out_dir)