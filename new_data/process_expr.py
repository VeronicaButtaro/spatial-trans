from pathlib import Path
import pandas as pd
import anndata as ad
import numpy as np

# 1. Percorsi delle cartelle
gen_dir = Path(r"C:\Users\Tesista\Desktop\spatial-trans\new_data\ST_DATA\gene_exp")
final_uni_dir = Path(
    r"C:\Users\Tesista\Desktop\spatial-trans\new_data\ST_DATA\coords_emb_uni\3_final_dataset_by_patient")
out_dir = Path(r"C:\Users\Tesista\Desktop\spatial-trans\new_data\ST_DATA\processed_aligned")
out_dir.mkdir(parents=True, exist_ok=True)

# 2. Trova i 5 file completi (clinica + coords + UNI)
uni_files = sorted(final_uni_dir.glob("HE_*_complete.csv.gz"))
if not uni_files:
    raise FileNotFoundError(f"Nessun file completo trovato in {final_uni_dir}")

adata_patients = {}

for uni_path in uni_files:
    patient_id = uni_path.name.replace("HE_", "").replace("_complete.csv.gz", "")
    print(f"\n========== PAZIENTE {patient_id} ==========")

    # Carica il dataset completo del paziente (indice = 'barcode' es. '19x5')
    df_meta_uni = pd.read_csv(uni_path, index_col=0)

    # Crea la chiave univoca '19x5_HE_BC23209_C1' per allineare perfettamente le slide
    df_meta_uni["unique_spot_id"] = df_meta_uni.index.astype(str) + "_" + df_meta_uni["slide_id"].astype(str)
    df_meta_uni = df_meta_uni.set_index("unique_spot_id")

    # Separa metadati ed embeddings UNI (1536 colonne)
    uni_cols = [c for c in df_meta_uni.columns if c.startswith("UNI_")]
    meta_cols = [c for c in df_meta_uni.columns if c not in uni_cols]

    slides_in_patient = sorted(df_meta_uni["slide_id"].unique())
    adatas = []

    for slide_id in slides_in_patient:
        gene_file = gen_dir / f"{slide_id}_stdata.tsv.gz"
        if not gene_file.exists():
            raise FileNotFoundError(f"File espressione genica mancante: {gene_file}")

        # Legge matrice espressione genica (spot x geni)
        df_gene = pd.read_csv(gene_file, sep="\t", index_col=0)
        df_gene.index = df_gene.index.astype(str).str.strip() + "_" + slide_id

        # Sottoinsieme degli spot validi (con etichetta + UNI) per questa slide
        df_slide_ref = df_meta_uni[df_meta_uni["slide_id"] == slide_id]

        # Intersezione esatta preservando l'ordine del dataset clinico/UNI
        common_spots = df_slide_ref.index.intersection(df_gene.index)
        if len(common_spots) != len(df_slide_ref):
            print(
                f"  [ATTENZIONE] {slide_id}: {len(df_slide_ref)} spot UNI/Clinici vs {len(common_spots)} trovati in gene_exp")

        df_gene_filtered = df_gene.loc[common_spots]
        df_ref_filtered = df_slide_ref.loc[common_spots]

        # Costruisce AnnData con X = conteggi genici
        adata = ad.AnnData(X=df_gene_filtered.values.astype(np.float32))
        adata.obs_names = common_spots
        adata.var_names = df_gene_filtered.columns.astype(str)

        # Salva conteggi grezzi nel layer dedicato
        adata.layers["counts"] = adata.X.copy()

        # Inserisce tutti i metadati clinici (incluse 'patient_id' e 'slide_id') in adata.obs
        adata.obs = df_ref_filtered[meta_cols].copy()

        # Inserisce gli embeddings UNI2-h (1536 dim) in adata.obsm["X_uni"]
        adata.obsm["X_uni"] = df_ref_filtered[uni_cols].values.astype(np.float32)

        adatas.append(adata)
        print(f"  Slide {slide_id}: {adata.n_obs} spot allineati | {adata.n_vars} geni")

    # Concatena le 3 slide del paziente mantenendo i geni in comune (join="inner")
    adata_patient = ad.concat(adatas, join="inner", merge="same")
    adata_patients[patient_id] = adata_patient

    # Salva su disco
    patient_dir = out_dir / patient_id
    patient_dir.mkdir(parents=True, exist_ok=True)
    output_file = patient_dir / f"{patient_id}.h5ad"
    adata_patient.write_h5ad(output_file)

    print(f"-> Salvato {output_file.name}: {adata_patient.n_obs} spot x {adata_patient.n_vars} geni")

# Riepilogo finale
print("\n" + "=" * 65)
print("=== RIEPILOGO DATI ALLINEATI (GENE EXP + CLINICA + UNI2-h) ===")
print("=" * 65)
for pid, ad_p in adata_patients.items():
    tumor_counts = ad_p.obs["tumor"].value_counts().to_dict()
    print(
        f"{pid}: {ad_p.n_obs} spot | {ad_p.n_vars} geni | {ad_p.obs['slide_id'].nunique()} slide | Target: {tumor_counts}")



    print(f"  [OK] Salvati train_{i}.csv, test_{i}.csv, train_{i}_img.csv, test_{i}_img.csv")