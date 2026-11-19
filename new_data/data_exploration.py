import csv
import gzip
import anndata as ad
import pandas as pd


file_path = r"C:\Users\Tesista\Desktop\spatial-trans\new_data\ST_DATA\processed\BC23209\BC23209.h5ad"
adata = ad.read_h5ad(file_path)

# 2. Panoramica generale (numero di spot x numero di geni, e quali attributi contiene)
print("=== PANORAMICA GENERALE ===")
print(adata)

# 3. Metadati degli SPOT (le righe -> coordinate x, y, slide, patient, ecc.)
print("\n=== METADATI SPOT (adata.obs) ===")
print("Colonne disponibili:", adata.obs.columns.tolist())
print(adata.obs.head())

# 4. Metadati dei GENI / FEATURE (le colonne)
print("\n=== METADATI GENI (adata.var) ===")
print("Nomi dei primi 10 geni:", adata.var_names[:10].tolist())
print(adata.var.head())

# 5. Matrice di espressione vera e propria (adata.X)
print("\n=== MATRICE DI ESPRESSIONE (adata.X) ===")
print("Tipo di dato:", type(adata.X))
print("Dimensioni (spot, geni):", adata.X.shape)
# Stampa le prime 5 righe e prime 5 colonne come DataFrame per leggerle meglio
print(adata.to_df().iloc[:5, :5])

import os
import pandas as pd

file_path = r"C:\Users\Tesista\Desktop\spatial-trans\new_data\ST_DATA\coords_emb_uni\3_final_dataset_by_patient\HE_BC23209_complete.csv.gz"
df = pd.read_csv(file_path, index_col=0)

# Imposta la visualizzazione per non andare a capo
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 1000)

print("--- PRIME 5 RIGHE (Metadati + prime 3 feature UNI) ---")
print(df.iloc[:5, :12])

print("\n--- ULTIME 3 COLONNE ---")
print(df.iloc[:5, -3:])

print("\n--- LISTA NOMI PRIME 15 COLONNE ---")
print(df.columns[:15].tolist())