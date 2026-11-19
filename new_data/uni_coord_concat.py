import pandas as pd
from pathlib import Path

# 1. Percorsi delle cartelle sorgente e destinazione
emb_dir = Path(r"C:\Users\Tesista\Desktop\spatial-trans\new_data\ST_DATA\emb_uni")
coords_dir = Path(r"C:\Users\Tesista\Desktop\spatial-trans\new_data\ST_DATA\coords")
clin_dir = Path(r"C:\Users\Tesista\Desktop\spatial-trans\new_data\ST_DATA\clinical_cleaned")

out_dir = Path(r"C:\Users\Tesista\Desktop\spatial-trans\new_data\ST_DATA\coords_emb_uni\3_final_dataset_by_patient")
out_dir.mkdir(parents=True, exist_ok=True)

# 2. Trova tutti i file di embeddings e li raggruppa per paziente
emb_files = sorted([f for f in emb_dir.rglob("*") if f.is_file() and (".csv" in f.name or ".tsv" in f.name or ".parquet" in f.name)])

if not emb_files:
    raise FileNotFoundError(f"Nessun file trovato in {emb_dir}")

patient_slides = {}
for f in emb_files:
    parts = f.name.split(".")[0].split("_")
    # Ricostruisce esattamente 'HE_BC23209_C1' ignorando '_UNI' o altri suffissi
    slide_id = "_".join(parts[:3])
    patient_id = parts[1]
    patient_slides.setdefault(patient_id, []).append((slide_id, f))

print(f"Trovati {len(emb_files)} file di embedding suddivisi in {len(patient_slides)} pazienti.\n")

# 3. Elaborazione paziente per paziente
for patient_id, slides in sorted(patient_slides.items()):
    print(f"=== Elaborazione Paziente: {patient_id} ({len(slides)} slide) ===")
    patient_dfs = []

    for slide_id, emb_path in slides:
        # A. Carica embeddings UNI
        if emb_path.name.endswith(".parquet"):
            df_emb = pd.read_parquet(emb_path)
        else:
            sep = "\t" if ".tsv" in emb_path.name else ","
            df_emb = pd.read_csv(emb_path, sep=sep, index_col=0)
        df_emb.index = df_emb.index.astype(str).str.strip()

        # B. Carica coordinate pixel corrispondenti (es. HE_BC23209_C1.csv.gz)
        coord_candidates = list(coords_dir.glob(f"{slide_id}*.csv*"))
        if not coord_candidates:
            print(f"  [SKIP] File coords mancante per {slide_id}")
            continue
        df_coords = pd.read_csv(coord_candidates[0], sep=",", index_col=0)
        df_coords.index = df_coords.index.astype(str).str.strip()

        # C. Carica dati clinici puliti (es. HE_BC23209_C1_Coords.tsv.gz)
        clin_candidates = list(clin_dir.glob(f"{slide_id}*_Coords.tsv*"))
        if not clin_candidates:
            print(f"  [SKIP] File clinical_cleaned mancante per {slide_id}")
            continue
        df_clin = pd.read_csv(clin_candidates[0], sep="\t", index_col=0)
        df_clin.index = df_clin.index.astype(str).str.strip()

        # D. Unione (Inner Join) sull'indice comune 'XxY' (es. '19x5')
        df_emb = df_emb[~df_emb.index.duplicated(keep="first")]
        df_coords = df_coords[~df_coords.index.duplicated(keep="first")]
        df_clin = df_clin[~df_clin.index.duplicated(keep="first")]

        df_slide = (
            df_clin
            .join(df_coords, how="inner", rsuffix="_coord")
            .join(df_emb, how="inner", rsuffix="_emb")
        )

        # Aggiunge colonne identificative
        df_slide.insert(0, "patient_id", patient_id)
        df_slide.insert(1, "slide_id", slide_id)
        df_slide.index.name = "barcode"

        patient_dfs.append(df_slide)
        print(f"  Slide {slide_id}: {len(df_slide)} spot uniti (Clin: {len(df_clin)}, Coords: {len(df_coords)}, Emb: {len(df_emb)})")

    # 4. Concatena tutte le slide del paziente e salva il file finale
    if patient_dfs:
        df_patient_final = pd.concat(patient_dfs, axis=0)
        out_path = out_dir / f"HE_{patient_id}_complete.csv.gz"
        df_patient_final.to_csv(out_path, index=True, compression="gzip")
        print(f"-> Salvato {out_path.name}: {df_patient_final.shape[0]} righe x {df_patient_final.shape[1]} colonne\n")
    else:
        print(f"-> [ATTENZIONE] Nessuno spot valido assemblato per {patient_id}\n")