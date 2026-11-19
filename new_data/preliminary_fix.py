import pandas as pd
from pathlib import Path

clin_dir = Path(r"C:\Users\Tesista\Desktop\spatial-trans\new_data\ST_DATA\clinical")
clin_out_dir = Path(r"C:\Users\Tesista\Desktop\spatial-trans\new_data\ST_DATA\clinical_cleaned")

def load_clinical_with_grid_index(file_path: Path) -> pd.DataFrame:
    # 1. Legge il TSV ignorando l'indice automatico e prendendo le prime 5 colonne reali
    df = pd.read_csv(file_path, sep="\t", header=0, index_col=False).iloc[:, :5]

    # 2. Assegna i nomi corretti alle 5 colonne
    df.columns = ["orig_spot_id", "xcoord", "ycoord", "lab", "tumor"]

    # 3. Pulisce eventuali NaN, arrotonda xcoord e ycoord all'intero e crea l'indice 'XxY'
    df["xcoord"] = pd.to_numeric(df["xcoord"], errors="coerce")
    df["ycoord"] = pd.to_numeric(df["ycoord"], errors="coerce")
    df = df.dropna(subset=["xcoord", "ycoord"]).copy()

    x_int = df["xcoord"].round().astype(int).astype(str)
    y_int = df["ycoord"].round().astype(int).astype(str)

    df.index = x_int + "x" + y_int
    df.index.name = "barcode"

    return df

def clean_and_save_clinical_files(input_dir: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(input_dir.glob("*.tsv*"))

    if not files:
        print(f"Nessun file trovato in {input_dir}")
        return

    print(f"Elaborazione e salvataggio di {len(files)} file in corso...\n")

    for file_path in files:
        df_clean = load_clinical_with_grid_index(file_path)

        # Mantiene lo stesso nome del file originale (es. HE_BC23209_C1_Coords.tsv.gz)
        out_path = output_dir / file_path.name
        compression = "gzip" if file_path.name.endswith(".gz") else None

        # Salva mantenendo l'indice 'barcode' (index=True) e senza colonne sporche
        df_clean.to_csv(out_path, sep="\t", index=True, compression=compression)

    print(f"Completato! Tutti i {len(files)} file puliti sono stati salvati in:\n{output_dir}")

# Esecuzione
clean_and_save_clinical_files(clin_dir, clin_out_dir)