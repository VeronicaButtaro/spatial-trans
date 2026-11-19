import os
import argparse
import torch
from process_data import *
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('--no_cuda', action='store_true', default=False)
parser.add_argument('--sp_dir', type=str, default='ST_DATA')
parser.add_argument('--patch_dir', type=Path, default='ST_DATA/patches')
args = parser.parse_args()
cuda = not args.no_cuda and torch.cuda.is_available()

if cuda: gpu='cuda'
else: gpu='cpu'
## Generating the spots
## Assumes that spatial WSIs are in jpeg/jpg/tiff//png format and TCGA data in SVS format
## Assumess that the ST count matrix is in n_samplesxn_genes shape

print("----------Processing for ST data------------")
#split_spatial(args.sp_dir)
print("--------Splitting done for ST data---------\n\n--------Training SEG-------\n\n")
load_jpeg_patch_paths(args.patch_dir)
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = create_uni2h_model(device)
preprocess = build_preprocess(model)

patches_df = load_jpeg_patch_paths(
    Path(args.patch_dir)
)

embeddings = extract_patch_embeddings(
    patches_df,
    model,
    preprocess,
    device,
    batch_size=32
)

print("Embeddings shape:", embeddings.shape)

# =====================================================
# 5. SALVATAGGIO CSV PER OGNI SLIDE
# =====================================================

output_dir = Path(args.patch_dir).parent / "emb_uni"
output_dir.mkdir(parents=True, exist_ok=True)

feature_columns = [
    f"UNI_{i}" for i in range(1536)
]

embeddings_df = pd.DataFrame(
    embeddings,
    columns=feature_columns
)

embeddings_df["folder_name"] = patches_df["folder_name"].values
embeddings_df["patch_name"] = patches_df["patch_name"].values

for slide_name, group in embeddings_df.groupby("folder_name"):

    slide_df = group.drop(
        columns=["folder_name"]
    ).set_index("patch_name")

    slide_df.to_csv(
        output_dir / f"{slide_name}_UNI.csv"
    )

    print(f"Saved: {slide_name}_UNI.csv")

print(f"\nAll embeddings saved in: {output_dir}")