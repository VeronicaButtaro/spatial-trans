import cv2
import os
import pandas as pd
from pathlib import Path
root_dir = r"C:\Users\Tesista\Desktop\spatial-trans\new_data\ST_DATA\coords"
label_dir= Path(r"C:\Users\Tesista\Desktop\spatial-trans\new_data\ST_DATA\clinical")
from pathlib import Path
from PIL import Image
import anndata as ad

from pathlib import Path
import pandas as pd

import numpy as np
import torch
import timm
import tqdm

# 1. Cartella che contiene i file .tsv.gz
gen = Path(r"C:\Users\Tesista\Desktop\spatial-trans\new_data\ST_DATA\gene_exp")
import gzip
import csv

file_path = sorted(gen.glob("*.tsv.gz"))[0]

df = pd.read_csv(
    file_path,
    sep="\t",
    index_col=0
)

print("Dimensioni:", df.shape)
print("Prime righe:")
print(df.iloc[:5, :5])

# Conversione in AnnData
adata = ad.AnnData(df)

print(adata)
print("Barcode:", adata.obs_names[:5].tolist())
print("Geni:", adata.var_names[:5].tolist())


def generate_patch(patch_dir, image, image_name, x_coord, y_coord,
                   names, spot_size=224):
    half_size = spot_size // 2
    height, width = image.shape[:2]

    patch_img_dir = os.path.join(patch_dir, image_name)
    os.makedirs(patch_img_dir, exist_ok=True)

    saved = 0
    skipped = 0

    for i in range(len(x_coord)):
        x = int(x_coord[i])
        y = int(y_coord[i])

        # OpenCV usa image[y, x]: prima righe, poi colonne
        x1, x2 = x - half_size, x + half_size
        y1, y2 = y - half_size, y + half_size

        # Salta le patch che escono dai bordi
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
            print(f"Spot {names[i]} fuori dai bordi: x={x}, y={y}")
            skipped += 1
            continue

        patch = image[y1:y2, x1:x2]

        # Controllo di sicurezza
        if patch.size == 0:
            print(f"Patch vuota per lo spot {names[i]}")
            skipped += 1
            continue

        patch = cv2.resize(
            patch,
            (224, 224),
            interpolation=cv2.INTER_CUBIC
        )

        output_path = os.path.join(patch_img_dir, str(names[i]) + ".jpg")
        cv2.imwrite(output_path, patch)
        saved += 1

    print(f"Patch salvate: {saved}; spot saltati: {skipped}")


def split_spatial(root_dir, spot_size=224):
    img_dir = root_dir + '/wsi/'
    coord_dir = root_dir + '/coords/'
    gene_exp_dir = root_dir + '/gene_exp/'
    label_dir=root_dir+ '/clinical/'
    patch_dir = root_dir + '/patches/'
    os.makedirs(patch_dir, exist_ok=True)

    for image_name in os.listdir(img_dir):
        # print(image_name)
        img = cv2.imread(img_dir + image_name)
        img_name = image_name.split('.')[0]
        print("Reading image: ", img_name)



        coords = pd.read_csv(coord_dir + img_name + '.csv.gz', index_col=0)
        gene_exp = pd.read_csv(gene_exp_dir + img_name + '_stdata.tsv.gz',sep="\t", compression="gzip", index_col=0)
        label=pd.read_csv(label_dir+ img_name + '_Coords.tsv.gz',sep="\t", compression="gzip", index_col=0)
        print("gene_exp shape:", gene_exp.shape)
        print("coords shape:", coords.shape)
        print("label shape:", coords.shape)


        print("\nPrimi indici gene_exp:")
        print(gene_exp.index[:10].tolist())

        print("\nPrimi indici coords:")
        print(coords.index[:10].tolist())


        print("\nPrimi indici coords:")
        print(label.index[:10].tolist())

        print("\nTipo indice gene_exp:", gene_exp.index.dtype)
        print("Tipo indice coords:", coords.index.dtype)

        missing = gene_exp.index.difference(coords.index)
        print("\nSpot in gene_exp ma non in coords:", len(missing))
        print(missing[:20].tolist())

        print("\nSpot comuni:", len(gene_exp.index.intersection(coords.index)))
        common_spots = gene_exp.index[
            gene_exp.index.isin(coords.index)
        ]
        gene_exp = gene_exp.loc[common_spots]
        coords = coords.loc[common_spots]
        # coords.drop(['in_tissue'], axis=1, inplace=True)
        coords = coords.round(0).astype(int)
        # coords.columns = ['pixel_x', 'pixel_y']
        x_coord = coords['X']
        y_coord = coords['Y']

        generate_patch(patch_dir, img, img_name, x_coord, y_coord, gene_exp.index, spot_size)

#patch loading and embedding extraction with UNIv2
def load_jpeg_patch_paths(folder: Path):

    paths = sorted(
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg"}
    )

    if not paths:
        raise ValueError(
            f"No patch JPEG founded in {folder}"
        )

    records = []

    for path in paths:
        folder_name = path.parent.name

        records.append({
            "folder_name": folder_name,
            "patch_name": path.stem,
            "image_path": str(path),
        })

    patches_df = pd.DataFrame(records)

    print("Patch founded:", len(patches_df))
    print("Folder founded:", patches_df["folder_name"].nunique())

    print("\nEsempi:")
    print(patches_df.head())

    return patches_df
def create_uni2h_model(device):

    timm_kwargs = dict(
        img_size=224,
        patch_size=14,
        depth=24,
        num_heads=24,
        init_values=1e-5,
        embed_dim=1536,
        mlp_ratio=2.66667 * 2,
        num_classes=0,
        no_embed_class=True,
        mlp_layer=timm.layers.SwiGLUPacked,
        act_layer=torch.nn.SiLU,
        reg_tokens=8,
        dynamic_img_size=True
    )

    model = timm.create_model(
        "hf-hub:MahmoodLab/UNI2-h",
        pretrained=True,
        **timm_kwargs
    )

    model.eval().to(device)

    return model


def build_preprocess(model):

    config = timm.data.resolve_model_data_config(model)

    return timm.data.create_transform(
        **config,
        is_training=False
    )


def extract_patch_embeddings(
    patches_df,
    model,
    preprocess,
    device,
    batch_size=32
):

    all_embeddings = []

    paths = patches_df["image_path"].tolist()

    with torch.inference_mode():

        for i in tqdm.tqdm(
            range(0, len(paths), batch_size),
            desc="Extracting UNI2-h embeddings"
        ):

            batch_paths = paths[i:i + batch_size]

            images = [
                preprocess(
                    Image.open(path).convert("RGB")
                )
                for path in batch_paths
            ]

            batch = torch.stack(images).to(device)

            embeddings = model(batch)

            all_embeddings.append(
                embeddings.cpu().numpy()
            )

    return np.concatenate(all_embeddings, axis=0)