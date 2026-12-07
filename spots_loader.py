from pathlib import Path
import shutil
import tarfile
import urllib.request
import numpy as np
import pandas as pd
import scanpy as sc
from PIL import Image
from scipy import io as sio, sparse

out_dir = Path("./data/spots_spleen_rep1")
mod1_dir = out_dir / "modality_1_gene_expression"
mod2_dir = out_dir / "modality_2_images"
mod3_dir = out_dir / "modality_3_spatial_coords"
raw_dir = out_dir / "_raw"

for d in (mod1_dir, mod2_dir, mod3_dir, raw_dir):
    d.mkdir(parents=True, exist_ok=True)

base_url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE198nnn/GSE198353/suppl"
downloads = {
    "gex.h5": f"{base_url}/GSE198353_spleen_rep_1_filtered_feature_bc_matrix.h5",
    "spatial.tar.gz": f"{base_url}/GSE198353_spleen_replicate_1_spatial.tar.gz",
}

for fname, url in downloads.items():
    dest = raw_dir / fname
    if not dest.exists():
        print(f"Downloading {fname}...")
        urllib.request.urlretrieve(url, dest)

spatial_extract_dir = raw_dir / "spatial_extracted"
spatial_extract_dir.mkdir(exist_ok=True)
with tarfile.open(raw_dir / "spatial.tar.gz", "r:gz") as tar:
    tar.extractall(path=spatial_extract_dir)

adata = sc.read_10x_h5(raw_dir / "gex.h5")
adata.var_names_make_unique()

# Locate tissue positions & scale factors inside extracted spatial archive
pos_candidates = list(spatial_extract_dir.rglob("*tissue_positions*.csv"))
scale_candidates = list(spatial_extract_dir.rglob("*scalefactors*.json"))
img_candidates = list(spatial_extract_dir.rglob("*.png")) + list(spatial_extract_dir.rglob("*.tif"))

coords = np.zeros((adata.n_obs, 2), dtype=np.float64)
matched_count = 0
if pos_candidates:
    pos_path = pos_candidates[0]
    # Visium tissue_positions_list.csv has no header; tissue_positions.csv has header
    first_line = pos_path.read_text(errors="ignore").splitlines()[0]
    has_header = "barcode" in first_line.lower()
    pos_df = pd.read_csv(pos_path, header=0 if has_header else None)
    if not has_header:
        pos_df.columns = [
            "barcode",
            "in_tissue",
            "array_row",
            "array_col",
            "px_row_fullres",
            "px_col_fullres",
        ][: pos_df.shape[1]]
    pos_df = pos_df.set_index("barcode")
    common = adata.obs_names.intersection(pos_df.index)
    matched_count = len(common)
    idx_map = {bc: i for i, bc in enumerate(adata.obs_names)}
    for bc in common:
        row = pos_df.loc[bc]
        # Store [x, y] -> [px_col_fullres, px_row_fullres]
        coords[idx_map[bc], 0] = float(row.iloc[-1])
        coords[idx_map[bc], 1] = float(row.iloc[-2])

spot_ids = adata.obs_names.astype(str).to_numpy()
gene_names = adata.var_names.astype(str).to_numpy()

# Modality 1: Gene expression (.mat)
raw_x = adata.X.tocsr() if sparse.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
sio.savemat(
    mod1_dir / "gene_expression.mat",
    {"gene_expression": raw_x, "spot_ids": spot_ids, "gene_names": gene_names},
    do_compression=True,
)

# Modality 2: Images
saved_imgs = []
for src in img_candidates:
    dst = mod2_dir / src.name
    if src.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        shutil.copy2(src, dst)
        saved_imgs.append(dst.name)
    elif src.suffix.lower() in {".tif", ".tiff"}:
        with Image.open(src) as im:
            arr = np.asarray(im)
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            png_dst = mod2_dir / f"{src.stem}.png"
            Image.fromarray(arr).save(png_dst)
            saved_imgs.append(png_dst.name)

# Modality 3: Spatial coordinates (.mat)
mat3_data = {"spatial_coords": coords, "spot_ids": spot_ids}
if scale_candidates:
    import json
    sf = json.loads(scale_candidates[0].read_text())
    for k, v in sf.items():
        safe_k = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(k))
        mat3_data[safe_k] = v

sio.savemat(mod3_dir / "spatial_coords.mat", mat3_data, do_compression=True)
print(f"Loaded SPOTS: {adata.shape[0]} spots x {adata.shape[1]} genes | Matched coords: {matched_count}")
print(f"Saved images: {saved_imgs}")