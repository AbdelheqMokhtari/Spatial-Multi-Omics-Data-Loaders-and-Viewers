from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy import io as sio, sparse

out_dir = Path("./data/mouse_brain_anterior")
mod1_dir = out_dir / "modality_1_gene_expression"
mod2_dir = out_dir / "modality_2_images"
mod3_dir = out_dir / "modality_3_spatial_coords"

for d in (mod1_dir, mod2_dir, mod3_dir):
    d.mkdir(parents=True, exist_ok=True)

sample_id = "V1_Mouse_Brain_Sagittal_Anterior"

try:
    import squidpy as sq
    adata = sq.datasets.visium(sample_id=sample_id, include_hires_tiff=True)
except Exception:
    import scanpy as sc
    adata = sc.datasets.visium_sge(sample_id=sample_id, include_hires_tiff=True)

adata.var_names_make_unique()
spot_ids = adata.obs_names.astype(str).to_numpy()
gene_names = adata.var_names.astype(str).to_numpy()

# Modality 1: Gene expression (.mat)
raw_x = adata.X.tocsr() if sparse.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
sio.savemat(
    mod1_dir / "gene_expression.mat",
    {"gene_expression": raw_x, "spot_ids": spot_ids, "gene_names": gene_names},
    do_compression=True,
)

# Modality 2: Images (2 Images)
spatial_info = adata.uns.get("spatial", {}).get(sample_id, {})
images_dict = spatial_info.get("images", {})
scalefactors = spatial_info.get("scalefactors", {})

saved_imgs = []
for img_key, img_arr in images_dict.items():
    arr = np.asarray(img_arr)
    if arr.dtype != np.uint8:
        max_val = float(arr.max()) if arr.size > 0 else 1.0
        arr = (
            (arr / max_val * 255.0).clip(0, 255).astype(np.uint8)
            if max_val > 1.0
            else (arr * 255.0).clip(0, 255).astype(np.uint8)
        )
    out_img = mod2_dir / f"{img_key}.png"
    Image.fromarray(arr).save(out_img)
    saved_imgs.append(out_img.name)

# Modality 3: Spatial coordinates (.mat)
spatial_coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
mat3_data = {"spatial_coords": spatial_coords, "spot_ids": spot_ids}
for k, v in scalefactors.items():
    safe_k = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(k))
    mat3_data[safe_k] = v

sio.savemat(mod3_dir / "spatial_coords.mat", mat3_data, do_compression=True)
print(f"Loaded Mouse Brain: {adata.shape[0]} spots x {adata.shape[1]} genes | Images: {saved_imgs}")