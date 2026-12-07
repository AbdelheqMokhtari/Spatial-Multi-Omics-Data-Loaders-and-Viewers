from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy import io as sio
from scipy import sparse

out_dir = Path("./data/hln_views")
mod1_dir = out_dir / "modality_1_gene_expression"
mod2_dir = out_dir / "modality_2_images"
mod3_dir = out_dir / "modality_3_spatial_coords"

for d in (mod1_dir, mod2_dir, mod3_dir):
    d.mkdir(parents=True, exist_ok=True)

# Optional: add paths to any external/original image files you want copied into Modality 2
EXTRA_IMAGE_PATHS = []

sample_id = "V1_Human_Lymph_Node"

try:
    import squidpy as sq
    adata = sq.datasets.visium(sample_id=sample_id, include_hires_tiff=True)
except Exception:
    import scanpy as sc
    adata = sc.datasets.visium_sge(sample_id=sample_id, include_hires_tiff=True)

adata.var_names_make_unique()
spot_ids = adata.obs_names.astype(str).to_numpy()
gene_names = adata.var_names.astype(str).to_numpy()

# --- Modality 1: Gene Expression (.mat) ---
# Saves both sparse/dense matrix as 'gene_expression' and metadata arrays
raw_x = adata.X
if sparse.issparse(raw_x):
    gex_csr = raw_x.tocsr()
    # MATLAB/SciPy .mat stores sparse matrices natively; also keep dense if small enough (4035 x 36601 float32 ~ 590 MB)
    sio.savemat(
        mod1_dir / "gene_expression.mat",
        {
            "gene_expression": gex_csr,
            "spot_ids": spot_ids,
            "gene_names": gene_names,
        },
        do_compression=True,
    )
else:
    gex_dense = np.asarray(raw_x, dtype=np.float32)
    sio.savemat(
        mod1_dir / "gene_expression.mat",
        {
            "gene_expression": gex_dense,
            "spot_ids": spot_ids,
            "gene_names": gene_names,
        },
        do_compression=True,
    )

# --- Modality 2: Images ---
spatial_info = adata.uns.get("spatial", {}).get(sample_id, {})
images_dict = spatial_info.get("images", {})
scalefactors = spatial_info.get("scalefactors", {})

saved_images = []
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
    saved_images.append(out_img.name)

for src_str in EXTRA_IMAGE_PATHS:
    src_path = Path(src_str)
    if src_path.is_file():
        arr = np.asarray(Image.open(src_path))
        out_img = mod2_dir / src_path.name
        Image.fromarray(arr).save(out_img)
        saved_images.append(out_img.name)

# --- Modality 3: Spatial Coordinates (.mat) ---
spatial_coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
mat3_payload = {
    "spatial_coords": spatial_coords,  # shape (N_spots, 2) -> [x, y]
    "spot_ids": spot_ids,
}
for k, v in scalefactors.items():
    # Sanitize key names for MATLAB struct/variable compatibility
    safe_key = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(k))
    mat3_payload[safe_key] = v

sio.savemat(mod3_dir / "spatial_coords.mat", mat3_payload, do_compression=True)

# Optional human-readable spot table for quick inspection
obs_df = adata.obs.copy()
obs_df["px_x"] = spatial_coords[:, 0]
obs_df["px_y"] = spatial_coords[:, 1]
obs_df.to_csv(out_dir / "spot_summary.csv")

print("Modality 1 (.mat):", mod1_dir / "gene_expression.mat")
print("Modality 2 (images):", saved_images, "in", mod2_dir)
print("Modality 3 (.mat):", mod3_dir / "spatial_coords.mat")