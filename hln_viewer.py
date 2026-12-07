from pathlib import Path
import numpy as np
from PIL import Image
from scipy import io as sio, sparse

base = Path("./data/hln_views")

# 1. Inspect Modality 1 (.mat)
m1 = sio.loadmat(base / "modality_1_gene_expression/gene_expression.mat", squeeze_me=True)
gex = m1["gene_expression"]
gex_dense = gex.toarray() if sparse.issparse(gex) else np.asarray(gex)
spot_lib_sizes = gex_dense.sum(axis=1)
sparsity = np.mean(gex_dense == 0)

print("=== Modality 1: Gene Expression ===")
print("Shape:", gex_dense.shape, "| Sparsity:", f"{sparsity:.2%}")
print("Spot counts min/median/max:", spot_lib_sizes.min(), np.median(spot_lib_sizes), spot_lib_sizes.max())

# 2. Inspect Modality 2 (Images)
print("\n=== Modality 2: Images ===")
for img_path in sorted((base / "modality_2_images").glob("*.png")):
    with Image.open(img_path) as im:
        arr = np.asarray(im)
        print(f"{img_path.name}: shape={arr.shape}, dtype={arr.dtype}, min/max={arr.min()}/{arr.max()}")

# 3. Inspect Modality 3 (.mat)
m3 = sio.loadmat(base / "modality_3_spatial_coords/spatial_coords.mat", squeeze_me=True)
coords = np.asarray(m3["spatial_coords"])
print("\n=== Modality 3: Spatial Coordinates ===")
print("Shape:", coords.shape, "| dtype:", coords.dtype)
print("X range:", coords[:, 0].min(), "to", coords[:, 0].max())
print("Y range:", coords[:, 1].min(), "to", coords[:, 1].max())
for key in m3:
    if not key.startswith("__") and key not in {"spatial_coords", "spot_ids"}:
        print(f"Scale/meta '{key}':", m3[key])