from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import io as sio, sparse

data_dir = Path("./data/mouse_brain_anterior")
m1 = sio.loadmat(data_dir / "modality_1_gene_expression/gene_expression.mat", squeeze_me=True)
m3 = sio.loadmat(data_dir / "modality_3_spatial_coords/spatial_coords.mat", squeeze_me=True)

gex = m1["gene_expression"]
gex_dense = gex.toarray() if sparse.issparse(gex) else np.asarray(gex)
coords = np.asarray(m3["spatial_coords"], dtype=np.float64)
lib_sizes = np.log1p(gex_dense.sum(axis=1))

print("Mouse Brain Modality 1 shape:", gex_dense.shape, "| Sparsity:", f"{np.mean(gex_dense == 0):.2%}")
print("Mouse Brain Modality 3 coords shape:", coords.shape)

lowres_path = data_dir / "modality_2_images/lowres.png"
hires_path = data_dir / "modality_2_images/hires.png"
img_path = lowres_path if lowres_path.exists() else hires_path

fig, axes = plt.subplots(1, 2 if img_path and img_path.exists() else 1, figsize=(11, 5))
if not (img_path and img_path.exists()):
    axes = [axes]

axes[0].scatter(coords[:, 0], coords[:, 1], c=lib_sizes, s=6, cmap="magma")
axes[0].invert_yaxis()
axes[0].set_title("Modality 3: Spatial Coords colored by log1p(Counts)")
axes[0].set_aspect("equal")

if img_path and img_path.exists():
    with Image.open(img_path) as im:
        arr = np.asarray(im)
    scale_key = "tissue_lowres_scalef" if img_path.name == "lowres.png" else "tissue_hires_scalef"
    scale = float(m3[scale_key]) if scale_key in m3 else 1.0
    axes[1].imshow(arr)
    axes[1].scatter(coords[:, 0] * scale, coords[:, 1] * scale, c=lib_sizes, s=5, alpha=0.85, cmap="magma")
    axes[1].set_title(f"Modality 2 ({img_path.name}) + Coords (scale={scale:.4f})")

plt.tight_layout()
out_plot = data_dir / "mouse_brain_overview.png"
plt.savefig(out_plot, dpi=150)
print("Saved preview to + images:", out_plot)