from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import io as sio, sparse

data_dir = Path("./data/stereo_cite_seq")
m1 = sio.loadmat(data_dir / "modality_1_gene_expression/gene_expression.mat", squeeze_me=True)
m3 = sio.loadmat(data_dir / "modality_3_spatial_coords/spatial_coords.mat", squeeze_me=True)

gex = m1["gene_expression"]
gex_dense = gex.toarray() if sparse.issparse(gex) else np.asarray(gex)
coords = np.asarray(m3["spatial_coords"], dtype=np.float64)
lib_sizes = np.log1p(gex_dense.sum(axis=1))

print("Stereo-CITE-seq Modality 1 shape:", gex_dense.shape, "| Sparsity:", f"{np.mean(gex_dense == 0):.2%}")
print("Stereo-CITE-seq Modality 3 coords shape:", coords.shape)

imgs = sorted((data_dir / "modality_2_images").glob("*.png"))
fig, axes = plt.subplots(1, 2 if imgs else 1, figsize=(11, 5))
if not imgs:
    axes = [axes]

axes[0].scatter(coords[:, 0], coords[:, 1], c=lib_sizes, s=4, cmap="cividis")
axes[0].invert_yaxis()
axes[0].set_title("Modality 3: Spatial Coords colored by log1p(Counts)")
axes[0].set_aspect("equal")

if imgs:
    with Image.open(imgs[0]) as im:
        arr = np.asarray(im)
    scale_key = next((k for k in m3 if "lowres" in k.lower() or "hires" in k.lower()), None)
    scale = float(m3[scale_key]) if scale_key else 1.0
    axes[1].imshow(arr)
    axes[1].scatter(coords[:, 0] * scale, coords[:, 1] * scale, c=lib_sizes, s=4, alpha=0.85, cmap="cividis")
    axes[1].set_title(f"Modality 2 ({imgs[0].name}) + Coords (scale={scale:.4f})")

plt.tight_layout()
out_plot = data_dir / "stereo_cite_seq_overview.png"
plt.savefig(out_plot, dpi=150)
print("Saved preview to:", out_plot)