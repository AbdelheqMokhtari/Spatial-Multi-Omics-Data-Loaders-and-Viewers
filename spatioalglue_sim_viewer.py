from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import io as sio, sparse

data_dir = Path("./data/spatialglue_sim")
m1_path = data_dir / "modality_1_gene_expression/gene_expression.mat"
m3_path = data_dir / "modality_3_spatial_coords/spatial_coords.mat"
img_path = data_dir / "modality_2_images/spatial_ground_truth_map.png"

m1 = sio.loadmat(m1_path, squeeze_me=True)
m3 = sio.loadmat(m3_path, squeeze_me=True)

gex = m1["gene_expression"]
gex_dense = gex.toarray() if sparse.issparse(gex) else np.asarray(gex, dtype=np.float32)
coords = np.asarray(m3["spatial_coords"], dtype=np.float64)
labels = np.asarray(m1.get("true_labels", m3.get("true_labels", np.ones(len(coords)))))

print("=== SpatialGlue Simulation Summary ===")
print(f"Primary matrix shape: {gex_dense.shape} | Zero fraction: {np.mean(gex_dense == 0):.2%}")
print(f"Spatial coords shape: {coords.shape}")

unique_lbls, counts_lbls = np.unique(labels, return_counts=True)
print("Ground-truth label counts:", dict(zip(unique_lbls.tolist(), counts_lbls.tolist())))

extra_keys = [
    k for k in m1.keys()
    if not k.startswith("__") and k not in {"gene_expression", "spot_ids", "feature_names", "true_labels"}
]
for k in extra_keys:
    arr = np.asarray(m1[k])
    print(f"Modality '{k}': shape={arr.shape}, dtype={arr.dtype}, zero_frac={np.mean(arr == 0):.2%}")

lib_sizes = np.log1p(gex_dense.sum(axis=1))
scale = float(m3.get("tissue_hires_scalef", 1.0))

n_panels = 3 if img_path.exists() else 2
fig, axes = plt.subplots(1, n_panels, figsize=(5.5 * n_panels, 5))

# Panel 1: Spatial coordinates colored by ground-truth domain labels
axes[0].scatter(coords[:, 0], coords[:, 1], c=labels, s=16, cmap="tab10")
axes[0].invert_yaxis()
axes[0].set_title("Modality 3: Coords by True Labels")
axes[0].set_xlabel("x")
axes[0].set_ylabel("y")
axes[0].set_aspect("equal")

# Panel 2: Spatial coordinates colored by log1p total counts
sc_plot = axes[1].scatter(coords[:, 0], coords[:, 1], c=lib_sizes, s=16, cmap="viridis")
axes[1].invert_yaxis()
axes[1].set_title("Coords by log1p(Total Counts)")
axes[1].set_xlabel("x")
axes[1].set_ylabel("y")
axes[1].set_aspect("equal")
plt.colorbar(sc_plot, ax=axes[1], fraction=0.046, pad=0.04)

# Panel 3: Rendered spatial reference map from Modality 2
if img_path.exists():
    with Image.open(img_path) as im:
        img_arr = np.asarray(im)
    axes[2].imshow(img_arr)
    axes[2].scatter(coords[:, 0] * scale, coords[:, 1] * scale, c=labels, s=10, alpha=0.7, cmap="tab10")
    axes[2].set_title(f"Modality 2 ({img_path.name})")
    axes[2].axis("off")

plt.tight_layout()
out_plot = data_dir / "spatialglue_sim_overview.png"
plt.savefig(out_plot, dpi=150)
print("Saved overview plot to:", out_plot.resolve())