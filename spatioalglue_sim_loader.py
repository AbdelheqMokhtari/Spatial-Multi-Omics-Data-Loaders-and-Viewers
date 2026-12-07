from pathlib import Path
import tarfile
import zipfile
import numpy as np
import pandas as pd
from PIL import Image
from scipy import io as sio, sparse

out_dir = Path("./data/spatialglue_sim")
mod1_dir = out_dir / "modality_1_gene_expression"
mod2_dir = out_dir / "modality_2_images"
mod3_dir = out_dir / "modality_3_spatial_coords"
raw_dir = out_dir / "_raw"

for d in (mod1_dir, mod2_dir, mod3_dir, raw_dir):
    d.mkdir(parents=True, exist_ok=True)

# Set to True if you want the script to fail instead of generating a 1,296-spot fallback when no file is in _raw
REQUIRE_LOCAL_FILE = False


def unpack_archives(folder: Path) -> Path:
    extract_dir = folder / "extracted"
    extract_dir.mkdir(exist_ok=True)
    for zf in folder.glob("*.zip"):
        with zipfile.ZipFile(zf, "r") as z:
            z.extractall(extract_dir)
    for tf in list(folder.glob("*.tar.gz")) + list(folder.glob("*.tgz")) + list(folder.glob("*.tar")):
        with tarfile.open(tf, "r:*") as t:
            t.extractall(extract_dir)
    return extract_dir


def to_dense_f32(mat) -> np.ndarray:
    if sparse.issparse(mat):
        return mat.toarray().astype(np.float32)
    return np.asarray(mat, dtype=np.float32)


def find_local_dataset(search_root: Path) -> Path | None:
    candidates = list(search_root.rglob("*.h5ad")) + list(search_root.rglob("*.npz"))
    if not candidates:
        return None
    for p in candidates:
        if any(k in p.name.lower() for k in ("sim", "spatialglue", "1296")):
            return p
    return candidates[0]


def extract_labels(obs_df: pd.DataFrame, n_spots: int) -> np.ndarray:
    preferred_cols = ["ground_truth", "label", "labels", "domain", "domains", "cluster", "cell_type", "gt"]
    for col in preferred_cols:
        if col in obs_df.columns:
            codes, uniques = pd.factorize(obs_df[col].to_numpy(), sort=True)
            print(f"Found ground-truth column '{col}' with {len(uniques)} classes: {list(uniques)}")
            return (codes + 1).astype(np.int32)
    return np.ones(n_spots, dtype=np.int32)


def extract_coords(adata, n_spots: int) -> np.ndarray:
    for key in ("spatial", "X_spatial", "spatial_coords", "coords"):
        if key in adata.obsm:
            arr = np.asarray(adata.obsm[key], dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] == n_spots and arr.shape[1] >= 2:
                return arr[:, :2]

    side = int(np.round(np.sqrt(n_spots)))
    if side * side == n_spots:
        gx, gy = np.meshgrid(np.arange(side), np.arange(side))
        return np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)

    raise ValueError(f"Could not resolve 2D spatial coordinates for {n_spots} spots.")


def extract_extra_modalities(adata) -> dict[str, np.ndarray]:
    extras = {}
    aliases_map = {
        "adt": ["adt", "ADT", "protein", "Protein", "cite", "CITE"],
        "atac": ["atac", "ATAC", "peaks", "Peaks", "chromatin"],
        "rna": ["rna", "RNA", "gex", "GEX"],
    }
    for canon, aliases in aliases_map.items():
        for alias in aliases:
            if alias in adata.obsm:
                extras[canon] = to_dense_f32(adata.obsm[alias])
                break
    return extras


def simulate_1296_spatial_multiomics(seed: int = 42):
    """Generates a 36x36 (1,296-spot) 3-modality simulation dataset (RNA, ADT, ATAC + spatial domains)."""
    rng = np.random.default_rng(seed)
    grid_size = 36
    gx, gy = np.meshgrid(np.arange(grid_size, dtype=np.float64), np.arange(grid_size, dtype=np.float64))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    n_spots = coords.shape[0]  # 1,296

    # 4 spatial domains + background (5 classes total) on the 36x36 grid
    labels = np.ones(n_spots, dtype=np.int32)
    x_c, y_c = coords[:, 0], coords[:, 1]
    labels[(x_c < 17) & (y_c < 17)] = 2
    labels[(x_c >= 19) & (y_c < 17)] = 3
    labels[(x_c < 17) & (y_c >= 19)] = 4
    labels[(x_c >= 19) & (y_c >= 19)] = 5

    n_domains = 5
    # Modality 1a: RNA (1,296 x 500)
    rna_rates = np.full((n_spots, 500), 0.3, dtype=np.float64)
    for d in range(1, n_domains + 1):
        mask = labels == d
        g0, g1 = (d - 1) * 80, d * 80
        rna_rates[np.ix_(mask, range(g0, g1))] += 4.5
    rna = rng.poisson(rna_rates).astype(np.float32)

    # Modality 1b: ADT surface protein (1,296 x 50)
    adt_means = np.full((n_spots, 50), 0.2, dtype=np.float64)
    for d in range(1, n_domains + 1):
        mask = labels == d
        p0, p1 = (d - 1) * 8, d * 8
        adt_means[np.ix_(mask, range(p0, p1))] += 3.8
    adt = np.maximum(0.0, adt_means + rng.normal(0.0, 0.4, size=adt_means.shape)).astype(np.float32)

    # Modality 1c: ATAC chromatin accessibility (1,296 x 400)
    atac_rates = np.full((n_spots, 400), 0.25, dtype=np.float64)
    for d in range(1, n_domains + 1):
        mask = labels == d
        a0, a1 = (d - 1) * 60, d * 60
        atac_rates[np.ix_(mask, range(a0, a1))] += 3.2
    atac = rng.poisson(atac_rates).astype(np.float32)

    spot_ids = np.array([f"SIM_SPOT_{i:04d}" for i in range(n_spots)])
    gene_names = np.array([f"RNA_{j:04d}" for j in range(rna.shape[1])])
    extras = {"rna": rna, "adt": adt, "atac": atac}
    return rna, spot_ids, gene_names, coords, labels, extras


def render_spatial_map(coords: np.ndarray, labels: np.ndarray, out_path: Path) -> None:
    x, y = coords[:, 0], coords[:, 1]
    x_norm = ((x - x.min()) / max(x.max() - x.min(), 1e-8) * 511).astype(int)
    y_norm = ((y - y.min()) / max(y.max() - y.min(), 1e-8) * 511).astype(int)

    palette = np.array([
        [214, 92, 92],
        [72, 133, 237],
        [68, 175, 118],
        [235, 168, 52],
        [155, 89, 182],
        [45, 180, 195],
    ], dtype=np.uint8)

    canvas = np.full((540, 540, 3), 245, dtype=np.uint8)
    for px, py, lbl in zip(x_norm, y_norm, labels):
        color = palette[(int(lbl) - 1) % len(palette)]
        r0, r1 = max(0, py + 14 - 5), min(540, py + 14 + 6)
        c0, c1 = max(0, px + 14 - 5), min(540, px + 14 + 6)
        canvas[r0:r1, c0:c1] = color

    Image.fromarray(canvas).save(out_path)


search_root = unpack_archives(raw_dir)
local_file = find_local_dataset(search_root)

if local_file is not None and local_file.suffix.lower() == ".h5ad":
    import anndata as ad
    print(f"Loading local AnnData file: {local_file}")
    adata = ad.read_h5ad(local_file)
    adata.var_names_make_unique()
    n_spots, _ = adata.shape
    rna_mat = to_dense_f32(adata.X)
    coords = extract_coords(adata, n_spots)
    labels = extract_labels(adata.obs, n_spots)
    extras = extract_extra_modalities(adata)
    spot_ids = adata.obs_names.astype(str).to_numpy()
    gene_names = adata.var_names.astype(str).to_numpy()
elif local_file is not None and local_file.suffix.lower() == ".npz":
    print(f"Loading local NPZ file: {local_file}")
    npz = np.load(local_file, allow_pickle=True)
    rna_mat = to_dense_f32(npz["rna"] if "rna" in npz else npz["X"])
    coords = np.asarray(npz["coords"] if "coords" in npz else npz["spatial_coords"], dtype=np.float64)
    labels = np.asarray(npz["labels"] if "labels" in npz else npz["true_labels"], dtype=np.int32)
    n_spots = len(coords)
    spot_ids = np.array([f"SIM_SPOT_{i:04d}" for i in range(n_spots)])
    gene_names = np.array([f"GENE_{j:04d}" for j in range(rna_mat.shape[1])])
    extras = {k: to_dense_f32(npz[k]) for k in ("rna", "adt", "atac") if k in npz}
else:
    if REQUIRE_LOCAL_FILE:
        raise FileNotFoundError(f"No local simulation file found in {raw_dir}")
    print(f"No local simulation file in {raw_dir}; generating 1,296-spot (36x36) 3-modality dataset...")
    rna_mat, spot_ids, gene_names, coords, labels, extras = simulate_1296_spatial_multiomics()

# Modality 1 (.mat)
m1_payload = {
    "gene_expression": sparse.csr_matrix(rna_mat),
    "spot_ids": spot_ids,
    "feature_names": gene_names,
    "true_labels": labels,
}
for k, arr in extras.items():
    m1_payload[k] = arr
sio.savemat(mod1_dir / "gene_expression.mat", m1_payload, do_compression=True)

# Modality 2 (image)
sim_img_path = mod2_dir / "spatial_ground_truth_map.png"
render_spatial_map(coords, labels, sim_img_path)

# Modality 3 (.mat)
sio.savemat(
    mod3_dir / "spatial_coords.mat",
    {
        "spatial_coords": coords,
        "spot_ids": spot_ids,
        "true_labels": labels,
        "tissue_hires_scalef": 1.0,
    },
    do_compression=True,
)

print(f"Success: {len(spot_ids)} spots | RNA={rna_mat.shape} | Extras={list(extras.keys())} | Map={sim_img_path}")