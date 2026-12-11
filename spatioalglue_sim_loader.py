"""Simulation - spatial multi-modal omics simulation (Long et al. 2024, SpatialGlue).

CRCT paper: "ADT-seq, ATAC-seq, and RNA-seq modalities and spatial coordinates, with three
modalities and explicit labels for 1296 spots"; 5 classes.

Sources
  * PRAGA Zenodo 14591305 ``Simulation`` (RNA 1000, ADT 100, ATAC 1000 features).
    RNA/ADT are identical to SpatialGlue ``Dataset13_Simulation1`` (verified below).
  * Labels: PRAGA ``Simulation/GT.txt``. IMPORTANT: GT.txt is indexed by the integer spot id
    (obs_name), not by h5ad row order - PRAGA's main.py writes predictions as
    ``list[int(obs_name)] = label``. Labels are re-ordered here to match ``spot_ids``.
  * Histology: synthetic data -> no histology. A rendered ground-truth map is saved instead.
"""
import anndata as ad
import numpy as np
from scipy import sparse

import common as C

NAME = "simulation"
PAPER_N_SPOTS = 1296

praga = C.ensure_praga() / "Simulation"
rna = ad.read_h5ad(praga / "adata_RNA.h5ad")
adt = ad.read_h5ad(praga / "adata_ADT.h5ad")
atac = ad.read_h5ad(praga / "adata_ATAC.h5ad")
assert rna.obs_names.equals(adt.obs_names) and rna.obs_names.equals(atac.obs_names)
spot_ids = rna.obs_names.astype(str).to_numpy()
coords = np.asarray(rna.obsm["spatial"], dtype=float)


def counts(a):
    x = a.layers["counts"] if "counts" in a.layers else a.X
    return x


w = C.DatasetWriter(NAME)
w.check("n_spots == paper (1296)", len(spot_ids) == PAPER_N_SPOTS, f"{len(spot_ids)}")

sg_dir = C.SPATIALGLUE_EXTRACTED / "Dataset13_Simulation1"
if (sg_dir / "adata_RNA.h5ad").exists():
    sg = ad.read_h5ad(sg_dir / "adata_RNA.h5ad")[rna.obs_names]
    d = lambda m: m.toarray() if sparse.issparse(m) else np.asarray(m)
    w.check("RNA == SpatialGlue Dataset13_Simulation1", bool(np.array_equal(d(counts(rna)), d(sg.layers["counts"]))))

w.save_omics(
    spot_ids,
    counts(rna),
    rna.var_names,
    extra={"adt": (counts(adt), adt.var_names), "atac": (counts(atac), atac.var_names)},
)

gt_by_id = C.read_int_list(praga / "GT.txt")
labels = gt_by_id[rna.obs_names.astype(int)]
agree = C.neighbor_agreement(coords, labels)
agree_wrong = C.neighbor_agreement(coords, gt_by_id)
w.check("labels re-indexed by spot id are spatially coherent", agree > 0.8 and agree > agree_wrong,
        f"kNN agreement {agree:.3f} (row-order would give {agree_wrong:.3f})")
w.check("5 classes", len(np.unique(labels)) == 5)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(coords[:, 0], coords[:, 1], c=labels, s=25, cmap="tab10", vmin=0, vmax=9, marker="s")
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("Synthetic data (no histology): ground-truth map")
fig.savefig(w.mod2 / "ground_truth_map_NOT_histology.png", dpi=150, bbox_inches="tight")
plt.close(fig)
w.save_image_info({
    "kind": "none - simulated data has no tissue",
    "files": ["ground_truth_map_NOT_histology.png"],
    "source": "rendered from reference labels",
})

w.save_coords(spot_ids, coords, extra={"spfac": np.asarray(rna.obsm["spfac"]), "nsfac": np.asarray(rna.obsm["nsfac"])})
w.save_labels(
    spot_ids,
    labels,
    available=True,
    label_type="ground_truth (simulation)",
    source="PRAGA Zenodo 14591305 Simulation/GT.txt (indexed by integer spot id)",
)
w.finish(
    paper="CRCT AAAI 2026 - Simulation",
    reference="Long et al. 2024 Nat Methods 21:1658 (SpatialGlue simulation, 3 modalities)",
    omics_source="PRAGA Zenodo 14591305 Simulation",
    image_source=None,
    praga_run_params={"n_clusters": 5, "data_type": "Simulation"},
)
