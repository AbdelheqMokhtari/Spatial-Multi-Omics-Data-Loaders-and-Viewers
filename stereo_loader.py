"""Stereo-CITE-seq - mouse thymus (Liao et al. 2023, bioRxiv 2023-04).

CRCT paper: "A multi-modal slice of mouse thymus providing RNA and ADT plus spatial
coordinates for 4697 spots."

Sources
  * Omics (RNA + ADT, 4697 bin-spots): SpatialGlue Zenodo 10362607 ``Dataset3_Mouse_Thymus1``.
  * Histology: **not publicly available** - the matching ssDNA/H&E image of this chip is not
    distributed by SpatialGlue, PRAGA or the Stereo-CITE-seq preprint (raw reads: CNGB CNP0004285).
    ``modality_2_images`` therefore contains only a rendered spatial map, clearly marked as such.
  * Labels: no ground truth is published for this dataset.

Note: PRAGA additionally applies ``filter_cells(min_genes=80)`` (-> 4468 spots); the CRCT paper
reports 4697, so all spots are kept here and the PRAGA mask is stored as ``praga_filter_mask``.
"""
import anndata as ad
import numpy as np
import scanpy as sc

import common as C

NAME = "stereo_cite_seq_thymus"
PAPER_N_SPOTS = 4697

sg = C.ensure_spatialglue() / "Dataset3_Mouse_Thymus1"
rna = ad.read_h5ad(sg / "adata_RNA.h5ad")
adt = ad.read_h5ad(sg / "adata_ADT.h5ad")
rna.var_names_make_unique()
assert rna.obs_names.equals(adt.obs_names)
spot_ids = rna.obs_names.astype(str).to_numpy()
coords = np.asarray(rna.obsm["spatial"], dtype=float)

tmp = rna.copy()
sc.pp.filter_genes(tmp, min_cells=10)
sc.pp.filter_cells(tmp, min_genes=80)
praga_mask = np.isin(spot_ids, tmp.obs_names)

w = C.DatasetWriter(NAME)
w.check("n_spots == paper (4697)", len(spot_ids) == PAPER_N_SPOTS, f"{len(spot_ids)}")
w.save_omics(spot_ids, rna.X, rna.var_names, extra={"adt": (adt.X, adt.var_names)})

# Modality 2: no public histology -> rendered map (NOT a histology image)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

lib = np.log1p(np.asarray(rna.X.sum(axis=1)).ravel())
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(coords[:, 0], coords[:, 1], c=lib, s=4, cmap="magma")
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("NOT histology: log1p(total RNA counts) at Stereo-seq bins")
fig.savefig(w.mod2 / "rendered_spatial_map_NOT_histology.png", dpi=150, bbox_inches="tight")
plt.close(fig)
w.save_image_info({
    "kind": "none - no public histology image for this section",
    "files": ["rendered_spatial_map_NOT_histology.png"],
    "source": "rendered from modality_1/modality_3",
    "notes": "Raw Stereo-CITE-seq data: CNGB CNP0004285. If you obtain the ssDNA/H&E image for chip of "
             "Dataset3_Mouse_Thymus1, place it in this folder; coordinates are Stereo-seq DNB units.",
})
w.check("histology image available", False, "no public image (see image_info.json)")

w.save_coords(spot_ids, coords, extra={"praga_filter_mask": praga_mask.astype(float)})

w.save_labels(
    spot_ids,
    None,
    available=False,
    label_type="none",
    source="not provided by CRCT, PRAGA, SpatialGlue or Liao et al.",
    notes="No ground-truth annotation is published for the Stereo-CITE-seq thymus; all labels are -1.",
)
w.finish(
    paper="CRCT AAAI 2026 - Stereo-CITE-seq",
    reference="Liao et al. 2023 bioRxiv (Stereo-CITE-seq); SpatialGlue (Long et al. 2024)",
    omics_source="SpatialGlue Zenodo 10362607 Dataset3_Mouse_Thymus1",
    image_source=None,
    praga_filter_n_spots=int(praga_mask.sum()),
)
