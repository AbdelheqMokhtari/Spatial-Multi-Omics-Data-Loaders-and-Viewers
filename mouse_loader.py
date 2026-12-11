"""MB - spatial epigenome-transcriptome mouse brain (Zhang et al. 2023, Nature 616:113).

CRCT paper: "paired ATAC-RNA ... MB has 9196 spots used after SpatialGlue preprocessing.
Labels are unavailable, so RNA/ATAC cluster consistency is used for validation."

Sources
  * Omics: PRAGA Zenodo 14591305 ``Mouse_Brain`` (== SpatialGlue Dataset7_Mouse_Brain_ATAC),
    P22 mouse brain, spatial ATAC-RNA-seq, 9215 spots.
  * 9196 spots = PRAGA/SpatialGlue preprocessing ``filter_genes(min_cells=10)`` +
    ``filter_cells(min_genes=200)`` on RNA.
  * Reference labels: PRAGA ``MB_cluster.txt`` (9196 values, 14 clusters) == the original
    ``ATAC_clusters`` of Zhang et al. (verified ARI = 1.0). They are *reference clusters*, not
    manual annotations.
  * Tissue image: GEO GSE205055 / GSM6753043 (MouseBrain_20um_100barcodes_ATAC) spatial folder;
    all 9215 DBiT barcodes match this sample.
"""
import json

import anndata as ad
import numpy as np
import scanpy as sc
from sklearn.metrics import adjusted_rand_score

import common as C

NAME = "mouse_brain"
GEO_ACC, GEO_FILE = "GSM6753043", "GSM6753043_MouseBrain_20um_100barcodes_ATAC_spatial.tar.gz"
PAPER_N_SPOTS = 9196

praga = C.ensure_praga() / "Mouse_Brain"
geo_dir = C.SOURCES_DIR / "geo_GSE205055_MB"
tar_path = C.ensure_file(C.geo_url(GEO_ACC, GEO_FILE), geo_dir / GEO_FILE)
spatial_dir = C.extract_tar(tar_path, geo_dir) / "MouseBrain_20um_100barcodes_ATAC_spatial"

rna = ad.read_h5ad(praga / "adata_RNA.h5ad")
atac = ad.read_h5ad(praga / "adata_peaks_normalized.h5ad")
rna.var_names_make_unique()
atac.var_names_make_unique()
n_raw = rna.n_obs

# Reproduce the spot filtering of SpatialGlue / PRAGA (keeps raw counts in .X).
keep = rna.copy()
sc.pp.filter_genes(keep, min_cells=10)
sc.pp.filter_cells(keep, min_genes=200)
spots = keep.obs_names
rna = rna[spots].copy()
atac = atac[spots].copy()
spot_ids = spots.astype(str).to_numpy()

w = C.DatasetWriter(NAME)
w.check("n_spots == paper (9196)", len(spot_ids) == PAPER_N_SPOTS, f"{n_raw} raw -> {len(spot_ids)} after filter_cells(min_genes=200)")

# Modality 1: RNA counts (all genes) + ATAC peaks (normalized, as distributed) + ATAC LSI used by SpatialGlue/PRAGA
w.save_omics(
    spot_ids,
    rna.X,
    rna.var_names,
    extra={
        "atac": (atac.X, atac.var_names),
        "atac_lsi": (np.asarray(atac.obsm["X_lsi"]), None),
    },
)

# Modality 2: tissue image of the same section
pos = C.visium_positions(spatial_dir / "tissue_positions_list.csv")
sf = json.loads((spatial_dir / "scalefactors_json.json").read_text())
w.save_image(spatial_dir / "tissue_hires_image.png", "hires.png")
w.save_image(spatial_dir / "tissue_lowres_image.png", "lowres.png")
matched = np.isin(spot_ids, pos.index)
w.check("all spots found in GEO tissue_positions", bool(matched.all()), f"{matched.sum()}/{len(spot_ids)}")
w.save_image_info({
    "kind": "DBiT-seq tissue image (brightfield) of the profiled section",
    "files": ["hires.png", "lowres.png"],
    "source": f"GEO GSE205055 / {GEO_ACC} ({GEO_FILE})",
    "scalefactors": sf,
    "pixel_coords": "modality_3 pixel_coords_hires = [x, y] = [pxl_col, pxl_row] * tissue_hires_scalef",
})

# Modality 3: coordinates (SpatialGlue grid coords as used by the paper + image pixel coords)
p = pos.loc[spot_ids]
px_full = p[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=float)
w.save_coords(
    spot_ids,
    np.asarray(rna.obsm["spatial"], dtype=float),
    extra={
        "array_row_col": p[["array_row", "array_col"]].to_numpy(dtype=float),
        "pixel_coords_fullres": px_full,
        "pixel_coords_hires": px_full * sf["tissue_hires_scalef"],
        "pixel_coords_lowres": px_full * sf["tissue_lowres_scalef"],
        "spot_diameter_fullres": sf["spot_diameter_fullres"],
        "tissue_hires_scalef": sf["tissue_hires_scalef"],
        "tissue_lowres_scalef": sf["tissue_lowres_scalef"],
    },
)

# Reference labels
labels = C.read_int_list(praga / "MB_cluster.txt")
w.check("labels length == spots", len(labels) == len(spot_ids), f"{len(labels)}")
ari_atac = adjusted_rand_score(labels, rna.obs["ATAC_clusters"].astype(str))
w.check("MB_cluster.txt == original ATAC_clusters (ARI)", ari_atac > 0.999, f"ARI={ari_atac:.4f}")
w.check("14 clusters (PRAGA/CRCT n_clusters)", len(np.unique(labels)) == 14, f"{len(np.unique(labels))}")
w.save_labels(
    spot_ids,
    labels,
    available=True,
    label_type="reference_clusters (ATAC clusters of Zhang et al. 2023; no manual annotation exists)",
    source="PRAGA Zenodo 14591305 Mouse_Brain/MB_cluster.txt",
    notes="CRCT: 'Labels are unavailable, so RNA/ATAC cluster consistency is used for validation.' "
          "The original RNA clusters are also stored in dataset_info.json -> rna_clusters_ari.",
)
w.finish(
    paper="CRCT AAAI 2026 - MB",
    reference="Zhang et al. 2023 Nature 616:113 (spatial ATAC-RNA-seq, P22 mouse brain)",
    omics_source="PRAGA Zenodo 14591305 Mouse_Brain (== SpatialGlue Zenodo 10362607 Dataset7_Mouse_Brain_ATAC)",
    image_source=f"GEO {GEO_ACC}",
    rna_clusters_ari=float(adjusted_rand_score(labels, rna.obs["RNA_clusters"].astype(str))),
    praga_run_params={"n_clusters": 14, "data_type": "Spatial-epigenome-transcriptome"},
)
