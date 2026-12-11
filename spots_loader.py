"""SPOTS - mouse spleen (Ben-Chetrit et al. 2023, Nat. Biotechnol. 41:788).

CRCT paper: "simultaneously sequenced mouse spleen tissue samples, with transcriptome,
proteome sequencing, and retaining 2568 spots."

Sources
  * Omics (RNA + ADT, 2568 spots): SpatialGlue Zenodo 10362607 ``Dataset1_Mouse_Spleen1``.
  * Histology: GEO GSE198353 ``spleen_replicate_1_spatial.tar.gz`` (all 2568 barcodes are in-tissue
    spots of replicate 1).
  * Labels: the paper and its references provide **no** ground truth for this dataset.
"""
import json

import anndata as ad
import numpy as np

import common as C

NAME = "spots_spleen"
PAPER_N_SPOTS = 2568
GEO_FILE = "GSE198353_spleen_replicate_1_spatial.tar.gz"
GEO_URL = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE198nnn/GSE198353/suppl/{GEO_FILE}"

sg = C.ensure_spatialglue() / "Dataset1_Mouse_Spleen1"
geo_dir = C.SOURCES_DIR / "geo_GSE198353_SPOTS"
tar_path = C.ensure_file(GEO_URL, geo_dir / GEO_FILE)
spatial_dir = C.extract_tar(tar_path, geo_dir / "replicate_1") / "spatial"

rna = ad.read_h5ad(sg / "adata_RNA.h5ad")
adt = ad.read_h5ad(sg / "adata_ADT.h5ad")
rna.var_names_make_unique()
assert rna.obs_names.equals(adt.obs_names)
spot_ids = rna.obs_names.astype(str).to_numpy()

w = C.DatasetWriter(NAME)
w.check("n_spots == paper (2568)", len(spot_ids) == PAPER_N_SPOTS, f"{len(spot_ids)}")
w.save_omics(spot_ids, rna.X, rna.var_names, extra={"adt": (adt.X, adt.var_names)})

pos = C.visium_positions(spatial_dir / "tissue_positions_list.csv")
sf = json.loads((spatial_dir / "scalefactors_json.json").read_text())
matched = np.isin(spot_ids, pos.index)
w.check("all spots found in GEO tissue_positions", bool(matched.all()), f"{matched.sum()}/{len(spot_ids)}")
p = pos.loc[spot_ids]
w.check("all spots in_tissue", bool((p["in_tissue"] == 1).all()))
w.check("SpatialGlue coords == array_row/col",
        bool(np.array_equal(np.asarray(rna.obsm["spatial"]), p[["array_row", "array_col"]].to_numpy())))

w.save_image(spatial_dir / "tissue_hires_image.png", "hires.png")
w.save_image(spatial_dir / "tissue_lowres_image.png", "lowres.png")
w.save_image_info({
    "kind": "10x Visium H&E (tissue_hires / tissue_lowres) of spleen replicate 1",
    "files": ["hires.png", "lowres.png"],
    "source": f"GEO GSE198353 ({GEO_FILE})",
    "scalefactors": sf,
    "pixel_coords": "modality_3 pixel_coords_hires = [x, y] = [pxl_col, pxl_row] * tissue_hires_scalef",
})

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

w.save_labels(
    spot_ids,
    None,
    available=False,
    label_type="none",
    source="not provided by CRCT, PRAGA, SpatialGlue or Ben-Chetrit et al.",
    notes="No ground-truth annotation is published for SPOTS spleen; CRCT reports no labelled metrics for it. "
          "All labels are -1.",
)
w.finish(
    paper="CRCT AAAI 2026 - SPOTS",
    reference="Ben-Chetrit et al. 2023 Nat Biotechnol 41:788 (GEO GSE198353)",
    omics_source="SpatialGlue Zenodo 10362607 Dataset1_Mouse_Spleen1",
    image_source="GEO GSE198353 spleen replicate 1",
)
