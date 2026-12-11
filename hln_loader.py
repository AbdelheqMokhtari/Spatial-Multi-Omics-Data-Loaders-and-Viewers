"""HLN - Human Lymph Node A1 (Long et al. 2024, SpatialGlue; 10x Visium CytAssist).

CRCT paper: "Human Lymph Node Dataset (HLN) (Long et al. 2024) is a spatial transcriptome
analysis dataset derived from human lymph node sections, which contain RNA sequencing data,
Antibody Derived Tag (ADT) data, spatial coordinates, and manual annotations for 3484 spots."

Sources
  * Omics (RNA 18085 + ADT 31, 3484 spots): PRAGA Zenodo 14591305 ``HLN``
    (== SpatialGlue Zenodo 10362607 ``Dataset11_Human_Lymph_Node_A1``).
  * Ground-truth labels: PRAGA ``HLN/GT_labels.txt`` (3484 values, 10 classes 0..9).
  * Histology (H&E): GEO GSE263617 / GSM8195494 (A1_LN), which is the exact Visium CytAssist
    section (all 3484 barcodes match ``GSM8195494_A1LN_tissue_positions.csv`` with ``in_tissue == 1``).
"""
import anndata as ad
import numpy as np
from scipy import sparse

import common as C

NAME = "hln"
PAPER_N_SPOTS = 3484
GEO_ACC = "GSM8195494"
GEO_FILES = {
    "hires": "GSM8195494_A1LN_tissue_hires_image.png.gz",
    "lowres": "GSM8195494_A1LN_tissue_lowres_image.png.gz",
    "positions": "GSM8195494_A1LN_tissue_positions.csv.gz",
}

praga = C.ensure_praga() / "HLN"
geo_dir = C.SOURCES_DIR / "geo_GSE263617_HLN_A1"
local_files = {}
for key, gz_name in GEO_FILES.items():
    gz_path = C.ensure_file(C.geo_url(GEO_ACC, gz_name), geo_dir / gz_name)
    local_files[key] = C.gunzip_to(gz_path, geo_dir / gz_name[:-3])

rna = ad.read_h5ad(praga / "adata_RNA.h5ad")
adt = ad.read_h5ad(praga / "adata_ADT.h5ad")
rna.var_names_make_unique()
adt.var_names_make_unique()
assert rna.obs_names.equals(adt.obs_names)
spot_ids = rna.obs_names.astype(str).to_numpy()
coords = np.asarray(rna.obsm["spatial"], dtype=float)

w = C.DatasetWriter(NAME)
w.check("n_spots == paper (3484)", len(spot_ids) == PAPER_N_SPOTS, f"{len(spot_ids)}")

sg_dir = C.SPATIALGLUE_EXTRACTED / "Dataset11_Human_Lymph_Node_A1"
if (sg_dir / "adata_RNA.h5ad").exists():
    sg = ad.read_h5ad(sg_dir / "adata_RNA.h5ad")
    d = lambda m: m.toarray() if sparse.issparse(m) else np.asarray(m)
    w.check(
        "RNA == SpatialGlue Dataset11_Human_Lymph_Node_A1",
        rna.obs_names.equals(sg.obs_names) and bool(np.array_equal(d(rna.X), d(sg.X))),
    )

w.save_omics(spot_ids, rna.X, rna.var_names, extra={"adt": (adt.X, adt.var_names)})

# Modality 2: H&E histology from GEO GSM8195494
pos = C.visium_positions(local_files["positions"])
matched = np.isin(spot_ids, pos.index)
w.check("all spots found in GEO tissue_positions", bool(matched.all()), f"{matched.sum()}/{len(spot_ids)}")
p = pos.loc[spot_ids]
w.check("all spots in_tissue == 1", bool((p["in_tissue"] == 1).all()))
w.check(
    "SpatialGlue coords == array_row/col",
    bool(np.array_equal(coords, p[["array_row", "array_col"]].to_numpy())),
)

# GSE263617 does not distribute scalefactors_json.json; 0.090 aligns pixel_coords_fullres
# onto hires.png (1062x2000) and 0.027 (= 0.3 * 0.090) onto lowres.png (319x600).
# The raw GEO slide image contains two sections (A1 on top, D1 on bottom); crop at y=1113
# (hires) / y=334 (lowres) in the white gap so only the A1_LN section is kept.
from PIL import Image

HIRES_SCALEF = 0.090
LOWRES_SCALEF = 0.027
HIRES_CROP_H = 1113
LOWRES_CROP_H = 334

with Image.open(local_files["hires"]) as im:
    im.crop((0, 0, im.width, HIRES_CROP_H)).save(w.mod2 / "hires.png")
with Image.open(local_files["lowres"]) as im:
    im.crop((0, 0, im.width, LOWRES_CROP_H)).save(w.mod2 / "lowres.png")
w.save_image_info({
    "kind": "10x Visium CytAssist H&E (tissue_hires / tissue_lowres) of Human Lymph Node A1 (cropped to A1)",
    "files": ["hires.png", "lowres.png"],
    "source": f"GEO GSE263617 / {GEO_ACC} (A1_LN)",
    "scalefactors": {
        "tissue_hires_scalef": HIRES_SCALEF,
        "tissue_lowres_scalef": LOWRES_SCALEF,
        "estimated": True,
    },
    "pixel_coords": "modality_3 pixel_coords_hires = [x, y] = [pxl_col, pxl_row] * tissue_hires_scalef",
    "notes": "All 3484 barcodes match GSM8195494_A1LN_tissue_positions.csv (in_tissue == 1). "
             "Cropped from top (0..1113 hires, 0..334 lowres) to remove the second (D1) section on the CytAssist slide. "
             "GSE263617 does not distribute scalefactors_json.json separately; "
             "tissue_hires_scalef=0.090 (lowres=0.027) is empirically fitted to hires.png/lowres.png.",
})

px_full = p[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=float)
w.save_coords(
    spot_ids,
    coords,
    extra={
        "array_row_col": p[["array_row", "array_col"]].to_numpy(dtype=float),
        "pixel_coords_fullres": px_full,
        "pixel_coords_hires": px_full * HIRES_SCALEF,
        "pixel_coords_lowres": px_full * LOWRES_SCALEF,
        "tissue_hires_scalef": HIRES_SCALEF,
        "tissue_lowres_scalef": LOWRES_SCALEF,
    },
)

# Ground-truth labels
labels = C.read_int_list(praga / "GT_labels.txt")
w.check("labels length == spots", len(labels) == len(spot_ids), f"{len(labels)}")
w.check("10 classes (0..9)", len(np.unique(labels)) == 10, f"{sorted(np.unique(labels).tolist())}")
agree = C.neighbor_agreement(coords, labels)
w.check("labels spatially coherent", agree > 0.5, f"kNN agreement {agree:.3f}")

w.save_labels(
    spot_ids,
    labels,
    available=True,
    label_type="ground_truth (manual annotations)",
    source="PRAGA Zenodo 14591305 HLN/GT_labels.txt",
    notes="Matches CRCT paper (3484 spots, 10 classes). Class 9 is a rare population (8 spots).",
)
w.finish(
    paper="CRCT AAAI 2026 - HLN",
    reference="Long et al. 2024 Nat Methods 21:1658 (SpatialGlue, Human Lymph Node A1); GEO GSE263617",
    omics_source="PRAGA Zenodo 14591305 HLN (== SpatialGlue Dataset11_Human_Lymph_Node_A1)",
    image_source=f"GEO GSE263617 / {GEO_ACC}",
    praga_run_params={"n_clusters": 10, "data_type": "10x"},
)
