# CRCT Spatial Multi-Omics Datasets, Loaders, and Viewers

Standardized dataset loaders and viewers reproducing the exact five benchmark datasets evaluated in:

> **Learning to Cluster Rare Cell Types: Implicit Semantic Data Augmentation for Spatial Multi-modal Omics Analysis (CRCT)**, AAAI 2026, Vol. 40, No. 9, pp. 7105–7113 ([doi:10.1609/aaai.v40i9.37646](https://doi.org/10.1609/aaai.v40i9.37646)).

Where the CRCT paper follows the preprocessing and evaluation protocol of **PRAGA** (Huang et al., AAAI 2025; [Zenodo 14591305](https://zenodo.org/records/14591305)) and **SpatialGlue** (Long et al., *Nature Methods* 2024; [Zenodo 10362607](https://zenodo.org/records/10362607)), the loaders pull the exact omics matrices, reference labels, and matching tissue histology images from those repositories and GEO.

The earlier mismatched datasets are archived in `./data_reference/`.

## Output Folder Structure

Every loader writes the same layout under `./data/<dataset>/`:

- `modality_1_gene_expression/gene_expression.mat`: `spot_ids`, `gene_expression` (RNA), `gene_names`, plus dataset-specific extra modalities (`adt`, `adt_names`, `atac`, `atac_names`, `atac_lsi`).
- `modality_2_images/`: Tissue histology image(s) (`hires.png`, `lowres.png`) or a clearly labeled rendered map when no histology exists, plus `image_info.json`.
- `modality_3_spatial_coords/spatial_coords.mat`: `spot_ids`, `spatial_coords` (matching SpatialGlue/PRAGA), plus `pixel_coords_fullres` / `pixel_coords_hires` / `pixel_coords_lowres` and scale factors when available.
- `reference_labels.json` & `reference_labels.mat`: Reference labels aligned 1:1 with `spot_ids` (`-1` when unavailable), `available`, `label_type`, `source`, `n_classes`, and `class_counts`.
- `dataset_info.json`: Full provenance and automated compatibility checks.

## Dataset Summary

| Dataset | Output Folder | Spots (Paper) | Modalities | Histology (`modality_2_images`) | Reference Labels |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **HLN** (`hln_loader.py`) | `./data/hln` | 3,484 (`3484`) | RNA `(3484, 18085)` + ADT `(3484, 31)` | Real 10x Visium CytAssist H&E (`GEO GSE263617 / GSM8195494`) | 10 classes (`0..9`, manual annotations from PRAGA `HLN/GT_labels.txt`) |
| **MB** (`mouse_loader.py`) | `./data/mouse_brain` | 9,196 (`9196`) | RNA `(9196, 22914)` + ATAC `(9196, 121068)` + `atac_lsi` | Real DBiT-seq brightfield tissue image (`GEO GSE205055 / GSM6753043`) | 14 reference clusters (`MB_cluster.txt` == `ATAC_clusters` of Zhang et al., ARI=1.0; no manual annotation exists) |
| **SPOTS** (`spots_loader.py`) | `./data/spots_spleen` | 2,568 (`2568`) | RNA `(2568, 32285)` + ADT `(2568, 21)` | Real 10x Visium H&E (`GEO GSE198353` spleen replicate 1) | Unavailable (`available=false`, all `-1`) |
| **Stereo-CITE-seq** (`stereo_loader.py`) | `./data/stereo_cite_seq_thymus` | 4,697 (`4697`) | RNA `(4697, 23622)` + ADT `(4697, 51)` | **Not publicly available** (rendered spatial map saved as `rendered_spatial_map_NOT_histology.png`; raw data at CNGB `CNP0004285`) | Unavailable (`available=false`, all `-1`) |
| **Simulation** (`spatioalglue_sim_loader.py`) | `./data/simulation` | 1,296 (`1296`) | RNA `(1296, 1000)` + ADT `(1296, 100)` + ATAC `(1296, 1000)` | Synthetic data — no tissue (`ground_truth_map_NOT_histology.png`) | 5 classes (`1..5`, from PRAGA `Simulation/GT.txt` re-indexed by integer `spot_id`) |

## Usage

```bash
# Run all loaders
python loader.py

# Run all viewers & verify alignment across all modalities and labels
python viewer.py
```

Or run individual scripts (`hln_loader.py`, `mouse_loader.py`, `spots_loader.py`, `stereo_loader.py`, `spatioalglue_sim_loader.py`, and their `*_viewer.py` counterparts). Shared utilities live in `common.py`.
