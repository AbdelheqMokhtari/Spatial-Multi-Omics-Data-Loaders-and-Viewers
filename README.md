# Spatial Multi-Omics Data Loaders and Viewers

This repository provides standardized loaders and viewers for spatial multi-omics datasets (`hln`, `mouse`, `spots`, `stereo`, and `spatioalglue_sim`). Each dataset is converted into a uniform three-modality folder structure so downstream clustering, representation learning, and visualization pipelines can read all datasets through a consistent interface.

## Folder Structure

Each dataset writes its processed files under `./data/<dataset_folder>/`:

- `modality_1_gene_expression/gene_expression.mat`: Expression matrix (`gene_expression`), spot IDs, feature/gene names, and optional extra modalities or ground-truth labels.
- `modality_2_images/`: Tissue images (`hires.png`, `lowres.png`) or rendered spatial reference maps (`.png`).
- `modality_3_spatial_coords/spatial_coords.mat`: 2D spatial coordinates (`spatial_coords`), spot IDs, image scale factors (when available), and ground-truth labels (when available).
- `_raw/`: Downloaded archives, raw files, or extracted folders.

## Scripts in the Root Folder

- Individual loaders: `hln_loader.py`, `mouse_loader.py`, `spots_loader.py`, `stereo_loader.py`, and `spatioalglue_sim_loader.py`
- Individual viewers: `hln_viewer.py`, `mouse_viewer.py`, `spots_viewer.py`, `stereo_viewer.py`, and `spatioalglue_sim_viewer.py`
- Batch runners: `loader.py` (runs all loaders) and `viewer.py` (runs all viewers)

## How to Use

### 1. Install Dependencies

Install the required Python packages in your environment:

```bash
pip install numpy pandas scipy pillow matplotlib anndata scanpy squidpy
```

### 2. Run a Single Loader

Run any dataset loader directly from the project root:

```bash
python hln_loader.py
python mouse_loader.py
python spots_loader.py
python stereo_loader.py
python spatioalglue_sim_loader.py
```

Notes for specific datasets:

- `stereo_loader.py`: If automated download from Zenodo is blocked on your network, download the dataset archive manually, place it in `./data/stereo_cite_seq/_raw` (or its `extracted/` folder), and run the script again.
- `spatioalglue_sim_loader.py`: If a local `.h5ad` or `.npz` file is placed in `./data/spatialglue_sim/_raw`, it loads that file; otherwise it generates a 1,296-spot (36 x 36) three-modality simulation dataset (`rna`, `adt`, `atac`) with ground-truth domain labels.

### 3. Run All Loaders at Once

Run all dataset loaders in sequence and print a status and timing summary:

```bash
python loader.py
```

### 4. View and Verify Processed Data

Run an individual viewer script to inspect matrix dimensions, sparsity, coordinate ranges, and generate overview figures:

```bash
python mouse_viewer.py
```

Or run all viewers together:

```bash
python viewer.py
```

## Dataset Summary and Statistics

The table below summarizes the processed outputs verified by `viewer.py`:

| Dataset | Output Folder | Spots | Primary Matrix Shape | Sparsity | Additional Modalities / Images |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **HLN** (`hln`) | `./data/hln` (or `./data/hln_visium`) | 4,035 | `(4035, 36601)` | 83.94% | `hires.png` `(2000, 1921, 3)`, `lowres.png` `(600, 576, 3)`, spatial scale factors |
| **Mouse Brain** (`mouse`) | `./data/mouse_brain_anterior` | 2,695 | `(2695, 32285)` | 81.78% | `hires.png`, `lowres.png`, spatial scale factors |
| **SPOTS** (`spots`) | `./data/spots_spleen_rep1` | 2,653 | `(2653, 32285)` | 89.61% | `tissue_hires_image.png`, `tissue_lowres_image.png`, spatial scale factors |
| **Stereo-CITE-seq** (`stereo`) | `./data/stereo_cite_seq` | 1,296 | `(1296, 100)` | 34.32% | 2D spatial coordinates `(1296, 2)` |
| **SpatialGlue Simulation** (`spatioalglue_sim`) | `./data/spatialglue_sim` | 1,296 | `(1296, 500)` | 62.39% | `rna` `(1296, 500)` (62.39% zeros), `adt` `(1296, 50)` (25.90% zeros), `atac` `(1296, 400)` (66.68% zeros), 5 ground-truth classes (`{1: 140, 2: 289, 3: 289, 4: 289, 5: 289}`), `spatial_ground_truth_map.png` |



## Dataset References

1. **Human Lymph Node (`hln`)**: 10x Genomics Visium Spatial Gene Expression dataset of human lymph node tissue (`V1_Human_Lymph_Node`), accessed via Scanpy / Squidpy spatial datasets.
2. **Mouse Brain Anterior (`mouse`)**: 10x Genomics Visium Spatial Gene Expression dataset of sagittal mouse brain anterior tissue (`V1_Mouse_Brain_Sagittal_Anterior`), accessed via Scanpy / Squidpy spatial datasets.
3. **SPOTS (`spots`)**: Ben-Chetrit, N., Niu, X., Swett, A. D., Sotelo, J., Jiao, M. S., Stewart, C. M., Potenski, C., Mielinis, P., Roelli, P., Stoeckius, M., & Landau, D. A. (2023). *Integration of whole transcriptome spatial profiling with protein markers*. Nature Biotechnology, 41, 788–793. GEO Accession: `GSE198353`.
4. **Stereo-CITE-seq (`stereo`)**: Liao, S., et al. / BGI STOmicsDB Stereo-CITE-seq dataset (Mouse Thymus / multi-omics spatial profiling), STOmicsDB Accession: `STT0000094`, and preprocessed SpatialGlue benchmark archive on Zenodo (Record `10362607`).
5. **SpatialGlue Simulation (`spatioalglue_sim`)**: Long, Y., Ang, K. S., Sethi, R., Liao, S., Heng, Y., van Olst, L., Ye, S., Zhong, C., Xu, H., Zhang, D., Kwok, I., Husna, N., Jian, M., Ng, L. G., Chen, A., Gate, D., Fan, R., Xu, X., & Chen, J. (2024). *Deciphering spatial domains from spatial multi-omics with SpatialGlue*. Nature Methods, 21, 1658–1667. Zenodo Record: `10362607`.