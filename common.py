"""Shared helpers for the CRCT (AAAI 2026, doi:10.1609/aaai.v40i9.37646) dataset loaders.

Every loader writes the same layout under ./data/<dataset>/ :

    modality_1_gene_expression/gene_expression.mat   omics matrices (.mat)
    modality_2_images/                               histology image(s) of the tissue + image_info.json
    modality_3_spatial_coords/spatial_coords.mat     spatial coordinates (.mat)
    reference_labels.json / reference_labels.mat     reference labels aligned with spot_ids
    dataset_info.json                                provenance + compatibility checks

Spot order is identical in every file (``spot_ids``).
"""
from __future__ import annotations

import gzip
import json
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from scipy import io as sio
from scipy import sparse

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SOURCES_DIR = DATA_DIR / "_sources"

# ---------------------------------------------------------------------------
# Public sources used by the reference paper (directly or through its references)
# ---------------------------------------------------------------------------
# PRAGA (Huang et al. 2025) benchmark archive: CRCT follows PRAGA's protocol and its
# HLN / Mouse_Brain / Simulation folders contain the labels used for evaluation.
PRAGA_ZENODO_URL = "https://zenodo.org/api/records/14591305/files/Data.zip/content"
PRAGA_DIR = SOURCES_DIR / "praga_zenodo_14591305"
PRAGA_EXTRACTED = PRAGA_DIR / "extracted"

# SpatialGlue (Long et al. 2024) benchmark archive: SPOTS spleen + Stereo-CITE-seq thymus.
SPATIALGLUE_ZENODO_URL = "https://zenodo.org/api/records/10362607/files/Data_SpatialGlue.zip/content"
SPATIALGLUE_DIR = SOURCES_DIR / "spatialglue_zenodo_10362607"
SPATIALGLUE_EXTRACTED = SPATIALGLUE_DIR / "extracted" / "Data_SpatialGlue" / "Data_SpatialGlue"

GEO_DOWNLOAD = "https://www.ncbi.nlm.nih.gov/geo/download/?acc={acc}&format=file&file={file}"


def geo_url(acc: str, filename: str) -> str:
    return GEO_DOWNLOAD.format(acc=acc, file=filename)


# ---------------------------------------------------------------------------
# Download / extraction
# ---------------------------------------------------------------------------
def ensure_file(url: str, dest: Path, min_size: int = 1) -> Path:
    """Download ``url`` to ``dest`` unless it already exists."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size >= min_size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}\n  -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as fh:
            shutil.copyfileobj(resp, fh, length=1 << 20)
    except Exception as exc:  # pragma: no cover - network dependent
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download {url} ({exc}).\nDownload it manually and place it at: {dest}"
        ) from exc
    tmp.rename(dest)
    return dest


def gunzip_to(src: Path, dest: Path) -> Path:
    if not dest.exists():
        with gzip.open(src, "rb") as fi, open(dest, "wb") as fo:
            shutil.copyfileobj(fi, fo)
    return dest


def ensure_praga() -> Path:
    if not (PRAGA_EXTRACTED / "HLN" / "GT_labels.txt").exists():
        zp = ensure_file(PRAGA_ZENODO_URL, PRAGA_DIR / "Data.zip", min_size=100_000_000)
        with zipfile.ZipFile(zp) as z:
            z.extractall(PRAGA_EXTRACTED)
    return PRAGA_EXTRACTED


def ensure_spatialglue() -> Path:
    if not (SPATIALGLUE_EXTRACTED / "Dataset1_Mouse_Spleen1" / "adata_RNA.h5ad").exists():
        zp = ensure_file(SPATIALGLUE_ZENODO_URL, SPATIALGLUE_DIR / "Data_SpatialGlue.zip", min_size=500_000_000)
        with zipfile.ZipFile(zp) as z:
            z.extractall(SPATIALGLUE_DIR / "extracted" / "Data_SpatialGlue")
    return SPATIALGLUE_EXTRACTED


def extract_tar(src: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    marker = dest_dir / f".extracted_{src.name}"
    if not marker.exists():
        with tarfile.open(src, "r:*") as t:
            t.extractall(dest_dir)
        marker.touch()
    return dest_dir


def read_int_list(path: Path) -> np.ndarray:
    return np.array([int(line.strip()) for line in Path(path).read_text().splitlines() if line.strip()], dtype=np.int64)


# Writers

def _as_matrix(x):
    """Keep sparse matrices sparse (CSC, float64 for MATLAB), dense -> float32."""
    if sparse.issparse(x):
        return sparse.csc_matrix(x, dtype=np.float64)
    return np.asarray(x, dtype=np.float32)


def _str_array(values) -> np.ndarray:
    return np.asarray([str(v) for v in values], dtype=object)


class DatasetWriter:
    def __init__(self, name: str):
        self.name = name
        self.out = DATA_DIR / name
        self.mod1 = self.out / "modality_1_gene_expression"
        self.mod2 = self.out / "modality_2_images"
        self.mod3 = self.out / "modality_3_spatial_coords"
        for d in (self.mod1, self.mod2, self.mod3):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
        self.info: dict = {"dataset": name, "checks": {}}

    # -- modality 1 ---------------------------------------------------------
    def save_omics(self, spot_ids, rna, gene_names, extra: dict | None = None):
        """``extra`` maps a prefix (e.g. 'adt', 'atac') to (matrix, feature_names)."""
        payload = {
            "spot_ids": _str_array(spot_ids),
            "gene_expression": _as_matrix(rna),
            "gene_names": _str_array(gene_names),
        }
        mods = {"gene_expression": list(np.shape(rna))}
        for prefix, (mat, names) in (extra or {}).items():
            payload[prefix] = _as_matrix(mat)
            if names is not None:
                payload[f"{prefix}_names"] = _str_array(names)
            mods[prefix] = list(np.shape(mat))
        sio.savemat(self.mod1 / "gene_expression.mat", payload, do_compression=True, long_field_names=True)
        self.info["omics"] = mods
        self.info["n_spots"] = int(len(spot_ids))

    # -- modality 2 ---------------------------------------------------------
    def save_image(self, src: Path, dst_name: str):
        dst = self.mod2 / dst_name
        if Path(src).suffix.lower() == Path(dst_name).suffix.lower():
            shutil.copy2(src, dst)
        else:
            from PIL import Image

            Image.open(src).convert("RGB").save(dst)
        return dst

    def save_image_info(self, info: dict):
        (self.mod2 / "image_info.json").write_text(json.dumps(info, indent=2))
        self.info["image"] = info

    # -- modality 3 ---------------------------------------------------------
    def save_coords(self, spot_ids, spatial_coords, extra: dict | None = None):
        payload = {"spot_ids": _str_array(spot_ids), "spatial_coords": np.asarray(spatial_coords, dtype=np.float64)}
        for k, v in (extra or {}).items():
            payload[k] = np.asarray(v, dtype=np.float64) if not isinstance(v, str) else v
        sio.savemat(self.mod3 / "spatial_coords.mat", payload, do_compression=True, long_field_names=True)

    # -- labels -------------------------------------------------------------
    def save_labels(self, spot_ids, labels, *, available: bool, label_type: str, source: str,
                    class_names: dict | None = None, notes: str = ""):
        spot_ids = [str(s) for s in spot_ids]
        n = len(spot_ids)
        if labels is None:
            labels = np.full(n, -1, dtype=np.int64)
        labels = np.asarray(labels, dtype=np.int64)
        assert labels.shape == (n,), f"labels {labels.shape} != n_spots {n}"
        uniq, cnt = np.unique(labels[labels >= 0], return_counts=True)
        class_counts = {str(int(u)): int(c) for u, c in zip(uniq, cnt)}
        doc = {
            "dataset": self.name,
            "available": bool(available),
            "label_type": label_type,
            "source": source,
            "n_spots": n,
            "n_classes": int(len(uniq)),
            "class_counts": class_counts,
            "class_names": class_names or {},
            "missing_value": -1,
            "notes": notes,
            "spot_ids": spot_ids,
            "labels": labels.tolist(),
        }
        (self.out / "reference_labels.json").write_text(json.dumps(doc, indent=1))
        sio.savemat(
            self.out / "reference_labels.mat",
            {
                "spot_ids": _str_array(spot_ids),
                "labels": labels.reshape(-1, 1),
                "available": np.array([[int(available)]]),
                "label_type": label_type,
                "source": source,
                "n_classes": np.array([[len(uniq)]]),
            },
            do_compression=True,
        )
        self.info["labels"] = {k: doc[k] for k in ("available", "label_type", "source", "n_classes", "class_counts", "notes")}

    # -- provenance ---------------------------------------------------------
    def check(self, name: str, ok: bool, detail: str = ""):
        self.info["checks"][name] = {"ok": bool(ok), "detail": detail}
        print(f"  [{'OK' if ok else 'MISMATCH'}] {name} {detail}")

    def finish(self, **meta):
        self.info.update(meta)
        (self.out / "dataset_info.json").write_text(json.dumps(self.info, indent=2, default=str))
        bad = [k for k, v in self.info["checks"].items() if not v["ok"]]
        print(f"Saved {self.name} -> {self.out}  ({'all checks OK' if not bad else 'MISMATCHES: ' + ', '.join(bad)})")


def visium_positions(path: Path):
    """Read 10x tissue_positions(.csv|_list.csv) -> DataFrame indexed by barcode."""
    import pandas as pd

    path = Path(path)
    first = path.read_text(errors="ignore").splitlines()[0]
    has_header = "barcode" in first.lower()
    df = pd.read_csv(path, header=0 if has_header else None)
    df.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"]
    df["barcode"] = df["barcode"].astype(str)
    return df.set_index("barcode")


def neighbor_agreement(coords, labels, k: int = 4) -> float:
    """Fraction of spatial k-NN pairs sharing a label (sanity check for label/spot alignment)."""
    from sklearn.neighbors import NearestNeighbors

    labels = np.asarray(labels)
    idx = NearestNeighbors(n_neighbors=k + 1).fit(coords).kneighbors(coords, return_distance=False)
    return float((labels[idx[:, 1:]] == labels[:, None]).mean())


# ---------------------------------------------------------------------------
# Shared viewer / verification
# ---------------------------------------------------------------------------
def view_dataset(name: str, invert_y: bool = False) -> bool:
    """Inspect all 3 modalities + reference_labels for ``./data/<name>`` and save ``overview.png``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    base = DATA_DIR / name
    if not base.exists():
        raise FileNotFoundError(f"Dataset directory not found: {base}")

    m1 = sio.loadmat(base / "modality_1_gene_expression/gene_expression.mat", squeeze_me=True)
    m3 = sio.loadmat(base / "modality_3_spatial_coords/spatial_coords.mat", squeeze_me=True)
    lbl_mat = sio.loadmat(base / "reference_labels.mat", squeeze_me=True)
    lbl_json = json.loads((base / "reference_labels.json").read_text())
    info = json.loads((base / "dataset_info.json").read_text())

    s1 = [str(x) for x in np.atleast_1d(m1["spot_ids"])]
    s3 = [str(x) for x in np.atleast_1d(m3["spot_ids"])]
    sl_mat = [str(x) for x in np.atleast_1d(lbl_mat["spot_ids"])]
    sl_json = [str(x) for x in lbl_json["spot_ids"]]
    aligned = (s1 == s3 == sl_mat == sl_json)

    gex = m1["gene_expression"]
    gex_dense = gex.toarray() if sparse.issparse(gex) else np.asarray(gex)
    sparsity = float(np.mean(gex_dense == 0))
    coords = np.asarray(m3["spatial_coords"], dtype=np.float64)
    labels = np.asarray(lbl_json["labels"], dtype=np.int64)
    labels_mat = np.asarray(lbl_mat["labels"], dtype=np.int64).ravel()
    labels_ok = aligned and np.array_equal(labels, labels_mat) and len(labels) == gex_dense.shape[0]

    extra_mods = [
        k for k in m1
        if not k.startswith("__") and k not in {"gene_expression", "spot_ids", "gene_names"} and not k.endswith("_names")
    ]
    print(f"=== {name} ===")
    print(f"  Spots: {len(s1)} | Modality 1 RNA: {gex_dense.shape} (sparsity {sparsity:.2%}) | Extra: {extra_mods}")
    print(f"  Modality 3 coords: {coords.shape} | X=[{coords[:,0].min():.1f}, {coords[:,0].max():.1f}] Y=[{coords[:,1].min():.1f}, {coords[:,1].max():.1f}]")
    print(f"  Labels: available={lbl_json['available']} | type={lbl_json['label_type']} | classes={lbl_json['n_classes']} | counts={lbl_json['class_counts']}")
    print(f"  Spot & label alignment (.mat == .json == mod1 == mod3): {'OK' if labels_ok else 'MISMATCH'}")

    img_info = json.loads((base / "modality_2_images/image_info.json").read_text())
    img_files = sorted((base / "modality_2_images").glob("*.png"))
    print(f"  Modality 2 images ({img_info.get('kind')}): {[p.name for p in img_files]}")

    # Plot overview
    n_panels = 2 if img_files else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]

    if lbl_json["available"]:
        c_vals = labels
        cmap = "tab20" if lbl_json["n_classes"] > 10 else "tab10"
        title_0 = f"{name}: Reference Labels ({lbl_json['n_classes']} classes)"
    else:
        c_vals = np.log1p(gex_dense.sum(axis=1))
        cmap = "viridis"
        title_0 = f"{name}: log1p(RNA counts) (no GT labels)"

    axes[0].scatter(coords[:, 0], coords[:, 1], c=c_vals, s=8, cmap=cmap)
    if invert_y:
        axes[0].invert_yaxis()
    axes[0].set_title(title_0)
    axes[0].set_aspect("equal")

    if img_files:
        img_pick = next((p for p in img_files if "hires" in p.name), img_files[0])
        with Image.open(img_pick) as im:
            arr = np.asarray(im)
        axes[1].imshow(arr)
        if "pixel_coords_hires" in m3:
            px = np.asarray(m3["pixel_coords_hires"], dtype=np.float64)
            axes[1].scatter(px[:, 0], px[:, 1], c=c_vals, s=5, alpha=0.75, cmap=cmap)
            axes[1].set_title(f"{img_pick.name} + aligned spots")
        else:
            axes[1].set_title(f"{img_pick.name}")
        axes[1].axis("off")

    plt.tight_layout()
    out_plot = base / "overview.png"
    plt.savefig(out_plot, dpi=150)
    plt.close(fig)
    print(f"  Saved overview: {out_plot}")

    bad_checks = [k for k, v in info.get("checks", {}).items() if not v.get("ok")]
    if bad_checks:
        print(f"  Loader notes / failed checks: {bad_checks}")
    return labels_ok

