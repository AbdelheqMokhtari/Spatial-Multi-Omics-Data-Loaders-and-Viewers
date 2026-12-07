from pathlib import Path
import json
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
import numpy as np
import pandas as pd
from PIL import Image
from scipy import io as sio, sparse

out_dir = Path("./data/stereo_cite_seq")
mod1_dir = out_dir / "modality_1_gene_expression"
mod2_dir = out_dir / "modality_2_images"
mod3_dir = out_dir / "modality_3_spatial_coords"
raw_dir = out_dir / "_raw"

for d in (mod1_dir, mod2_dir, mod3_dir, raw_dir):
    d.mkdir(parents=True, exist_ok=True)

AUTO_DOWNLOAD = True
ZENODO_RECORD_ID = "10362607"
TARGET_FILENAME = "Data_SpatialGlue.zip"
FALLBACK_URL = f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files/{TARGET_FILENAME}?download=1"


def resolve_zenodo_download_url(record_id: str, filename: str) -> str:
    api_url = f"https://zenodo.org/api/records/{record_id}"
    try:
        req = urllib.request.Request(
            api_url,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
                "Accept": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for entry in data.get("files", []):
            if entry.get("key") == filename:
                links = entry.get("links", {})
                if "content" in links:
                    return links["content"]
                if "self" in links:
                    return links["self"]
    except Exception as exc:
        print(f"Zenodo API lookup note ({exc}); falling back to direct record URL.")
    return FALLBACK_URL


def download_archive(dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"Using cached archive: {dest}")
        return dest

    url = resolve_zenodo_download_url(ZENODO_RECORD_ID, TARGET_FILENAME)
    print(f"Downloading from: {url}")

    # Try urllib with browser-like headers first
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                "Referer": f"https://zenodo.org/records/{ZENODO_RECORD_ID}",
                "Accept": "*/*",
            },
        )
        with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as out_f:
            shutil.copyfileobj(resp, out_f)
        print(f"Saved archive to {dest} ({dest.stat().st_size / (1024**2):.1f} MB)")
        return dest
    except Exception as exc:
        print(f"urllib download hit {exc}; trying curl fallback...")

    # Fallback to curl if installed
    curl_bin = shutil.which("curl")
    if curl_bin:
        cmd = [
            curl_bin,
            "-fSL",
            "-A",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
            "-e",
            f"https://zenodo.org/records/{ZENODO_RECORD_ID}",
            "-o",
            str(dest),
            url,
        ]
        res = subprocess.run(cmd, check=False)
        if res.returncode == 0 and dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"Saved archive via curl to {dest} ({dest.stat().st_size / (1024**2):.1f} MB)")
            return dest
        if dest.exists() and dest.stat().st_size < 10_000:
            dest.unlink(missing_ok=True)

    raise RuntimeError(
        f"Could not download {TARGET_FILENAME} automatically (HTTP 403/blocked).\n"
        f"Open https://zenodo.org/records/{ZENODO_RECORD_ID} in your browser, download {TARGET_FILENAME},\n"
        f"and move it to: {dest.resolve()} — then re-run this script."
    )


def extract_all(folder: Path) -> Path:
    extract_root = folder / "extracted"
    extract_root.mkdir(exist_ok=True)

    for zf in folder.glob("*.zip"):
        target = extract_root / zf.stem
        if not target.exists():
            print(f"Extracting {zf.name}...")
            with zipfile.ZipFile(zf, "r") as z:
                z.extractall(target)

    for tf in list(folder.glob("*.tar.gz")) + list(folder.glob("*.tgz")) + list(folder.glob("*.tar")):
        target = extract_root / tf.name.split(".")[0]
        if not target.exists():
            print(f"Extracting {tf.name}...")
            with tarfile.open(tf, "r:*") as t:
                t.extractall(target)

    return extract_root


def to_dense_f32(mat) -> np.ndarray:
    if sparse.issparse(mat):
        return mat.toarray().astype(np.float32)
    return np.asarray(mat, dtype=np.float32)


def pick_stereo_file(search_root: Path) -> Path:
    all_files = [p for p in search_root.rglob("*") if p.is_file()]
    keywords = ("stereo", "thymus", "cite", "scs")

    h5ad_files = [p for p in all_files if p.suffix.lower() == ".h5ad"]
    if h5ad_files:
        for p in h5ad_files:
            if any(k in str(p).lower() for k in keywords):
                return p
        return h5ad_files[0]

    h5_files = [p for p in all_files if p.suffix.lower() == ".h5"]
    if h5_files:
        for p in h5_files:
            if any(k in str(p).lower() for k in keywords):
                return p
        return h5_files[0]

    tables = [
        p for p in all_files
        if any(p.name.lower().endswith(ext) for ext in (".csv", ".csv.gz", ".tsv", ".tsv.gz"))
        and not any(k in p.name.lower() for k in ("coord", "pos", "meta", "obs", "var"))
    ]
    if tables:
        for p in tables:
            if any(k in str(p).lower() for k in keywords):
                return p
        return tables[0]

    preview = [str(p.relative_to(search_root)) for p in all_files[:30]]
    raise FileNotFoundError(
        f"No expression file (.h5ad, .h5, or count table) found under {search_root}. "
        f"Extracted files ({len(all_files)} total, first 30): {preview}"
    )


def load_dataset(data_file: Path):
    if data_file.suffix.lower() == ".h5ad":
        import anndata as ad
        adata = ad.read_h5ad(data_file)
        adata.var_names_make_unique()
        X = adata.X.tocsr() if sparse.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
        spot_ids = adata.obs_names.astype(str).to_numpy()
        gene_names = adata.var_names.astype(str).to_numpy()

        coords = None
        for key in ("spatial", "X_spatial", "spatial_coords", "coords"):
            if key in adata.obsm:
                arr = np.asarray(adata.obsm[key], dtype=np.float64)
                if arr.ndim == 2 and arr.shape[0] == len(spot_ids) and arr.shape[1] >= 2:
                    coords = arr[:, :2]
                    break

        extras = {}
        for key in adata.obsm.keys():
            if any(tag in key.lower() for tag in ("adt", "atac", "protein", "rna")):
                extras[key] = to_dense_f32(adata.obsm[key])

        return X, spot_ids, gene_names, coords, extras

    if data_file.suffix.lower() == ".h5":
        import scanpy as sc
        adata = sc.read_10x_h5(data_file)
        adata.var_names_make_unique()
        X = adata.X.tocsr() if sparse.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
        return X, adata.obs_names.astype(str).to_numpy(), adata.var_names.astype(str).to_numpy(), None, {}

    sep = "\t" if ".tsv" in data_file.name.lower() else ","
    df = pd.read_csv(data_file, sep=sep, index_col=0)
    if df.shape[0] > df.shape[1] and df.shape[1] < 20000:
        mat = df.T
    else:
        mat = df
    X = sparse.csr_matrix(mat.to_numpy(dtype=np.float32))
    return X, mat.index.astype(str).to_numpy(), mat.columns.astype(str).to_numpy(), None, {}


def resolve_coords(search_root: Path, n_spots: int, embedded_coords) -> np.ndarray:
    if embedded_coords is not None and len(embedded_coords) == n_spots:
        return embedded_coords

    for p in search_root.rglob("*"):
        if p.is_file() and any(k in p.name.lower() for k in ("coord", "spatial", "position", "meta")):
            if any(p.name.lower().endswith(ext) for ext in (".csv", ".csv.gz", ".tsv", ".tsv.gz", ".txt")):
                sep = "\t" if ".tsv" in p.name.lower() else ","
                try:
                    df = pd.read_csv(p, sep=sep)
                except Exception:
                    continue
                num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                if len(num_cols) >= 2 and len(df) == n_spots:
                    x_col = next((c for c in num_cols if c.lower() in {"x", "px_x", "coord_x", "spatial_x"}), num_cols[0])
                    y_col = next((c for c in num_cols if c.lower() in {"y", "px_y", "coord_y", "spatial_y"}), num_cols[1])
                    return df[[x_col, y_col]].to_numpy(dtype=np.float64)

    side = int(np.ceil(np.sqrt(n_spots)))
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    return np.column_stack([gx.ravel()[:n_spots], gy.ravel()[:n_spots]]).astype(np.float64)


if AUTO_DOWNLOAD:
    download_archive(raw_dir / TARGET_FILENAME)

search_root = extract_all(raw_dir)
chosen_file = pick_stereo_file(search_root)
print(f"Loading dataset file: {chosen_file}")

X_gex, spot_ids, gene_names, embedded_coords, extras = load_dataset(chosen_file)
coords = resolve_coords(search_root, len(spot_ids), embedded_coords)

m1_payload = {
    "gene_expression": X_gex,
    "spot_ids": spot_ids,
    "gene_names": gene_names,
}
for k, arr in extras.items():
    safe_k = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in k)
    m1_payload[safe_k] = arr

sio.savemat(mod1_dir / "gene_expression.mat", m1_payload, do_compression=True)

saved_imgs = []
for img_path in (
    list(search_root.rglob("*.png"))
    + list(search_root.rglob("*.jpg"))
    + list(search_root.rglob("*.jpeg"))
    + list(search_root.rglob("*.tif"))
    + list(search_root.rglob("*.tiff"))
):
    try:
        with Image.open(img_path) as im:
            arr = np.asarray(im)
            if arr.ndim >= 2:
                if arr.dtype != np.uint8:
                    max_val = float(arr.max()) if arr.size > 0 else 1.0
                    arr = (
                        (arr / max_val * 255.0).clip(0, 255).astype(np.uint8)
                        if max_val > 1.0
                        else (arr * 255.0).clip(0, 255).astype(np.uint8)
                    )
                dst = mod2_dir / f"{img_path.stem}.png"
                Image.fromarray(arr).save(dst)
                saved_imgs.append(dst.name)
    except Exception:
        continue

m3_payload = {"spatial_coords": coords, "spot_ids": spot_ids}
for sf_file in search_root.rglob("*scalefactor*.json"):
    try:
        sf = json.loads(sf_file.read_text())
        for k, v in sf.items():
            safe_k = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(k))
            m3_payload[safe_k] = v
    except Exception:
        continue

sio.savemat(mod3_dir / "spatial_coords.mat", m3_payload, do_compression=True)
print(f"Done! {len(spot_ids)} units x {len(gene_names)} features | Extra keys: {list(extras.keys())} | Images: {saved_imgs}")