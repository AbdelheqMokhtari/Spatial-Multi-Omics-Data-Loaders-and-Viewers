from pathlib import Path
import subprocess
import sys
import time

project_root = Path(__file__).resolve().parent

# Dataset names matching your loaders and data directories
datasets = [
    ("hln", ["./data/hln", "./data/hln_visium"]),
    ("mouse", ["./data/mouse_brain_anterior", "./data/mouse"]),
    ("spots", ["./data/spots_spleen_rep1", "./data/spots"]),
    ("stereo", ["./data/stereo_cite_seq", "./data/stereo"]),
    ("spatioalglue_sim", ["./data/spatialglue_sim", "./data/spatioalglue_sim"]),
]


def resolve_viewer_script(root: Path, name: str) -> Path | None:
    # Support both <name>_viewer.py and view_<name>.py (plus spatialglue_sim alias)
    candidates = [
        root / f"{name}_viewer.py",
        root / f"view_{name}.py",
    ]
    if name == "spatioalglue_sim":
        candidates.extend([
            root / "spatialglue_sim_viewer.py",
            root / "view_spatialglue_sim.py",
        ])

    for path in candidates:
        if path.exists():
            return path
    return None


def find_existing_data_dir(root: Path, rel_candidates: list[str]) -> Path | None:
    for rel in rel_candidates:
        p = root / rel
        if p.exists():
            return p
    return None


def main() -> int:
    results: list[tuple[str, str, float, str]] = []

    for name, dir_candidates in datasets:
        script_path = resolve_viewer_script(project_root, name)
        data_dir = find_existing_data_dir(project_root, dir_candidates)
        print("=" * 68)

        if script_path is None:
            print(f"[SKIP] No viewer script found for '{name}' in {project_root}")
            results.append((name, "MISSING_SCRIPT", 0.0, "-"))
            continue

        print(f"[RUN ] {script_path.name} (data dir: {data_dir if data_dir else 'not found yet'})")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=project_root,
            text=True,
        )
        elapsed = time.perf_counter() - t0

        pngs = sorted(data_dir.rglob("*.png")) if data_dir and data_dir.exists() else []
        preview_info = ", ".join(p.name for p in pngs[:3]) if pngs else "no .png"

        if proc.returncode == 0:
            status = "OK"
        else:
            status = f"FAILED (code {proc.returncode})"

        print(f"[DONE] {script_path.name} -> {status} ({elapsed:.1f}s) | Plots: {preview_info}")
        results.append((name, status, elapsed, preview_info))

    print("\n" + "=" * 68)
    print("VIEWER SUMMARY")
    print("=" * 68)
    for name, status, elapsed, preview_info in results:
        print(f"  {name:<18} | {status:<18} | {elapsed:>6.1f}s | {preview_info}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())