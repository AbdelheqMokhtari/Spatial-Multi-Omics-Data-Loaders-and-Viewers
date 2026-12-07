from pathlib import Path
import subprocess
import sys
import time

project_root = Path(__file__).resolve().parent

# Ordered list matching your project root filenames: <name>_loader.py
dataset_names = [
    "hln",
    "mouse",
    "spots",
    "stereo",
    "spatioalglue_sim",
]


def resolve_loader_script(root: Path, name: str) -> Path | None:
    primary = root / f"{name}_loader.py"
    if primary.exists():
        return primary

    # Handle common spelling variant just in case
    if name == "spatioalglue_sim":
        alt = root / "spatialglue_sim_loader.py"
        if alt.exists():
            return alt

    return None


def main() -> int:
    results: list[tuple[str, str, float]] = []

    for name in dataset_names:
        script_path = resolve_loader_script(project_root, name)
        print("=" * 64)
        if script_path is None:
            print(f"[SKIP] No loader found for '{name}' (expected {name}_loader.py in {project_root})")
            results.append((name, "MISSING", 0.0))
            continue

        print(f"[RUN ] {script_path.name}")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=project_root,
            text=True,
        )
        elapsed = time.perf_counter() - t0
        status = "OK" if proc.returncode == 0 else f"FAILED (code {proc.returncode})"
        print(f"[DONE] {script_path.name} -> {status} ({elapsed:.1f}s)")
        results.append((name, status, elapsed))

    print("\n" + "=" * 64)
    print("SUMMARY")
    print("=" * 64)
    for name, status, elapsed in results:
        print(f"  {name:<18} | {status:<20} | {elapsed:>6.1f}s")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())