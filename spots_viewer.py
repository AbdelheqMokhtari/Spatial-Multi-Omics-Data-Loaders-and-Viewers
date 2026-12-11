import common as C

if __name__ == "__main__":
    raise SystemExit(0 if C.view_dataset("spots_spleen", invert_y=True) else 1)
