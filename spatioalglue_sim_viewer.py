import common as C

if __name__ == "__main__":
    raise SystemExit(0 if C.view_dataset("simulation", invert_y=False) else 1)
