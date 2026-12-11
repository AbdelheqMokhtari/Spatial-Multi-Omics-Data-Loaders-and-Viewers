import common as C

if __name__ == "__main__":
    raise SystemExit(0 if C.view_dataset("stereo_cite_seq_thymus", invert_y=True) else 1)
