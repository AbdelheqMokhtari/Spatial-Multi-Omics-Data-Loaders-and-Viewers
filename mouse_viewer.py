import common as C

if __name__ == "__main__":
    raise SystemExit(0 if C.view_dataset("mouse_brain", invert_y=True) else 1)
