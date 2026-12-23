"""Load a TIFF z-stack with explicit Z positions and write an inventory."""
import argparse, csv, json
from pathlib import Path
import numpy as np
import tifffile
from skimage.io import imread

def load_stack(folder: str, z_csv: str | None = None):
    """Return (stack, z_metres or None, names). z_csv rows: filename,z_um (one per page set)."""
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".tif", ".tiff", ".png"))
    if not files:
        raise FileNotFoundError(f"No TIFF or PNG files in {folder}")
    z = None
    if z_csv:  # order comes from metadata, never from filenames
        with open(z_csv) as f:
            zmap = {r["filename"]: float(r["z_um"]) * 1e-6 for r in csv.DictReader(f)}
        missing = sorted(set(zmap) ^ {p.name for p in files})
        if missing:
            raise ValueError(f"Files and Z table disagree: {missing[:5]}")
        files.sort(key=lambda p: zmap[p.name])
        z = np.array([zmap[p.name] for p in files])
        if len(np.unique(z)) != len(z):
            raise ValueError("Duplicate Z positions")
    images = [imread(p) if p.suffix.lower() == ".png" else tifffile.imread(p) for p in files]
    if len(images) == 1 and images[0].ndim == 3:
        if z is not None:
            raise ValueError("Multi-page TIFF with a per-file Z table is not supported yet")
        stack = images[0]
    else:
        if len({(i.shape, i.dtype) for i in images}) != 1 or images[0].ndim != 2:
            raise ValueError("Images must be 2-D with identical shape and dtype")
        stack = np.stack(images)
    return stack, z, [p.name for p in files]

def inventory(stack, z, names, wavelength=None, pixel=None) -> dict:
    known = {"z_positions_m": None if z is None else z.tolist(),
             "wavelength_m": wavelength, "pixel_size_m": pixel}
    warn = []
    if z is None:
        warn.append("No Z table: page/file order is unverified")
    elif not np.allclose(np.diff(z), np.diff(z).mean(), rtol=1e-3):
        warn.append("Z spacing is non-uniform")
    if np.issubdtype(stack.dtype, np.integer) and (stack == np.iinfo(stack.dtype).max).any():
        warn.append("Saturated pixels present")
    return {"n_images": len(stack), "shape": list(stack.shape[1:]), "dtype": str(stack.dtype),
            "intensity_range": [float(stack.min()), float(stack.max())], "files": names, **known,
            "missing": [k for k, v in known.items() if v is None], "warnings": warn}

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder"); a.add_argument("--z-csv")
    a.add_argument("--wavelength", type=float); a.add_argument("--pixel-size", type=float)
    a.add_argument("--out", default="inventory.json")
    n = a.parse_args()
    report = inventory(*load_stack(n.folder, n.z_csv), n.wavelength, n.pixel_size)
    Path(n.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ("files", "z_positions_m")}, indent=2))
