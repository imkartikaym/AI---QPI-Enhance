"""Synthetic data, preprocessing, TIE, TV and metrics."""
import json, logging, time
from pathlib import Path
import numpy as np
from scipy import ndimage
from skimage import filters, measure, registration, restoration, metrics as skm
from src.reconstruction.phase_solver import axial_derivative, solve_tie

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/default.json").read_text())
log = logging.getLogger("qpi")

def synth(seed, z=(-2e-6, 0, 2e-6), noise=0.002, n=128, cfg=CFG):
    """Random smooth pure-phase ellipses and their angular-spectrum z-stack."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:n, :n]
    phi = np.zeros((n, n))
    for _ in range(rng.integers(2, 6)):
        cx, cy = rng.uniform(.25*n, .75*n, 2); a, b = rng.uniform(5, 18, 2)
        phi += rng.uniform(.2, .7) / (1 + np.exp(8*(np.hypot((x-cx)/a, (y-cy)/b) - 1)))
    f = np.fft.fftfreq(n, cfg["pixel_m"]); f2 = f[None]**2 + f[:, None]**2
    u = np.fft.fft2(np.exp(1j*phi))
    s = np.stack([np.abs(np.fft.ifft2(u*np.exp(-1j*np.pi*cfg["wavelength_m"]*d*f2)))**2 for d in z])
    return s + rng.normal(0, noise, s.shape), np.array(z), phi

def mad_noise(img):
    d = np.diff(img, axis=1)
    return float(np.median(np.abs(d - np.median(d))) / 0.6745 / np.sqrt(2))

def preprocess(stack, focus, register=True, illumination=True):
    s = stack.astype(float).copy(); shifts = []
    for i in range(len(s)):
        sh = np.zeros(2)
        if register and i != focus:
            sh = registration.phase_cross_correlation(s[focus], s[i], upsample_factor=10)[0]
            s[i] = ndimage.shift(s[i], sh, mode="reflect")
        shifts.append(sh.tolist())
    if illumination:  # one shared field, so dI/dz ratios are preserved
        bg = filters.gaussian(s.mean(0), sigma=max(s.shape[1:])/4, preserve_range=True)
        s *= bg.mean() / np.maximum(bg, 1e-6*bg.mean())
    m = s[focus].mean()
    if m <= 0: raise ValueError("Focus image has non-positive mean intensity")
    return s / m, shifts

def evaluate(phi, ref):
    """Offset-free comparison: TIE cannot determine the constant phase term."""
    a, b = phi - phi.mean(), ref - ref.mean(); r = float(np.ptp(b)) or 1.0
    return {"rmse_rad": float(np.sqrt(np.mean((a-b)**2))), "mae_rad": float(np.abs(a-b).mean()),
            "psnr_db": float(skm.peak_signal_noise_ratio(b, a, data_range=r)),
            "ssim": float(skm.structural_similarity(b, a, data_range=r)),
            "gradient_error": float(np.mean(np.abs(np.array(np.gradient(a)) - np.array(np.gradient(b)))))}

def features(phi):
    g = np.hypot(*np.gradient(phi))
    out = {k: float(f(phi)) for k, f in [("mean_phase_rad", np.mean), ("max_phase_rad", np.max),
           ("min_phase_rad", np.min), ("median_phase_rad", np.median), ("phase_std_rad", np.std)]}
    out["mean_gradient_rad_per_px"] = float(g.mean())
    return out

def regions(phi, pixel):
    """Automatic Otsu estimate, not a validated cell segmentation."""
    mask = ndimage.binary_opening(phi > filters.threshold_otsu(phi))
    return [{"area_um2": p.area*(pixel*1e6)**2, "perimeter_um": p.perimeter*pixel*1e6,
             "circularity": min(1.0, 4*np.pi*p.area/p.perimeter**2)}
            for p in measure.regionprops(measure.label(mask)) if p.area > 30 and p.perimeter > 0]

def run(stack, z, cfg=CFG, ref=None, model=None):
    t = time.time()
    if z is None or len(z) != len(stack): raise ValueError("One Z position per plane is required")
    order = np.argsort(z); stack, z = stack[order], np.asarray(z)[order]
    if np.any(np.diff(z) <= 0): raise ValueError("Z positions must be unique")
    focus = int(np.argmin(np.abs(z)))
    s, shifts = preprocess(stack, focus, cfg["register"], cfg["illumination"])
    tie = solve_tie(axial_derivative(s, z, focus), s[focus], cfg["wavelength_m"], cfg["pixel_m"], cfg["eps"])
    sigma = mad_noise(tie)
    weights = {"fixed": cfg["tv_weight"], "adaptive": cfg["tv_scale"]*sigma}
    maps = {"TIE": tie}
    for k, w in weights.items():
        maps[f"{k} TV"] = restoration.denoise_tv_chambolle(tie, weight=max(w, 1e-8))
    if model is not None:
        from src.enhance import apply
        maps["AI"] = apply(model, tie)
    log.info("reconstructed %d planes", len(z))
    return {"raw": stack[focus], "pre": s[focus], "maps": maps, "shifts": shifts,
            "info": {**cfg, "z_m": z.tolist(), "focus_index": focus, "tv_weights": weights,
                     "intensity_noise": mad_noise(s[focus]), "seconds": time.time()-t},
            "features": {k: features(v) for k, v in maps.items()},
            "metrics": {} if ref is None else {k: evaluate(v, ref) for k, v in maps.items()}}
