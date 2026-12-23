"""TIE solver (Teague's method, periodic boundaries) for non-uniform Z."""
import numpy as np

def axial_derivative(stack, z, focus: int, half: int = 1):
    """Least-squares quadratic slope at z[focus]; handles uneven and one-sided sampling."""
    lo, hi = max(0, focus - half), min(len(z), focus + half + 1)
    if hi - lo < 3:
        raise ValueError("Need at least 3 planes")
    dz = z[lo:hi] - z[focus]
    scale = np.abs(dz).max()
    design = np.vander(dz / scale, 3, increasing=True)
    return np.tensordot(np.linalg.pinv(design)[1], stack[lo:hi], axes=1) / scale

def solve_tie(didz, i0, wavelength: float, pixel: float, eps: float = 1e-9):
    """Solve div(I grad phi) = -k dI/dz. Returns zero-mean phase in radians."""
    ny, nx = i0.shape
    kx = 2j * np.pi * np.fft.fftfreq(nx, pixel)[None, :]
    ky = 2j * np.pi * np.fft.fftfreq(ny, pixel)[:, None]
    lap = (kx**2 + ky**2).real
    inv = lap / (lap**2 + (eps * np.abs(lap).max())**2)
    psi = np.fft.fft2(-2 * np.pi / wavelength * didz) * inv
    safe = np.maximum(i0, 0.05 * i0.mean())
    gx = np.fft.ifft2(kx * psi).real / safe
    gy = np.fft.ifft2(ky * psi).real / safe
    return np.fft.ifft2((kx * np.fft.fft2(gx) + ky * np.fft.fft2(gy)) * inv).real
