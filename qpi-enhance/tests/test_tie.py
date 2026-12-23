import numpy as np, pytest
from src.reconstruction.phase_solver import axial_derivative, solve_tie

WL, PX = 532e-9, 0.2e-6

def simulate(z):
    y, x = np.mgrid[-64:64, -64:64]
    phi = 0.5 * np.exp(-(x**2 + y**2) / (2 * 10**2))
    f = np.fft.fftfreq(128, PX)
    f2 = f[None, :]**2 + f[:, None]**2
    u = np.fft.fft2(np.exp(1j * phi))
    stack = np.stack([np.abs(np.fft.ifft2(u * np.exp(-1j * np.pi * WL * d * f2)))**2 for d in z])
    return stack, phi

@pytest.mark.parametrize("z", [[-1e-6, 0, 1e-6], [-0.5e-6, 0, 1.5e-6]])
def test_recovers_phase(z):
    z = np.array(z)
    stack, phi = simulate(z)
    out = solve_tie(axial_derivative(stack, z, 1), stack[1], WL, PX)
    err = np.sqrt(np.mean((out - (phi - phi.mean()))**2))
    print(f"\nRMSE {err:.5f} rad, peak {np.ptp(out):.3f} rad (true 0.5)")
    assert err < 0.02

def test_derivative_exact_on_quadratic():
    z = np.array([-1.0, 0.0, 3.0])
    s = (2 + 5*z + 7*z**2)[:, None, None]
    assert np.isclose(axial_derivative(s, z, 1)[0, 0], 5)
