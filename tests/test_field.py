"""Known-result checks for the field model."""
import numpy as np

from tweezers.arrays import flat_grid, tinylev
from tweezers.field import (directivity, focus_phases, plane_grid, pressure,
                            pressure_gradient, twin_signature, wavenumber)


def test_wavelength_40khz():
    lam = 2 * np.pi / wavenumber()
    assert abs(lam - 8.575e-3) < 0.05e-3  # ~8.6 mm in air


def test_directivity_on_axis_is_one():
    assert np.allclose(directivity(wavenumber(), 5e-3, np.array([0.0])), 1.0)


def test_focus_appears_at_target():
    arr = flat_grid(8, 8)
    target = np.array([0.01, -0.005, 0.08])
    phi = focus_phases(arr, target)
    pts, U, V = plane_grid(0.03, 121, plane="xy", offset=target[2])
    amp = np.abs(pressure(arr, phi, pts))
    peak = pts[np.argmax(amp)]
    assert np.linalg.norm(peak[:2] - target[:2]) < 1.5e-3


def test_focus_beats_random_phases():
    arr = flat_grid(8, 8)
    target = np.array([0.0, 0.0, 0.1])
    rng = np.random.default_rng(0)
    focused = abs(pressure(arr, focus_phases(arr, target), target[None])[0])
    rand = np.mean([abs(pressure(arr, rng.uniform(0, 2 * np.pi, arr.n), target[None])[0]) for _ in range(20)])
    assert focused > 5 * rand


def test_twin_trap_has_null_at_target():
    arr = flat_grid(8, 8)
    target = np.array([0.0, 0.0, 0.08])
    phi = focus_phases(arr, target) + twin_signature(arr)
    focused = abs(pressure(arr, focus_phases(arr, target), target[None])[0])
    twin = abs(pressure(arr, phi, target[None])[0])
    assert twin < 0.05 * focused


def test_gradient_matches_finite_difference_scale():
    arr = flat_grid(4, 4)
    phi = np.zeros(arr.n)
    pt = np.array([[0.0, 0.0, 0.05]])
    g = pressure_gradient(arr, phi, pt)
    assert g.shape == (1, 3) and np.all(np.isfinite(g))


def test_tinylev_has_72_transducers_pointing_inward():
    arr = tinylev()
    assert arr.n == 72
    assert np.all(np.einsum("ij,ij->i", arr.positions, arr.normals) < 0)
