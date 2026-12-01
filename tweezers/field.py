"""Piston-source model of a phased array's pressure field.

Each transducer j contributes (far-field piston model):

    p_j(r) = P0 * V / d * D(theta) * exp(i (phi_j + k d)),
    D(theta) = 2 J1(k a sin theta) / (k a sin theta)

where d is the distance from the transducer to r and theta the angle from its
normal. The total field is the sum over transducers.

NOTE: this model and the value of P0 were written from memory (see the
project brief). Verify against Marzo et al. before trusting absolute
pressures; relative comparisons between methods are much less sensitive.

This first version is NumPy. The differentiable version (PyTorch or JAX, an
open decision) will mirror these functions so results can be cross-checked.
"""
from __future__ import annotations

import numpy as np
from scipy.special import j1

from .arrays import Array

C_AIR = 343.0  # m/s
RHO_AIR = 1.2  # kg/m^3
FREQ = 40e3  # Hz
P0 = 2.4  # Pa*m per volt: PLACEHOLDER transducer constant, to be verified
V_DRIVE = 12.0  # V, drive amplitude


def wavenumber(freq: float = FREQ, c: float = C_AIR) -> float:
    return 2 * np.pi * freq / c


def directivity(k: float, a: float, sin_theta: np.ndarray) -> np.ndarray:
    """Piston directivity 2 J1(x)/x with x = k a sin(theta); equals 1 on axis."""
    x = k * a * np.asarray(sin_theta, dtype=float)
    out = np.ones_like(x)
    nz = np.abs(x) > 1e-9
    out[nz] = 2 * j1(x[nz]) / x[nz]
    return out


def transducer_terms(array: Array, points: np.ndarray, freq: float = FREQ,
                     c: float = C_AIR, amplitude: float = P0 * V_DRIVE) -> np.ndarray:
    """Complex field of each transducer at each point with zero phase.

    Returns H of shape (M, N) for M points and N transducers, so the total
    field for phases phi is H @ exp(i phi). This "propagator" matrix is also
    what iterative solvers (backpropagation, GS-PAT) work with.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    k = wavenumber(freq, c)
    diff = points[:, None, :] - array.positions[None, :, :]  # (M, N, 3)
    d = np.linalg.norm(diff, axis=-1)
    d = np.maximum(d, 1e-6)
    cos_t = np.einsum("mnk,nk->mn", diff, array.normals) / d
    sin_t = np.sqrt(np.clip(1 - cos_t**2, 0.0, 1.0))
    D = directivity(k, array.radius, sin_t)
    D = np.where(cos_t > 0, D, 0.0)  # no radiation behind the transducer
    return amplitude * D / d * np.exp(1j * k * d)


def pressure(array: Array, phases: np.ndarray, points: np.ndarray,
             amplitudes: np.ndarray | None = None, **kw) -> np.ndarray:
    """Total complex pressure at `points` (M, 3) for transducer `phases` (N,)."""
    H = transducer_terms(array, points, **kw)
    a = np.ones(array.n) if amplitudes is None else np.asarray(amplitudes, float)
    return H @ (a * np.exp(1j * np.asarray(phases, float)))


def pressure_gradient(array: Array, phases: np.ndarray, points: np.ndarray,
                      h: float = 1e-5, **kw) -> np.ndarray:
    """grad p at points by central differences, shape (M, 3) complex.

    A placeholder until the autograd version exists; good enough for checks.
    """
    points = np.atleast_2d(np.asarray(points, float))
    g = np.zeros(points.shape, dtype=complex)
    for ax in range(3):
        e = np.zeros(3)
        e[ax] = h
        g[:, ax] = (pressure(array, phases, points + e, **kw) - pressure(array, phases, points - e, **kw)) / (2 * h)
    return g


def focus_phases(array: Array, target: np.ndarray, freq: float = FREQ, c: float = C_AIR) -> np.ndarray:
    """Phases that make every transducer arrive in phase at `target`: phi_j = -k d_j."""
    k = wavenumber(freq, c)
    d = np.linalg.norm(array.positions - np.asarray(target, float), axis=1)
    return np.mod(-k * d, 2 * np.pi)


def twin_signature(array: Array, axis: int = 0) -> np.ndarray:
    """Twin-trap signature: add pi to one half of the array (split along `axis`)."""
    return np.where(array.positions[:, axis] > 0, np.pi, 0.0)


def vortex_signature(array: Array, charge: int = 1) -> np.ndarray:
    """Vortex signature: phase = charge * azimuthal angle about the z axis."""
    return charge * np.arctan2(array.positions[:, 1], array.positions[:, 0])


def plane_grid(extent: float, n: int, plane: str = "xz", offset: float = 0.0,
               center: tuple[float, float] = (0.0, 0.0)):
    """Grid of points on an axis-aligned plane. Returns (points (n*n,3), U, V) for plotting."""
    u = np.linspace(-extent, extent, n) + center[0]
    v = np.linspace(-extent, extent, n) + center[1]
    U, V = np.meshgrid(u, v, indexing="xy")
    pts = np.zeros((n * n, 3))
    idx = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}[plane]
    pts[:, idx[0]] = U.ravel()
    pts[:, idx[1]] = V.ravel()
    pts[:, idx[2]] = offset
    return pts, U, V
