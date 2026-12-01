"""Transducer array geometries.

An array is described by two (N, 3) arrays: transducer positions (metres) and
unit normals (the direction each transducer emits along).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Typical 40 kHz transducer (e.g. Murata MA40S4S-class). Radius and pitch are
# starting values only: check the datasheet of the parts actually ordered.
TRANSDUCER_RADIUS = 5e-3  # m
TRANSDUCER_PITCH = 10.5e-3  # m, centre-to-centre spacing on a flat grid


@dataclass
class Array:
    positions: np.ndarray  # (N, 3) metres
    normals: np.ndarray  # (N, 3) unit vectors
    radius: float = TRANSDUCER_RADIUS
    name: str = "array"

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=float)
        self.normals = np.asarray(self.normals, dtype=float)
        self.normals = self.normals / np.linalg.norm(self.normals, axis=1, keepdims=True)
        if self.positions.shape != self.normals.shape or self.positions.shape[1] != 3:
            raise ValueError("positions and normals must both be (N, 3)")

    @property
    def n(self) -> int:
        return len(self.positions)


def flat_grid(nx: int = 8, ny: int = 8, pitch: float = TRANSDUCER_PITCH,
              z: float = 0.0, facing_up: bool = True) -> Array:
    """Flat nx x ny grid centred on the z axis, in the plane z = `z`."""
    xs = (np.arange(nx) - (nx - 1) / 2) * pitch
    ys = (np.arange(ny) - (ny - 1) / 2) * pitch
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pos = np.stack([gx.ravel(), gy.ravel(), np.full(nx * ny, z)], axis=1)
    nrm = np.zeros_like(pos)
    nrm[:, 2] = 1.0 if facing_up else -1.0
    return Array(pos, nrm, name=f"flat_{nx}x{ny}")


def tinylev(cap_radius: float = 0.06, gap: float = 0.105,
            rings: tuple[int, ...] = (6, 12, 18), ring_angles_deg: tuple[float, ...] = (10.0, 20.0, 30.0)) -> Array:
    """Approximate TinyLev geometry: two opposing spherical caps facing a common centre.

    Each cap holds concentric rings of transducers on a sphere of radius
    `cap_radius` centred on the origin, so all transducers point at the centre.
    Default ring counts give 36 per cap (72 total) as in TinyLev; the exact
    ring angles are placeholders, verify against Marzo et al. (2017) / the
    printed cap files before relying on them.
    """
    pos, nrm = [], []
    for sign in (+1, -1):  # top cap (z>0) and bottom cap (z<0)
        for count, ang in zip(rings, ring_angles_deg):
            t = np.deg2rad(ang)
            for i in range(count):
                az = 2 * np.pi * i / count
                p = cap_radius * np.array([np.sin(t) * np.cos(az), np.sin(t) * np.sin(az), sign * np.cos(t)])
                pos.append(p)
                nrm.append(-p / np.linalg.norm(p))  # point at the centre
    arr = Array(np.array(pos), np.array(nrm), name="tinylev")
    _ = gap  # kept for API clarity; the gap is 2*cap_radius*cos(angle) per ring
    return arr
