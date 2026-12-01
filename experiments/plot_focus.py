"""First sanity plot: |p| above an 8x8 array focused at one point, and with a twin-trap signature.

Run from the repo root:  python -m experiments.plot_focus
Writes docs/figures/focus_8x8.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tweezers.arrays import flat_grid
from tweezers.field import focus_phases, plane_grid, pressure, twin_signature


def main() -> None:
    arr = flat_grid(8, 8)
    target = np.array([0.0, 0.0, 0.08])
    n = 161
    pts, X, Z = plane_grid(0.05, n, plane="xz", offset=0.0, center=(0.0, 0.05))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for ax, (title, phi) in zip(axes, [
        ("Focus", focus_phases(arr, target)),
        ("Focus + twin-trap signature", focus_phases(arr, target) + twin_signature(arr)),
    ]):
        amp = np.abs(pressure(arr, phi, pts)).reshape(n, n)
        im = ax.imshow(amp / 1e3, origin="lower", extent=[X.min() * 1e3, X.max() * 1e3, Z.min() * 1e3, Z.max() * 1e3],
                       cmap="magma", aspect="equal")
        ax.plot(target[0] * 1e3, target[2] * 1e3, "c+", ms=12, mew=2)
        xs = np.unique(arr.positions[:, 0])
        ax.scatter(xs * 1e3, np.full(len(xs), 1.0), marker="s", c="w", s=10)  # array row at z=0
        ax.set_title(title)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("z (mm)")
        fig.colorbar(im, ax=ax, label="|p| (kPa, placeholder P0)")
    out = Path("docs/figures/focus_8x8.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
