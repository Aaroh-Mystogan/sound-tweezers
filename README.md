# Holographic Sound Tweezers

**AI-designed acoustic holograms for holding and moving matter in mid-air.**
Project for Yale SciHack 2027 (Theoretical Physics / Research Tools tracks).

An array of 40 kHz ultrasonic transducers can trap small beads in mid-air, but only if every
transducer fires with the right phase. Choosing those phases is a hard inverse problem usually
solved with iterative heuristics. We are building a differentiable simulation of the sound field and
the acoustic radiation force, optimizing phases directly with gradients, training a model that
outputs phases instantly, and benchmarking against a standard iterative solver. A low-cost
TinyLev-style levitator validates the results on real hardware.

> The simulator and optimizer are the core deliverable; hardware is a validation and demo layer.

## Research question

Can gradient-based optimization through a differentiable acoustic simulation, and a learned model
trained on it, design phased-array holograms that trap and move particles better than a standard
iterative solver?

| Hypothesis | Claim | Measured by |
|---|---|---|
| H1 Trap quality | Gradient-optimized phases give higher minimum-axis trap stiffness than the iterative baseline | Simulation |
| H2 Multiple particles | The advantage grows with the number of simultaneous traps | Simulation |
| H3 Speed | A learned model gives near-optimal phases in milliseconds | Simulation |
| H4 Real-world transfer | Simulated gains carry over: longer hold times, faster transport | Hardware + camera |

## Status

| Component | Status |
|---|---|
| Array geometries (`arrays.py`: flat 8×8 grid, TinyLev caps) | ✅ first version |
| Piston-model pressure field (`field.py`), focus / twin / vortex signatures | ✅ first version (NumPy), tested |
| Gor'kov potential, force, stiffness (`gorkov.py`) | ⏳ next |
| Gradient optimizer (`optimize.py`) | ⏳ planned |
| Baselines (`baselines.py`) | ⏳ planned |
| Learned model (`learned.py`) | ⏳ planned |
| Benchmark and bead tracking (`experiments/`) | ⏳ planned |
| Hardware (TinyLev build, serial export) | ⏳ planned |

### First result: field of an 8×8 array

![Pressure amplitude above an 8x8 array](docs/figures/focus_8x8.png)

Left: all 64 transducers focused at (0, 0, 80 mm). Right: the same focus plus a twin-trap signature
(π phase shift on half the array), which produces a pressure null at the target between two
high-pressure lobes, the classic twin trap. Absolute pressures use a placeholder transducer
constant P0 that still has to be checked against the literature.

## Repository layout

```
tweezers/
  arrays.py      array geometries: flat 8x8 grid, TinyLev caps
  field.py       piston model: pressure p and grad p at points
  gorkov.py      potential U, force F, stiffness (Hessian)
  optimize.py    gradient hologram optimizer, single and multi-trap
  baselines.py   focus + signature; iterative solver
  learned.py     network: targets -> phases, simulator as loss
  hardware.py    export phases to Arduino over serial
experiments/
  plot_focus.py  first sanity plot (above)
  benchmark.py   random targets, all methods, stats
  track_bead.py  OpenCV tracking for hold time and speed
notebooks/       plots and sanity checks
tests/           known-result checks (focal point, twin trap)
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest            # known-result checks
python -m experiments.plot_focus
```

## Roadmap

- [x] Array geometries and pressure field; plot |p| slices
- [ ] Gor'kov potential, force and stiffness; reproduce a focal point and a twin trap
- [ ] Port the simulator to an autodiff framework (PyTorch or JAX)
- [ ] Single-trap gradient optimizer vs. focus-plus-signature baseline
- [ ] Iterative baseline (iterative backpropagation / GS-PAT-style) in the same simulator
- [ ] Multi-trap optimization and benchmark over random targets
- [ ] Learned targets → phases model
- [ ] TinyLev build, serial phase export, camera tracking

## Physics notes and caveats

- Far-field piston model and Gor'kov small-particle approximation; idealized transducers.
- Formulas and constants are being verified against the original papers before absolute forces are
  reported. Method comparisons are relative and much less sensitive to these constants.

## Safety

Ultrasound is kept at low power. Never aim the array at ears at close range; keep pets away (dogs
and cats hear 40 kHz); warn anyone with hearing aids before running it.

## References (being verified)

- L. P. Gor'kov (1962), radiation-force potential on a small sphere in a sound field.
- A. Marzo, B. W. Drinkwater et al., TinyLev (Rev. Sci. Instrum., 2017); holographic acoustic tweezers (PNAS, 2019).
- D. Plasencia et al., GS-PAT multi-point phased-array solver (2020).
- Ultraino open-source phased-array platform.
