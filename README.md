# BarrierFlow

**Auditable adaptive fidelity control for Hamiltonian trajectories.**

An independently implemented scientific-computing portfolio project inspired by Sahand Nikzat's scalar double-well and quantum-classical simulation workflow. This v0.1 prototype models classical scalar dynamics only, not electronic states, QCLE, conical intersections, or a GP surrogate. Its contribution is an engineering experiment: combine local phase-space discrepancy, energy drift, and event consistency with per-trajectory dyadic refinement and inspectable rejection reasons.

![Benchmark figure](results/benchmark.png)

## Quick start

```sh
python -m pip install .
barrierflow benchmark --out results --n 32 --steps 100 --duration 20 --seed 42
barrierflow stress --out results
python -m unittest discover -s tests -v
```

The benchmark uses deterministic synthetic ensembles, not real experimental data. CSV, JSON, NPZ and PNG are produced in the specified output directory. JSON includes timing; timings vary by machine.

## API

```python
import numpy as np
from barrierflow import DoubleWell, Controller, simulate

result = simulate(
    DoubleWell(mass=1, lam=1),
    [[-1, 0.5], [1, -0.9]],
    np.linspace(0, 20, 101),
    controller=Controller(),
)
print(result.final, result.crossings, result.work)
```

States have shape `(n_times, n_trajectories, 2)` with position and canonical momentum in the last axis. Crossings and rejection counters are per trajectory. For deterministic fixed-step Verlet, omit the controller and specify `substeps`.

## Benchmark evidence (seed 42)

| Method | Position RMSE | Crossing counts matched | Force evaluations |
|---|---:|---:|---:|
| Fixed coarse | 6.937e-2 | 32/32 | 6,400 |
| Fixed fine (8 substeps) | 1.086e-3 | 32/32 | 51,200 |
| Adaptive full guards | 2.981e-4 | 32/32 | 98,184 |
| Adaptive phase only | 1.103e-3 | 32/32 | 64,504 |
| Independent DOP853 | reference | 32/32 | 317,509 |

The full controller reduced RMSE by approximately 73% relative to fixed fine in this run, but used ~1.92× more force evaluations and was slower. This **does not establish an acceleration**. The phase-only ablation suggests the energy constraint matters here; all baseline crossing counts happened to be correct.

Near-separatrix stress test (six deterministic trajectories with energies spanning ±1e-6 to ±1e-4): independent DOP853 and strict adaptive control both returned crossing counts `[0,0,0,2,2,2]`; fixed coarse falsely predicted crossings for three trapped trajectories, and fixed fine with 16 substeps also failed for two. Strict adaptive control used more force evaluations than DOP853. ![Near-separatrix stress plot](results/stress.png)

See [methods and limitations](docs/methods.md).

## Scope and reproducibility

- Fixed-step velocity Verlet is a second-order, time-reversible, symplectic method.
- Adaptive dyadic control is **not claimed to be symplectic or time reversible**, and local estimates are not global error guarantees.
- Tests cover gradients, symmetry, fixed reversibility, second order convergence, strict failure, trajectory isolation and separatrix classification.
- CI runs the package installation, tests and CLI smoke benchmark on Python 3.10–3.12.
- MIT license covers this new implementation. Existing source repositories are not modified or redistributed.

The included `results/profile.txt` contains cProfile cumulative-time evidence for the baseline benchmark; it is machine-specific.

See [methods and provenance](docs/methods.md) for mathematical details and references. AI-assisted implementation; review and reproduce results before presenting as personal research.
