"""Scalar Hamiltonian mechanics and trajectory-level dyadic fidelity selection."""
from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

Float = NDArray[np.float64]


@dataclass(frozen=True)
class DoubleWell:
    """H(q,p) = p²/(2m) + q⁴/4 - λq²/2; barrier energy is zero."""
    mass: float = 1.0
    lam: float = 1.0

    def __post_init__(self):
        if not np.isfinite([self.mass, self.lam]).all() or min(self.mass, self.lam) <= 0:
            raise ValueError("mass and lam must be finite and positive")

    def force(self, q: Float) -> Float:
        return self.lam * q - q**3

    def energy(self, z: Float) -> Float:
        q, p = np.moveaxis(z, -1, 0)
        return p*p/(2*self.mass) + q**4/4 - self.lam*q*q/2


@dataclass(frozen=True)
class Controller:
    atol: float = 2e-5
    rtol: float = 2e-5
    energy_tol: float = 2e-5
    max_depth: int = 12
    event_guard: bool = True

    def __post_init__(self):
        if not np.isfinite([self.atol, self.rtol, self.energy_tol]).all() or self.atol <= 0 or self.rtol < 0 or self.energy_tol <= 0:
            raise ValueError("invalid tolerances")
        if not isinstance(self.max_depth, int) or not 0 <= self.max_depth <= 20:
            raise ValueError("max_depth must be an integer in [0, 20]")


class ResolutionError(RuntimeError):
    """Requested accuracy could not be met at the allowed minimum step."""


@dataclass
class Result:
    times: Float
    states: Float
    crossings: NDArray[np.int64]
    work: NDArray[np.int64]
    refinements: NDArray[np.int64]
    phase_rejections: NDArray[np.int64]
    energy_rejections: NDArray[np.int64]
    event_rejections: NDArray[np.int64]

    @property
    def final(self) -> Float:
        return self.states[-1]


def _cross(a: Float, b: Float):
    # Half-open side convention gives one count when a trajectory reaches
    # q=0 exactly, continues across, and never double-counts that endpoint.
    return ((a < 0) != (b < 0)).astype(np.int64)


def verlet(model: DoubleWell, z: Float, h: float, f0=None):
    q, p = z.T
    f0 = model.force(q) if f0 is None else f0
    ph = p + h*f0/2
    q1 = q + h*ph/model.mass
    f1 = model.force(q1)
    return np.column_stack((q1, ph + h*f1/2)), f1


def _validate(initial, times):
    z = np.asarray(initial, dtype=float)
    t = np.asarray(times, dtype=float)
    if z.ndim != 2 or z.shape[1] != 2 or len(z) == 0 or not np.isfinite(z).all():
        raise ValueError("initial must be finite with shape (n,2)")
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("times must be strictly increasing and finite")
    return z, t


def simulate(model: DoubleWell, initial: ArrayLike, times: ArrayLike, *,
             controller: Controller | None = None, substeps: int = 1) -> Result:
    """Propagate n trajectories on output grid; independently refine each lane.

    When a controller is supplied the coarse/full and fine/half-step pair
    produces an error estimate; accepted output is ALWAYS the fine state.
    Rejected lanes split their interval recursively, preserving synchronization
    at each requested output time. No silent tolerance failure.
    """
    z, times = _validate(initial, times)
    if not isinstance(substeps, int) or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    shape = (len(z),)
    crossings, work, refinements, phase, energy, event = [np.zeros(shape, dtype=np.int64) for _ in range(6)]
    out = [z.copy()]
    ids = np.arange(len(z))

    def adaptive(y, h, idx, depth):
        c = controller
        f0 = model.force(y[:, 0])
        coarse, _ = verlet(model, y, h, f0)
        half, fh = verlet(model, y, h/2, f0)
        fine, _ = verlet(model, half, h/2, fh)
        work[idx] += 4   # one shared initial and three endpoint force evaluations
        scale = c.atol + c.rtol * np.maximum(np.abs(y), np.abs(fine))
        with np.errstate(over="ignore", invalid="ignore"):
            e = np.max(np.abs(fine - coarse)/(3*scale), axis=1)
            dh = np.abs(model.energy(fine)-model.energy(y))
            # Absolute scale plus well depth; energy may vanish at separatrix.
            de = dh/(c.energy_tol * np.maximum(model.lam**2/4, np.abs(model.energy(y))))
        n_coarse = _cross(y[:, 0], coarse[:, 0])
        n_fine = _cross(y[:, 0], half[:, 0]) + _cross(half[:, 0], fine[:, 0])
        bad_p = ~np.isfinite(e) | (e > 1)
        bad_e = ~np.isfinite(de) | (de > 1)
        bad_event = (n_coarse != n_fine) if c.event_guard else np.zeros(len(y), dtype=bool)
        bad = bad_p | bad_e | bad_event
        phase[idx] += bad_p
        energy[idx] += bad_e
        event[idx] += bad_event
        if bad.any() and depth >= c.max_depth:
            raise ResolutionError(f"unresolved {idx[bad].tolist()} at h={h:g}; depth={depth}")
        accepted = ~bad
        crossings[idx[accepted]] += n_fine[accepted]
        refinements[idx[bad]] += 1
        if bad.any():
            first = adaptive(y[bad], h/2, idx[bad], depth+1)
            fine[bad] = adaptive(first, h/2, idx[bad], depth+1)
        return fine

    for dt in np.diff(times):
        h = dt/substeps
        for _ in range(substeps):
            if controller is None:
                nxt, _ = verlet(model, z, h)
                if not np.isfinite(nxt).all():
                    raise ResolutionError("nonfinite fixed-step result")
                crossings += _cross(z[:, 0], nxt[:, 0])
                work += 2
                z = nxt
            else:
                z = adaptive(z, h, ids, 0)
        out.append(z.copy())
    return Result(times.copy(), np.stack(out), crossings, work, refinements, phase, energy, event)


def reference(model: DoubleWell, initial: ArrayLike, times: ArrayLike) -> Result:
    """Independent high-accuracy DOP853 reference with root-localized events."""
    z, t = _validate(initial, times)
    states = []
    crossings, work = [], []
    def rhs(_t, y):
        return [y[1]/model.mass, model.force(y[0])]
    def crossing(_t, y):
        return y[0]
    for y in z:
        sol = solve_ivp(rhs, (t[0], t[-1]), y, method="DOP853",
                        t_eval=t, rtol=1e-12, atol=1e-13,
                        max_step=0.025, events=crossing)
        if not sol.success:
            raise ResolutionError(sol.message)
        states.append(sol.y.T)
        # Exclude initial zero roots and stationary equilibria.
        ev_t = sol.t_events[0]
        ev_y = np.asarray(sol.y_events[0]).reshape(-1, 2)
        crossings.append(int(np.sum((ev_t > t[0]+1e-12) & (np.abs(ev_y[:, 1]) > 1e-10))))
        work.append(sol.nfev)
    zeros = [np.zeros(len(z), dtype=np.int64) for _ in range(4)]
    return Result(t.copy(), np.stack(states, axis=1), np.asarray(crossings), np.asarray(work), *zeros)
