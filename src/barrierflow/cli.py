"""Reproducible benchmark CLI. All inputs synthetic and generated locally."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .engine import DoubleWell, Controller, simulate, reference


def fixture(seed=42, n=32):
    if n < 4 or n % 2:
        raise ValueError("n must be even and at least 4")
    rng = np.random.default_rng(seed)
    q = rng.choice([-1.0, 1.0], n)*rng.uniform(.8, 1.2, n)
    v = q**4/4-q*q/2
    energies = np.r_[rng.uniform(-.15, -.02, n//2), rng.uniform(.01,.2,n//2)]
    # Exact energy labels independent of trajectory integration.
    p = rng.choice([-1.0,1.0], n)*np.sqrt(2*(energies-v))
    return np.column_stack((q,p))


def run_benchmark(out, n=32, steps=100, duration=20., seed=42):
    if steps < 1 or duration <= 0:
        raise ValueError("steps and duration must be positive")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = DoubleWell()
    z0 = fixture(seed, n)
    t = np.linspace(0., duration, steps+1)
    configs = {"fixed-coarse": lambda:simulate(model,z0,t),
               "fixed-fine": lambda:simulate(model,z0,t,substeps=8),
               "adaptive": lambda:simulate(model,z0,t,controller=Controller()),
               "phase-only": lambda:simulate(model,z0,t,controller=Controller(energy_tol=1e99,event_guard=False)),
               "reference": lambda:reference(model,z0,t)}
    sols, elapsed = {}, {}
    for name, call in configs.items():
        start = perf_counter()
        sols[name] = call()
        elapsed[name] = perf_counter()-start
    truth = sols["reference"]
    rows=[]
    for name, sol in sols.items():
        drift = np.abs(model.energy(sol.states)-model.energy(z0))
        err = np.sqrt(np.mean((sol.states-truth.states)**2, axis=(0,1)))
        rows.append(dict(method=name, rmse_q=float(err[0]), rmse_p=float(err[1]),
                         max_energy_drift=float(drift.max()), mean_max_energy_drift=float(drift.max(axis=0).mean()),
                         crossing_count_matches=int(np.sum(sol.crossings==truth.crossings)),
                         n_trajectories=n, force_evaluations=int(sol.work.sum()),
                         refinement_nodes=int(sol.refinements.sum()),
                         rejected_phase=int(sol.phase_rejections.sum()),rejected_energy=int(sol.energy_rejections.sum()),
                         rejected_events=int(sol.event_rejections.sum()), seconds=elapsed[name]))
    with (out/"metrics.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(out/"trajectories.npz",times=t,initial=z0,
                        **{k:v.states for k,v in sols.items()})
    with (out/"run.json").open("w") as stream:
        json.dump(dict(seed=seed,n=n,steps=steps,duration=duration,methods=rows),stream,indent=2)
    _plot(out, model, sols, rows)
    return rows


def _plot(out, model, sols, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,2,figsize=(10,7))
    ref=sols["reference"]
    i=len(ref.crossings)//2
    for name in ("fixed-coarse","fixed-fine","adaptive","reference"):
        r=sols[name]
        axes[0,0].plot(r.times,r.states[:,i,0],label=name)
        axes[0,1].semilogy(r.times,np.maximum(1e-15,np.max(abs(model.energy(r.states)-model.energy(r.states[0])),axis=1)),label=name)
    axes[0,0].set(xlabel="Time",ylabel="q",title="Representative crossing trajectory")
    axes[0,0].legend(fontsize=7)
    axes[0,1].set(xlabel="Time",ylabel="Max |ΔH|",title="Worst ensemble energy drift")
    axes[0,1].legend(fontsize=7)
    for row in rows[:-1]:
        axes[1,0].loglog(row["force_evaluations"],row["rmse_q"],"o",label=row["method"])
    axes[1,0].set(xlabel="Force evaluations",ylabel="Position RMSE",title="Cost–accuracy tradeoff")
    axes[1,0].legend(fontsize=7)
    adaptive=sols["adaptive"]
    axes[1,1].scatter(model.energy(ref.states[0]),adaptive.refinements,c=ref.crossings,cmap="viridis")
    axes[1,1].axvline(0,color="k",linestyle="--")
    axes[1,1].set(xlabel="Initial energy",ylabel="Refinement nodes",title="Per-trajectory refinement (color: crossing count)")
    fig.tight_layout();fig.savefig(out/"benchmark.png",dpi=160);plt.close(fig)


def run_stress(out):
    """Near-separatrix stress experiment with analytically known trapped lanes."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = DoubleWell()
    energies = np.array([-1e-4,-1e-5,-1e-6,1e-6,1e-5,1e-4])
    z = np.column_stack((-np.ones(len(energies)),np.sqrt(2*(energies+.25))))
    times = np.linspace(0,25,51)
    configs = {
        "fixed-coarse": lambda:simulate(model,z,times),
        "fixed-fine": lambda:simulate(model,z,times,substeps=16),
        "adaptive": lambda:simulate(model,z,times,controller=Controller(atol=1e-8,rtol=1e-8,energy_tol=1e-8)),
        "reference": lambda:reference(model,z,times),
    }
    sols = {k:f() for k,f in configs.items()}
    rows = []
    for name,r in sols.items():
        rows.append(dict(method=name,energies=energies.tolist(),crossings=r.crossings.tolist(),
                         max_energy_drift=float(np.max(abs(model.energy(r.states)-energies))),
                         force_evaluations=int(r.work.sum())))
    (out/"stress.json").write_text(json.dumps(rows,indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name,r in sols.items():
        axes[0].plot(times,r.states[:,2,0],label=name)
        axes[1].plot(times,np.maximum(1e-16,np.abs(model.energy(r.states[:,2])-energies[2])),label=name)
    axes[0].axhline(0,color="gray",linestyle=":")
    axes[0].set(title="Trapped lane, initial H = −10⁻⁶",xlabel="Time",ylabel="Position")
    axes[1].set(title="Energy defect of trapped lane",xlabel="Time",ylabel="|ΔH|",yscale="log")
    for a in axes:a.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/"stress.png",dpi=160);plt.close(fig)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["benchmark","stress"])
    parser.add_argument("--out",default="results")
    parser.add_argument("--n",type=int,default=32)
    parser.add_argument("--steps",type=int,default=100)
    parser.add_argument("--duration",type=float,default=20.)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    if args.command == "stress":
        for row in run_stress(args.out):
            print(f"{row['method']:14s} crossings={row['crossings']} max energy drift={row['max_energy_drift']:.3e}")
        return
    for row in run_benchmark(args.out,args.n,args.steps,args.duration,args.seed):
        print(f"{row['method']:14s} q-RMSE={row['rmse_q']:.3e} crossings={row['crossing_count_matches']}/{row['n_trajectories']} force evaluations={row['force_evaluations']} time={row['seconds']:.3f}s")
