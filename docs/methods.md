# Methods, validation, and limitations

The reference benchmark from the author's [LiouvilleGP](https://github.com/sahandgit/gaussian-process-guided-liouville-dynamics) models the scalar quartic Hamiltonian
`H(q,p)=p²/(2m)+q⁴/4−λq²/2`, with m, λ > 0. The stable well bottoms are ±√λ, the barrier is q=0, H=0, and the wells have depth λ²/4. The equations are dq/dt=p/m and dp/dt=λq−q³. For H<0 a continuous trajectory cannot cross zero; for H>0 there is no energetic barrier to crossing.

Each candidate uses velocity Verlet:
1. p½=p+hF(q)/2;
2. q'=q+hp½/m;
3. p'=p½+hF(q')/2.

At each requested output interval, compute a coarse candidate with one h step and a fine candidate with two h/2 steps. For a smooth solution and sufficiently small h, the fine local truncation estimate is approximately (fine−coarse)/3. Scale each component by atol+rtol max(|start|, |fine|), then take the maximum. Reject if this exceeds one. Also reject if the absolute fine energy defect relative to the start exceeds energy_tol times max(well depth, |H(start)|). An event guard compares the number of sign changes across the coarse and fine candidate endpoints. If rejected, recursively split the interval and recompute only affected trajectories. The accepted fine candidate is always used; a maximum depth exception prevents silent tolerance violations. Rejected trial force calls are counted. Each candidate evaluates four force values with the start and midpoint reused. This operation count is not identical to a Python call count or wall time.

The benchmark uses scipy.solve_ivp DOP853 (rtol=1e-12, atol=1e-13, max_step=0.025) as independent numerical reference. The reference is high accuracy, not an analytic ground truth. Event roots are localized by the independent ODE solver; adaptive/fixed crossing counts use sign changes and may miss multiple crossings within one accepted substep. Endpoints exactly at zero and near-grazing events are ambiguous. The energy guard controls local defects, not cumulative drift; the phase estimate rests on asymptotic assumptions. Close to a separatrix exponentially sensitive timing makes small errors substantial. Neither the phase estimate nor the event guard is a certified event detector.

## Literature context

- Hairer, Lubich, Wanner, *Geometric Numerical Integration*, chapter on Störmer–Verlet; [author-hosted excerpt](https://courses.physics.ucsd.edu/2019/Winter/physics141/Assignments/stoermer-verlet.pdf).
- Hairer and Söderlind, “Explicit, Time Reversible, Adaptive Step Size Control,” SIAM J. Sci. Comput. (2005), [DOI 10.1137/040606995](https://doi.org/10.1137/040606995). Their reversible geometric controller is not implemented here.
- Skeel and Gear, “Does variable step size ruin a symplectic integrator?” Physica D 60 (1992), 311–313. Their results explain why naive adaptive steps can invalidate symplectic guarantees.
- [SciPy solve_ivp documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html).

Step doubling, energy diagnostics, and adaptive Verlet are established ideas. The combined per-trajectory guard, diagnostic accounting and stress benchmark are a differentiating software design, not a verified novel numerical method or scientific publication.

## Source provenance

Read-only reference repositories checked:
- LiouvilleGP (a1310400dc367f1d1773dfa5ce1c2d2508513994): scope and Hamiltonian.
- [Quantum-classical dynamics benchmark](https://github.com/sahandgit/quantum-classical-dynamics-benchmark) (776e5343e3716c41ee660ce642a99ce6490bb93b): related research test infrastructure.
- [Mapping QCLE Hermite closure](https://github.com/sahandgit/mqcle-hermite-closure) (9f760694c510132da132e36bf1e29ddb293f9b86): related research context.

No source code from these repositories was copied. This separate prototype can be integrated as a scalar trajectory backend by passing the same initial positions and momenta to the pure-Python NumPy API; do not use it as a drop-in substitute for nonadiabatic electronic evolution.

Native acceleration, global error certification, reversible adaptive algorithms and GPU support are future work. A C++ implementation was not built or tested.
