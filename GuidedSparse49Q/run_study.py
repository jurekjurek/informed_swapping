"""
BARK on the 49-qubit guided sparse ground-state problem of arXiv:2603.03496.

The Hamiltonian and guiding state are the published problem instance
(quantum-advantage-tracker, data/variational-problems/hamiltonians/
guided_sparse_ground_state_problem/49Q_v1), copied to ``data/``.

BARK.py stores H as a 2^N x 2^N CSR matrix, impossible at N = 49. The protocol
itself, however, only ever reads one row of H, a few diagonal elements and the
block of H on the pool, all of which are computed here on the fly from the 419
Pauli terms (pauli_ham.py, bark_mf.py; the selection rules are checked to be
identical to BARK.py up to floating-point tie-breaks).

Steps:
  1. certified exact ground state (exact_gs.py)
  2. deterministic IT-BARK for a range of tau, Amplitude-BARK, Energy-BARK
  3. stochastic IT-BARK over seeds
  4. robustness: IT/Amplitude-BARK on physically equivalent relabelled copies of H
     (random qubit permutation + X-flip obfuscation -> different tie-breaking),
     and IT-BARK from random (unguided) start configurations
  5. energy error, infidelity and support coverage against the pool size,
     written to results/curves.csv, results/summary.json and the figure.

Run from the repository root:

    .BARK/bin/python GuidedSparse49Q/run_study.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import bark_mf  # noqa: E402
from evaluate import Reference, evaluate  # noqa: E402
from exact_gs import certified_ground_state  # noqa: E402
from pauli_ham import PauliHamiltonian  # noqa: E402

# Reported in arXiv:2603.03496 (v2) for SKQD on ibm_boston: exact energy at Krylov
# dimension 17, diagonalization dimension ~10.3 million after the connectivity
# filter, 97 million shots for that run (133 million in total), ~19 h QPU time.
SKQD_HARDWARE_DIMENSION = 10.3e6

TAUS = [1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
ENERGY_FLOOR = 1e-12
INFIDELITY_FLOOR = 1e-12


def first_outside(pool, support):
    inside = np.isin(pool, support)
    return int(np.argmin(inside)) if not inside.all() else None


def relabelled(raw, x0, support, rng):
    """Same physics, new integer labels: permute qubits and flip a random subset."""
    n = len(str(raw[0, 0]))
    perm = rng.permutation(n)
    flip = rng.integers(0, 2, n)
    labels, coeffs = [], []
    for p, c in raw:
        new = ["I"] * n
        sign = 1.0
        for k, ch in enumerate(str(p)):
            q = n - 1 - k
            if ch == "I":
                continue
            if flip[q] and ch in "ZY":
                sign = -sign
            new[n - 1 - perm[q]] = ch
        labels.append("".join(new))
        coeffs.append(sign * complex(c))

    def remap(s):
        s = int(s)
        return sum(((((s >> q) & 1) ^ int(flip[q])) << int(perm[q])) for q in range(n))

    return (PauliHamiltonian(labels, coeffs), remap(x0),
            np.array([remap(s) for s in support.tolist()], dtype=np.uint64))


def curve_rows(name, H, ref, pool, seed=None):
    r = evaluate(H, ref, pool)
    return [{"Algorithm": name, "Seed": seed, "K": int(k), "Coverage": int(c),
             "Energy": float(e), "Energy_Error": float(d), "Fidelity": float(f)}
            for k, c, e, d, f in zip(r["k"], r["coverage"], r["E"], r["dE"], r["F"])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--budget", type=int, default=20000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--relabellings", type=int, default=10)
    ap.add_argument("--random-starts", type=int, default=5)
    ap.add_argument("--random-start-budget", type=int, default=100000)
    ap.add_argument("--output", type=Path, default=HERE / "results")
    args = ap.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    raw = np.load(HERE / "data/49Q_v1_hamiltonian.npy", allow_pickle=False)
    x0 = int(np.load(HERE / "data/49Q_v1_initial_state_index.npy", allow_pickle=False))
    H = PauliHamiltonian(raw[:, 0], raw[:, 1])

    print("1) exact ground state")
    gs = certified_ground_state(raw, x0)
    ref = Reference(gs["states"], gs["amps"], gs["energy"])
    support = ref.all_support
    summary = {"exact": {k: v for k, v in gs.items() if k not in ("states", "amps")}}
    summary["exact"]["x0"] = x0

    print("2) deterministic BARK")
    tau_rows = []
    for tau in TAUS:
        pool = bark_mf.imaginary_time(H, x0, 2000, tau)
        tau_rows.append({"tau": tau, "k_exact": ref.k_exact(pool),
                         "first_non_support_pick": first_outside(pool, support)})
        print(f"   IT-BARK tau={tau}: {tau_rows[-1]}")
    summary["it_bark_tau_sweep"] = tau_rows

    pools = {}
    t = time.time()
    pools["Imaginary-Time BARK"] = bark_mf.imaginary_time(H, x0, args.budget, 0.3)
    t_it = time.time() - t
    pools["Amplitude-BARK"] = bark_mf.amplitude(H, x0, args.budget)
    pools["Energy-BARK"] = bark_mf.energy(H, x0, args.budget)
    det = {}
    for name, pool in pools.items():
        det[name] = {"k_exact": ref.k_exact(pool),
                     "first_non_support_pick": first_outside(pool, support),
                     "coverage_at_budget": int(ref.coverage_curve(pool, [pool.size])[0]),
                     "budget": int(pool.size)}
        print(f"   {name}: {det[name]}")
    det["Imaginary-Time BARK"]["wall_time_s_for_budget"] = t_it
    summary["deterministic"] = det

    print("3) stochastic IT-BARK")
    stoch = {}
    for seed in range(args.seeds):
        stoch[seed] = bark_mf.imaginary_time_stochastic(H, x0, args.budget, 0.3, rng=seed)
    ks = [ref.k_exact(p) for p in stoch.values()]
    cov = [int(ref.coverage_curve(p, [p.size])[0]) for p in stoch.values()]
    summary["stochastic_it_bark"] = {"seeds": args.seeds, "budget": args.budget,
                                     "seeds_reaching_exact": int(np.isfinite(ks).sum()),
                                     "k_exact": ks, "coverage_at_budget": cov}
    print(f"   {summary['stochastic_it_bark']}")

    print("4) robustness")
    rng = np.random.default_rng(7)
    rel = []
    for r in range(args.relabellings):
        H2, x02, sup2 = relabelled(raw, x0, support, rng)
        rel.append({"IT": first_outside(bark_mf.imaginary_time(H2, x02, 2000, 0.3), sup2),
                    "Amplitude": first_outside(bark_mf.amplitude(H2, x02, 2000), sup2)})
    summary["relabelled_first_non_support_pick"] = rel
    print(f"   relabelled: {rel}")
    rng = np.random.default_rng(3)
    starts = []
    for r in range(args.random_starts):
        xs = int(rng.integers(0, 2 ** 49))
        pool = bark_mf.imaginary_time(H, xs, args.random_start_budget, 0.3)
        starts.append({"start": xs, "k_exact": ref.k_exact(pool),
                       "coverage_at_budget": int(ref.coverage_curve(pool, [pool.size])[0]),
                       "budget": int(pool.size)})
    summary["random_starts_it_bark"] = starts
    print(f"   random starts: {starts}")

    print("5) curves")
    rows = []
    for name, pool in pools.items():
        rows += curve_rows(name, H, ref, pool)
    for seed, pool in stoch.items():
        rows += curve_rows("Stochastic Imaginary-Time BARK", H, ref, pool, seed)
    curves = pd.DataFrame(rows)
    curves.to_csv(args.output / "curves.csv", index=False)
    summary["paper_reference"] = {
        "skqd_hardware_dimension_after_filter": SKQD_HARDWARE_DIMENSION,
        "skqd_krylov_dimension": 17, "skqd_shots": "97e6 for this run (133e6 total)",
        "skqd_qpu_time_h": 19,
        "sci_methods": "CIPSI, HCI, ASCI, TrimCI do not reach the exact energy",
        "classical_successes": "truncated Arnoldi, diagonal ranking, DMRG reach it"}

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (float, np.floating)):
            return None if not np.isfinite(o) else float(o)
        return o

    (args.output / "summary.json").write_text(json.dumps(clean(summary), indent=2))
    print(f"wrote {args.output / 'summary.json'} and curves.csv")

    import plot_study
    plot_study.make_figure(curves, gs, args.output)


if __name__ == "__main__":
    main()
