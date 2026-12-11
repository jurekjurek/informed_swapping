"""
Scaling of the imaginary-time BARK counterexample (counter_example_imaginary_bark.pdf).

H_m on a complete binary tree of depth m (root s, the initial bitstring) plus three
bitstrings a, y, c:

    H_m = - A_T - 2 (|s><a| + h.c.) - sum_{j=1,2} (|a><r_j| + h.c.)
          + 1/2 [ (|s> - |a>) <y| + h.c. ] + m |y><y| - 2 (|y><c| + h.c.) - 10 |c><c|,

with r_1, r_2 the children of s. Every tree edge has coupling -1 and the tree,
a and s have diagonal 0. (|s> - |a>)/sqrt(2) is decoupled from the tree, so the
ground state lives on {s, a, y, c} only.

Cost: the number of bitstrings K at which the subspace first gives F >= TARGET.
TARGET = 1 - 1e-10 is only reached once all four of s, a, y, c are pooled -- c
alone already carries 97-99 % of the ground state, so a loose target would count
a run as successful without the gateway y.

* Imaginary-time BARK (``BARK.imaginary_time_bark_run``), deterministic, at every
  tau of TAUS. The per-step diagonalization is skipped -- it is only a metric, the
  selection never reads it (checked against the unmodified run for small m) --
  and the fidelity is computed exactly on the recorded pool instead. A run is
  cut off once s, a, y and c are all pooled: the projected Hamiltonian then has
  the exact ground state as its lowest eigenvector, so F = 1 from there on and
  nothing later can change the cost.
* Stochastic imaginary-time BARK (``BARK(..., stochastic=True)``), which samples
  the next bitstring with probability C(x) / sum C instead of taking the
  largest. Its best and worst tau are chosen like SKQD's t, below.
* SKQD (``SKQD.sweep``), N_SHOTS shots per application of U(t), at every t of
  T_VALUES. That is the range SKQD's own tuning in EqualNumberOfBitstrings
  searches (0.02 to 10), extended down to 1e-3: the cost keeps falling below
  0.02 and only levels off around t = 0.001-0.002, so stopping at 0.02 would put
  the "best" t on the edge of the grid instead of at the optimum.
  The best and worst t (and tau, for stochastic IT-BARK) are chosen per m by
  the mean K over SCAN_SEEDS seeds, then re-run on EVAL_SEEDS fresh seeds, so the curves drawn are not the noise
  they were selected on. The mean -- the expected number of bitstrings -- rather
  than the median, because at some t the cost is bimodal (c is either drawn
  within a few applications of U(t), or only after the tree has flooded the
  pool), and the median of such a distribution jumps between the two modes.

Run from the repository root (writes only into this folder):

    PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg python couterexample/imaginary_time_bark/it_bark_counterexample.py
    PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg python couterexample/imaginary_time_bark/it_bark_counterexample.py --plot-only
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
import warnings

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from BARK import BARK  # noqa: E402
from SKQD import SKQD  # noqa: E402
from Subspace import lowest_eigenspace_fidelity  # noqa: E402
import PaperFigures as paper  # noqa: E402

RESULTS = HERE / "results"

M_VALUES = range(2, 11)
TARGET = 1.0 - 1e-10
TAUS = np.logspace(-3, 2, 26)
T_VALUES = np.logspace(-3, 1, 37)   # nine per decade
N_SHOTS = 100
MAX_ITERATIONS = 10_000
SCAN_SEEDS = range(30)
EVAL_SEEDS = range(1000, 1100)
CHECK_M = range(2, 7)          # m at which the skipped diagonalization is checked
CHECK_TAUS = (1e-3, 0.3, 100.0)
BAND = (0.1, 0.9)

IT_BARK_COLOUR = "#6a4ce2"     # as in EqualNumberOfBitstrings.ALGORITHMS
STOCHASTIC_IT_BARK_COLOUR = "#3f2a99"   # its darker shade, as in counterexample_plots
SKQD_COLOUR = "#eb6834"


# --------------------------------------------------------------------------- #
# The Hamiltonian
# --------------------------------------------------------------------------- #

def build_counterexample(m: int) -> tuple[sp.csr_matrix, dict]:
    """
    H_m and the indices of s, a, y, c.

    The tree is stored in heap order: s = 0 and the children of vertex i are
    2i + 1 and 2i + 2, so r_1, r_2 = 1, 2. a, y and c follow the 2^(m+1) - 1
    tree vertices, and the Hilbert-space dimension is 2^(m+1) + 2.
    """
    n_tree = 2 ** (m + 1) - 1
    ids = {"s": 0, "a": n_tree, "y": n_tree + 1, "c": n_tree + 2}
    dimension = n_tree + 3
    rows, cols, values = [], [], []

    def couple(i, j, value):
        rows.extend((i, j))
        cols.extend((j, i))
        values.extend((value, value))

    for parent in range((n_tree - 1) // 2):
        couple(parent, 2 * parent + 1, -1.0)
        couple(parent, 2 * parent + 2, -1.0)
    couple(ids["s"], ids["a"], -2.0)
    couple(ids["a"], 1, -1.0)
    couple(ids["a"], 2, -1.0)
    couple(ids["s"], ids["y"], 0.5)
    couple(ids["a"], ids["y"], -0.5)
    couple(ids["y"], ids["c"], -2.0)
    diagonal = np.zeros(dimension)
    diagonal[ids["y"]] = m
    diagonal[ids["c"]] = -10.0
    hamiltonian = sp.coo_matrix((values, (rows, cols)), shape=(dimension, dimension)).tocsr()
    return sp.csr_matrix(hamiltonian + sp.diags(diagonal)), ids


def fidelity_of_pool(hamiltonian: sp.csr_matrix, pool: np.ndarray,
                     ground_state: np.ndarray) -> float:
    """Fidelity of the lowest eigenspace of H projected onto ``pool`` with g."""
    block = hamiltonian[pool][:, pool].toarray()
    return lowest_eigenspace_fidelity(block, ground_state[pool])


def cost_of_order(hamiltonian, order: np.ndarray, ground_state: np.ndarray) -> int | None:
    """
    First K at which the pool ``order[:K]`` gives F >= TARGET.

    No vector on a pool can have more overlap with the ground state than the
    ground-state weight the pool covers, so prefixes below TARGET in covered
    weight are skipped without a diagonalization -- the bound ``SKQD.sweep``
    uses as well.
    """
    covered = np.cumsum(np.abs(ground_state[order]) ** 2)
    for size in np.flatnonzero(covered + 1e-12 >= TARGET) + 1:
        if fidelity_of_pool(hamiltonian, order[:size], ground_state) >= TARGET:
            return int(size)
    return None


# --------------------------------------------------------------------------- #
# Imaginary-time BARK
# --------------------------------------------------------------------------- #

def skip_diagonalization(block, previous_vector=None):
    """Stand-in for ``BARK.lowest_eigenpair``: the selection never reads it."""
    return 0.0, np.zeros(block.shape[0])


class SupportPooled(Exception):
    """Every bitstring of the ground state is pooled, so F = 1 from here on."""


def it_bark_order(hamiltonian, initial: int, tau: float, support=(),
                  stochastic: bool = False, seed: int | None = None) -> np.ndarray:
    """
    The pool of one run, in order of selection, with the diagonalization skipped.

    The run is stopped once every state of ``support`` is pooled. Its selection
    is left untouched up to there, so the order is a prefix of the full run's.
    """
    bark = BARK(hamiltonian, stochastic=stochastic)
    bark.lowest_eigenpair = skip_diagonalization
    bark.subspace_fidelity = lambda block, target: 0.0
    waiting = set(int(state) for state in support)
    if waiting:
        extend = bark.projection.extend

        def watched(states):
            fresh = extend(states)
            waiting.difference_update(int(state) for state in np.atleast_1d(states))
            if not waiting:
                raise SupportPooled
            return fresh

        bark.projection.extend = watched
    if seed is not None:
        np.random.seed(seed)
    try:
        bark.imaginary_time_bark_run(np.zeros(bark.dimension), initial, tau=tau)
    except SupportPooled:
        pass
    return np.array(bark.projection.pool, dtype=np.int64)


def it_bark_scan(m: int, hamiltonian, ids, ground_state, support) -> list[dict]:
    rows = []
    for tau in TAUS:
        order = it_bark_order(hamiltonian, ids["s"], tau, support)
        cost = cost_of_order(hamiltonian, order, ground_state)
        rows.append({"m": m, "dimension": hamiltonian.shape[0], "tau": float(tau),
                     "cost": cost,
                     "y_position": int(np.flatnonzero(order == ids["y"])[0]) + 1})
    return rows


def it_bark_check(m: int, hamiltonian, ids, ground_state, support) -> list[dict]:
    """
    Skipping the diagonalization and stopping early change nothing: the order is
    a prefix of the unmodified run's, and the cost is the same. For the
    stochastic version with the same seed, so the same random stream.
    """
    rows = []
    for stochastic in (False, True):
        for tau in CHECK_TAUS:
            seed = 0 if stochastic else None
            fast = it_bark_order(hamiltonian, ids["s"], tau, support, stochastic, seed)
            # The unmodified run, with its own fidelities against the exact ground state.
            bark = BARK(hamiltonian, stochastic=stochastic)
            if seed is not None:
                np.random.seed(seed)
            sizes, fidelities = bark.imaginary_time_bark_run(ground_state, ids["s"], tau=tau)
            full = np.array(bark.projection.pool, dtype=np.int64)
            hit = np.flatnonzero(fidelities >= TARGET)
            rows.append({"m": m, "tau": tau, "stochastic": stochastic,
                         "same_order": bool(np.array_equal(full[:fast.size], fast)),
                         "cost_fast": cost_of_order(hamiltonian, fast, ground_state),
                         "cost_unmodified": int(sizes[hit[0]]) if hit.size else None})
    return rows


def stochastic_it_bark_runs(task: tuple) -> list[dict]:
    """Stochastic IT-BARK for one (m, tau) and a list of seeds; one process each."""
    m, tau, seeds, ground_state, support, case = task
    warnings.simplefilter("ignore")
    hamiltonian, ids = build_counterexample(m)
    rows = []
    for seed in seeds:
        order = it_bark_order(hamiltonian, ids["s"], tau, support, stochastic=True, seed=seed)
        cost = cost_of_order(hamiltonian, order, ground_state)
        rows.append({"m": m, "case": case, "tau": float(tau), "seed": seed,
                     "cost": np.inf if cost is None else float(cost)})
    return rows


# --------------------------------------------------------------------------- #
# SKQD
# --------------------------------------------------------------------------- #

def skqd_cost(skqd: SKQD, ids, ground_state, t: float, seed: int) -> dict:
    np.random.seed(seed)
    size = skqd.sweep(ids["s"], float(t), N_SHOTS, ground_state, [TARGET],
                      max_iterations=MAX_ITERATIONS)[0]
    return {"seed": seed, "t": float(t),
            "cost": float(size),   # inf if not reached
            "applications": int(skqd.iterations),
            "measurements": int(skqd.iterations) * N_SHOTS,
            "termination": skqd.termination or "target"}


# --------------------------------------------------------------------------- #
# The study
# --------------------------------------------------------------------------- #

def compute() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    it_rows, check_rows, scan_rows, eval_rows, properties = [], [], [], [], []
    states = {}     # m -> (ground state, its support), for the stochastic runs
    for m in M_VALUES:
        start = time.time()
        hamiltonian, ids = build_counterexample(m)
        eigenvalues, eigenvectors = eigh(hamiltonian.toarray())
        ground_state = eigenvectors[:, 0]
        weights = ground_state ** 2
        properties.append({
            "m": m, "dimension": int(hamiltonian.shape[0]),
            "ground_energy": float(eigenvalues[0]),
            "gap": float(eigenvalues[1] - eigenvalues[0]),
            "support": [name for name, index in ids.items() if weights[index] > 1e-20],
            "support_outside_s_a_y_c": float(1.0 - sum(weights[i] for i in ids.values())),
            **{f"weight_{name}": float(weights[index]) for name, index in ids.items()},
        })

        support = np.flatnonzero(weights > 1e-20)
        states[m] = (ground_state, support)
        it_rows += it_bark_scan(m, hamiltonian, ids, ground_state, support)
        if m in CHECK_M:
            check_rows += it_bark_check(m, hamiltonian, ids, ground_state, support)

        skqd = SKQD(hamiltonian, eigenvalues=eigenvalues, eigenvectors=eigenvectors)
        scan = [{"m": m, **skqd_cost(skqd, ids, ground_state, t, seed)}
                for t in T_VALUES for seed in SCAN_SEEDS]
        scan_rows += scan
        means = pd.DataFrame(scan).groupby("t")["cost"].mean()
        chosen = {"best": float(means.idxmin()), "worst": float(means.idxmax())}
        for case, t in chosen.items():
            eval_rows += [{"m": m, "case": case, **skqd_cost(skqd, ids, ground_state, t, seed)}
                          for seed in EVAL_SEEDS]
        print(f"m={m:2d} D={hamiltonian.shape[0]:5d}  SKQD best t={chosen['best']:.3g} "
              f"worst t={chosen['worst']:.3g}  ({time.time() - start:.1f}s)", flush=True)

    # Stochastic IT-BARK: one task per (m, tau), spread over the cores.
    start = time.time()
    with ProcessPoolExecutor() as pool:
        tasks = [(m, tau, list(SCAN_SEEDS), *states[m], "scan")
                 for m in M_VALUES for tau in TAUS]
        stochastic_scan = [row for rows in pool.map(stochastic_it_bark_runs, tasks)
                           for row in rows]
        means = pd.DataFrame(stochastic_scan).groupby(["m", "tau"])["cost"].mean()
        tasks = [(m, tau, list(EVAL_SEEDS), *states[m], case)
                 for m in M_VALUES
                 for case, tau in (("best", means[m].idxmin()), ("worst", means[m].idxmax()))]
        stochastic_eval = [row for rows in pool.map(stochastic_it_bark_runs, tasks)
                           for row in rows]
    for m in M_VALUES:
        print(f"m={m:2d}  stochastic IT-BARK best tau={means[m].idxmin():.3g} "
              f"worst tau={means[m].idxmax():.3g}", flush=True)
    print(f"stochastic IT-BARK took {time.time() - start:.1f}s", flush=True)
    pd.DataFrame(stochastic_scan).drop(columns="case").to_csv(
        RESULTS / "stochastic_it_bark_tau_scan.csv", index=False)
    pd.DataFrame(stochastic_eval).to_csv(RESULTS / "stochastic_it_bark_best_worst.csv",
                                         index=False)

    pd.DataFrame(it_rows).to_csv(RESULTS / "it_bark_tau_scan.csv", index=False)
    pd.DataFrame(scan_rows).to_csv(RESULTS / "skqd_t_scan.csv", index=False)
    pd.DataFrame(eval_rows).to_csv(RESULTS / "skqd_best_worst.csv", index=False)
    pd.DataFrame(check_rows).to_csv(RESULTS / "it_bark_check.csv", index=False)

    summary = {
        "target_fidelity": TARGET,
        "it_bark": {"taus": [float(TAUS[0]), float(TAUS[-1]), len(TAUS)],
                    "stochastic_scan_seeds": len(SCAN_SEEDS),
                    "stochastic_evaluation_seeds": len(EVAL_SEEDS)},
        "skqd": {"t_values": [float(T_VALUES[0]), float(T_VALUES[-1]), len(T_VALUES)],
                 "shots_per_application": N_SHOTS, "max_applications": MAX_ITERATIONS,
                 "scan_seeds": len(SCAN_SEEDS), "evaluation_seeds": len(EVAL_SEEDS)},
        "hamiltonian": properties,
        "checks": {
            "it_bark_same_selection_without_diagonalization":
                all(row["same_order"] for row in check_rows if not row["stochastic"]),
            "it_bark_cost_matches_unmodified_run":
                all(row["cost_fast"] == row["cost_unmodified"]
                    for row in check_rows if not row["stochastic"]),
            "stochastic_it_bark_same_selection_without_diagonalization":
                all(row["same_order"] for row in check_rows if row["stochastic"]),
            "stochastic_it_bark_cost_matches_unmodified_run":
                all(row["cost_fast"] == row["cost_unmodified"]
                    for row in check_rows if row["stochastic"]),
            "stochastic_it_bark_runs_not_reaching_target":
                int(sum(np.isinf(row["cost"]) for row in stochastic_scan + stochastic_eval)),
            "skqd_runs_not_reaching_target":
                int(sum(np.isinf(row["cost"]) for row in scan_rows + eval_rows)),
        },
        "curves": curves().to_dict(orient="records"),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                          encoding="utf-8")
    print(json.dumps(summary["checks"], indent=2))


def curves() -> pd.DataFrame:
    """The six curves: per m, the cost (mean, median and band) and the time step behind it."""
    it = pd.read_csv(RESULTS / "it_bark_tau_scan.csv")
    evaluation = pd.read_csv(RESULTS / "skqd_best_worst.csv")
    stochastic = pd.read_csv(RESULTS / "stochastic_it_bark_best_worst.csv")
    rows = []
    for m, group in it.groupby("m"):
        for case, pick in (("best", group["cost"].idxmin()), ("worst", group["cost"].idxmax())):
            row = group.loc[pick]
            rows.append({"method": "IT-BARK", "case": case, "m": int(m),
                         "time_step": float(row["tau"]), "mean": float(row["cost"]),
                         "median": float(row["cost"]),
                         "low": float(row["cost"]), "high": float(row["cost"]),
                         "dimension": int(row["dimension"]),
                         "same_cost_for_every_tau": bool(group["cost"].nunique() == 1)})
    for (m, case), group in stochastic.groupby(["m", "case"]):
        cost = group["cost"].to_numpy(dtype=float)
        rows.append({"method": "Stochastic IT-BARK", "case": case, "m": int(m),
                     "time_step": float(group["tau"].iloc[0]),
                     "mean": float(np.mean(cost)), "median": float(np.median(cost)),
                     "low": float(np.quantile(cost, BAND[0])),
                     "high": float(np.quantile(cost, BAND[1])),
                     "not_reached": int(np.isinf(cost).sum())})
    for (m, case), group in evaluation.groupby(["m", "case"]):
        cost = group["cost"].to_numpy(dtype=float)
        rows.append({"method": "SKQD", "case": case, "m": int(m),
                     "time_step": float(group["t"].iloc[0]),
                     "mean": float(np.mean(cost)),
                     "median": float(np.median(cost)),
                     "low": float(np.quantile(cost, BAND[0])),
                     "high": float(np.quantile(cost, BAND[1])),
                     "median_measurements": float(group["measurements"].median()),
                     "not_reached": int(np.isinf(cost).sum())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #

def plot() -> Path:
    data = curves()
    paper.apply_style()
    fig, ax = plt.subplots(figsize=(0.7 * paper.TEXT_WIDTH, paper.INFIDELITY_HEIGHT + 1.4),
                           layout="constrained")
    styles = {
        ("IT-BARK", "best"): (IT_BARK_COLOUR, "D", "-", IT_BARK_COLOUR, r"IT-BARK, best $\tau$"),
        ("IT-BARK", "worst"): (IT_BARK_COLOUR, "D", "--", "white", r"IT-BARK, worst $\tau$"),
        ("Stochastic IT-BARK", "best"): (STOCHASTIC_IT_BARK_COLOUR, "o", "-",
                                         STOCHASTIC_IT_BARK_COLOUR,
                                         r"Stochastic IT-BARK, best $\tau$"),
        ("Stochastic IT-BARK", "worst"): (STOCHASTIC_IT_BARK_COLOUR, "o", "--", "white",
                                          r"Stochastic IT-BARK, worst $\tau$"),
        ("SKQD", "best"): (SKQD_COLOUR, "s", "-", SKQD_COLOUR, r"SKQD, best $t$"),
        ("SKQD", "worst"): (SKQD_COLOUR, "s", "--", "white", r"SKQD, worst $t$"),
    }
    for (method, case), (colour, marker, linestyle, face, label) in styles.items():
        rows = data[(data["method"] == method) & (data["case"] == case)].sort_values("m")
        # The worst-tau markers are drawn larger, so they ring the best-tau ones
        # where the two curves coincide.
        size = 5.5 if (method, case) == ("IT-BARK", "worst") else 3.5
        ax.plot(rows["m"], rows["mean"], color=colour, marker=marker, linestyle=linestyle,
                linewidth=1.2, markersize=size, markerfacecolor=face, markeredgecolor=colour,
                label=label, zorder=2 if case == "worst" else 3)
        if method != "IT-BARK":     # the sampling protocols: 10-90 % of the runs
            ax.fill_between(rows["m"], rows["low"], rows["high"], color=colour,
                            alpha=paper.BAND_ALPHA, linewidth=0)
    paper.style(ax)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(numticks=6))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(r"Tree depth $m$")
    ax.set_ylabel(r"Bitstrings $K$ for $F \geq 1-10^{-10}$")
    handles, labels = ax.get_legend_handles_labels()
    # Filled column by column: one protocol per column, best above worst.
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    output = HERE / "cost_scaling.png"
    for target in (output, output.with_suffix(".pdf")):
        fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plot-only", action="store_true",
                        help="redraw the figure from the CSVs in results/")
    arguments = parser.parse_args()
    if not arguments.plot_only:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # BARK's complex-to-real casts
            compute()
    print(plot())


if __name__ == "__main__":
    main()
