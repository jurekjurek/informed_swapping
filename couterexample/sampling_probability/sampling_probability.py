"""
How likely is each protocol to sample the one bitstring the ground state needs?

Hypothesis: stochastic BARK does not get stuck like deterministic BARK, but it
is still worse than SKQD on the counterexamples because the probability it gives
the one necessary bitstring is smaller than SKQD's.

Two Hamiltonians, both from the parent folder, each with one *key* bitstring:

* ``transverse_field``: ``-0.5 X_0 + sum_{i=1}^9 (81 |1><1|_i - X_i)`` from
  ``counterexample.py``, started in |0>^10. The key is |0...01> (qubit 0
  flipped): every state with F > 1/2 needs it.
* ``energy_bark_m9``: the sparse m = 9 Hamiltonian of
  ``energy_bark_counterexample``, started in s. The ground state sits on
  {s, a, y, d, c}; the key is c, which carries 69 % of it, so every state with
  F > 1/2 needs it. BARK can reach c only along s -> y -> d -> c, so the
  dimensions at which y and d enter are recorded as well.

What is measured, all with the repository's own, unmodified implementations:

* Stochastic BARK (``BARK(..., stochastic=True)``, energy, amplitude and
  imaginary-time rule):
  ``np.random.choice`` is wrapped while a run is going, and every call -- which
  is BARK's selection of the next state -- records the probability the key got.
  - *Unmodified runs* stop once the key (and, for the m = 9 case, y and d) is
    pooled, and give the dimension K at which the key enters the subspace.
    Their first seeds are the parent folder's seeds, whose fidelity must reach
    the parent's threshold exactly when the key enters.
  - *Key-excluded runs* draw from the same distribution with the key removed,
    so the run continues exactly as one that has not found the key yet. They
    give the probability p_t at every step t, without the thinning of the
    unmodified runs, and 1 - <prod_{t<K} (1 - p_t)> is then the probability that
    the key is in a subspace of dimension K; this is checked against the
    unmodified runs.
  The exact diagonalization of the projected block is skipped: it is only a
  metric, the selection never reads it. ``checks`` in the summary verifies that
  the selected states are identical with and without it.
* SKQD: per shot, the key's probability |<key|U(t)^k|b_0>|^2 from
  ``SKQD._trajectory``; per step (one application of U with n shots),
  1 - (1 - p_k)^n. The dimension at which the key enters comes from SKQD's own
  ``_draw`` and pool; for the parent folder's seed, with the very samples of
  its ``full_skqd_run``.

Run from the repository root (writes only into this folder):

    PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg python couterexample/sampling_probability/sampling_probability.py
    PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg python couterexample/sampling_probability/sampling_probability.py --plot-only
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import time
import warnings

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd
import scipy.sparse as sp
from qiskit.quantum_info import SparsePauliOp

HERE = Path(__file__).resolve().parent
COUNTEREXAMPLE = HERE.parent
REPO_ROOT = COUNTEREXAMPLE.parent
for path in (REPO_ROOT, COUNTEREXAMPLE, COUNTEREXAMPLE / "energy_bark_counterexample"):
    sys.path.insert(0, str(path))

from BARK import BARK  # noqa: E402
from SKQD import SKQD  # noqa: E402
import PaperFigures as paper  # noqa: E402
from counterexample_plots import STYLES  # noqa: E402
from hamiltonian_10qubit import make_counterexample  # noqa: E402

RESULTS = HERE / "results"
N_QUBITS = 10
DIMENSION = 2**N_QUBITS

# Seeds per stochastic BARK variant, for each of the two kinds of run.
UNMODIFIED_RUNS = 1000
EXCLUDED_RUNS = 1000
EXCLUDED_SEED_OFFSET = 100_000
SKQD_RUNS = 1000
SKQD_STEPS = 12          # applications of U(t) shown and allowed per SKQD run
BAND = (0.1, 0.9)        # quantiles of the band around the mean p_t
PROBABILITY_FLOOR = 1e-6  # where p_t = 0 is drawn on the log axis

RUNNERS = {"Energy-BARK": BARK.full_bark_run,
           "Amplitude-BARK": BARK.simplified_bark_run,
           "Imaginary-Time BARK": BARK.imaginary_time_bark_run}


@dataclass
class Case:
    name: str
    title: str
    hamiltonian: sp.csr_matrix
    initial: int
    key: int
    key_label: str
    skqd_t: float
    skqd_shots: int
    skqd_seed: int               # seed of the run in the parent folder
    skqd_first_pool: int         # its pool size after the first application of U
    bark_first_seed: int         # first stochastic seed in the parent folder
    max_pool_size: int
    existing: dict               # method -> CSV of the parent folder's stochastic runs
    parent_threshold: float      # fidelity the parent runs reach once the key is pooled
    tracked: dict = field(default_factory=dict)   # further bitstrings, name -> index


def transverse_field_case() -> Case:
    """The Hamiltonian of ``counterexample.py``, built exactly as it builds it."""
    penalty = 81.0

    def pauli_on(qubit: int, letter: str) -> str:
        label = ["I"] * N_QUBITS
        label[N_QUBITS - 1 - qubit] = letter
        return "".join(label)

    terms = [(pauli_on(0, "X"), -0.5)]
    for qubit in range(1, N_QUBITS):
        terms.extend([("I" * N_QUBITS, penalty / 2.0),
                      (pauli_on(qubit, "Z"), -penalty / 2.0),
                      (pauli_on(qubit, "X"), -1.0)])
    hamiltonian = SparsePauliOp.from_list(terms).simplify(atol=1e-12)
    return Case(
        name="transverse_field",
        title=r"$-X_0/2+\Sigma_{i\geq1}(81\,|1\rangle\langle1|_i-X_i)$",
        hamiltonian=sp.csr_matrix(hamiltonian.to_matrix(sparse=True).real),
        initial=0, key=1, key_label=r"Key $|0\cdots01\rangle$",
        skqd_t=0.5, skqd_shots=128, skqd_seed=17, skqd_first_pool=4,
        bark_first_seed=18, max_pool_size=DIMENSION,
        existing={"csv": COUNTEREXAMPLE / "fidelity.csv"},
        parent_threshold=0.995,     # the target of counterexample.py
    )


def energy_bark_case() -> Case:
    """The m = 9 Hamiltonian of ``energy_bark_counterexample``."""
    hamiltonian, ids = make_counterexample(m=9, U=20 * 9**2, embed_qubits=True)
    results = COUNTEREXAMPLE / "energy_bark_counterexample" / "results_m9"
    return Case(
        name="energy_bark_m9",
        title=r"Sparse $m=9$ example (energy_bark_counterexample)",
        hamiltonian=hamiltonian,
        initial=ids["s"], key=ids["c"], key_label=r"Key $c$",
        skqd_t=1.5, skqd_shots=200, skqd_seed=13, skqd_first_pool=5,
        bark_first_seed=14, max_pool_size=(1 << 9) + 4,
        existing={"Stochastic Energy-BARK": results / "stochastic_bark_fidelity.csv",
                  "Stochastic Amplitude-BARK":
                      results / "stochastic_amplitude_bark_fidelity.csv",
                  "Stochastic Imaginary-Time BARK":
                      results / "stochastic_imaginary_time_bark_fidelity.csv"},
        parent_threshold=0.5 + 1e-10,   # c carries 69 % of the ground state
        tracked={"y": ids["y"], "d": ids["d"]},
    )


# --------------------------------------------------------------------------- #
# Stochastic BARK, observed through its call of np.random.choice
# --------------------------------------------------------------------------- #

_numpy_choice = np.random.choice


class KeyForced(Exception):
    """Key-excluded run: the key is the only state left with non-zero weight."""


class AllFound(Exception):
    """
    Unmodified run: every bitstring it waits for has been selected. Raised
    before BARK pools the last of them, which is therefore carried along.
    """

    def __init__(self, state: int):
        super().__init__(state)
        self.state = state


@contextmanager
def observe_selection(key: int, exclude_key: bool = False, stop_after=()):
    """
    Wrap ``np.random.choice`` for one BARK run and record, for every selection,
    ``(frontier size, probability of the key)``.

    ``exclude_key`` draws with the key's weight set to zero (renormalized), the
    distribution of a run that has not selected the key yet. Otherwise the call
    is passed on unchanged, so the random stream is that of the unmodified run;
    the run is stopped once every state in ``stop_after`` has been selected.
    """
    record = []
    waiting = set(int(state) for state in stop_after)

    def choice(states, *args, p=None, **kwargs):
        candidates = np.asarray(states)
        weights = (np.full(candidates.size, 1.0 / candidates.size) if p is None
                   else np.asarray(p, dtype=float))
        where = np.flatnonzero(candidates == key)
        probability = float(weights[where[0]]) if where.size else 0.0
        record.append((candidates.size, probability))
        if exclude_key and where.size:
            remaining = weights.copy()
            remaining[where[0]] = 0.0
            if not remaining.sum() > 0.0:
                raise KeyForced
            return _numpy_choice(states, p=remaining / remaining.sum())
        selected = _numpy_choice(states, *args, p=p, **kwargs)
        waiting.discard(int(selected))
        if stop_after and not waiting:
            raise AllFound(int(selected))
        return selected

    np.random.choice = choice
    try:
        yield record
    finally:
        np.random.choice = _numpy_choice


def skip_diagonalization(block, previous_vector=None):
    """Stand-in for ``BARK.lowest_eigenpair``: the selection never reads it."""
    return 0.0, np.zeros(block.shape[0])


def bark_run(case: Case, method: str, seed: int | None, stochastic: bool = True,
             exclude_key: bool = False, stop_after=(), diagonalize: bool = False,
             max_pool_size: int | None = None):
    """One run; returns (pool in order of selection, record, run ended by KeyForced)."""
    bark = BARK(case.hamiltonian, stochastic=stochastic)
    if not diagonalize:
        bark.lowest_eigenpair = skip_diagonalization
        bark.subspace_fidelity = lambda block, target: 0.0
    if seed is not None:
        np.random.seed(seed)
    forced, last = False, []
    with observe_selection(case.key, exclude_key, stop_after) as record:
        try:
            RUNNERS[method](bark, correct_state=np.zeros(bark.dimension),
                            initial_state_index=case.initial,
                            max_pool_size=max_pool_size or case.max_pool_size)
        except KeyForced:
            forced = True
        except AllFound as stop:
            last = [stop.state]
    return np.append(bark.projection.pool, last).astype(np.int64), record, forced


def entry_dimension(pool: np.ndarray, state: int) -> int | None:
    """Subspace dimension K at which ``state`` was pooled (its position + 1)."""
    found = np.flatnonzero(pool == state)
    return int(found[0]) + 1 if found.size else None


# --------------------------------------------------------------------------- #
# SKQD
# --------------------------------------------------------------------------- #

def skqd_distributions(case: Case) -> list:
    """The shot distributions |U(t)^k b_0|^2, k = 1..SKQD_STEPS, from SKQD itself."""
    trajectory = SKQD(case.hamiltonian)._trajectory(case.initial, case.skqd_t)
    return [np.array(next(trajectory)) for _ in range(SKQD_STEPS)]


def skqd_run(case: Case, seed: int, skqd: SKQD | None = None,
             distributions: list | None = None) -> dict:
    """
    SKQD's sampling loop, stopped once the key is pooled.

    Without ``skqd`` and ``distributions`` it is seeded, constructed and evolved
    in the order of the parent scripts and ``full_skqd_run`` -- the set-up of
    the time evolution draws from the global stream too -- so the parent seed
    gives the parent run's very samples. That set-up is expensive for the m = 9
    Hamiltonian, so the other seeds share one instance and its distributions.
    """
    np.random.seed(seed)
    skqd = SKQD(case.hamiltonian) if skqd is None else skqd
    projection = skqd.projection
    projection.reset()
    projection.extend([case.initial])
    source = (skqd._trajectory(case.initial, case.skqd_t) if distributions is None
              else iter(distributions))
    result = {"seed": seed, "first_pool": None, "entry_dimension": None, "entry_step": None}
    for step in range(1, SKQD_STEPS + 1):
        projection.extend(skqd._draw(next(source), case.skqd_shots))
        if step == 1:
            result["first_pool"] = int(projection.size)
        if np.any(projection.pool == case.key):
            result["entry_dimension"] = int(projection.size)
            result["entry_step"] = step
            break
    return result


# --------------------------------------------------------------------------- #
# The study
# --------------------------------------------------------------------------- #

def existing_crossings(case: Case, method: str) -> dict:
    """First dimension with F >= the parent threshold, per seed of the parent runs."""
    if "csv" in case.existing:
        data = pd.read_csv(case.existing["csv"])
        data = data[data["method"] == method].rename(columns={"subspace_dim": "D"})
    else:
        data = pd.read_csv(case.existing[method])
    above = data[data["fidelity"] >= case.parent_threshold]
    return above.groupby("seed")["D"].min().astype(int).to_dict()


def study_case(case: Case) -> dict:
    """Run everything for one Hamiltonian; return the tables and the checks."""
    per_step_rows, entry_rows, checks = [], [], {}

    # SKQD: per-shot and per-step probability of the key, and where it enters.
    distributions = skqd_distributions(case)
    skqd_rows = []
    for step, probabilities in enumerate(distributions, start=1):
        per_shot = float(probabilities[case.key])
        skqd_rows.append({"case": case.name, "step": step, "per_shot": per_shot,
                          "per_step": 1.0 - (1.0 - per_shot) ** case.skqd_shots,
                          "shots": case.skqd_shots})
    shared = SKQD(case.hamiltonian)
    skqd_results = [skqd_run(case, seed, shared, distributions)
                    for seed in range(case.skqd_seed, case.skqd_seed + SKQD_RUNS)]
    entry_rows.extend({"case": case.name, "method": "SKQD", "seed": r["seed"],
                       "bitstring": "key", "entry_dimension": r["entry_dimension"],
                       "entry_step": r["entry_step"]} for r in skqd_results)
    checks["SKQD: parent seed gives the parent's first pool size"] = (
        skqd_run(case, case.skqd_seed)["first_pool"] == case.skqd_first_pool)

    for method in RUNNERS:
        stochastic_name = f"Stochastic {method}"

        # Deterministic BARK, for reference: the dimension at which it pools the key.
        pool, _, _ = bark_run(case, method, seed=None, stochastic=False)
        for name, state in {"key": case.key, **case.tracked}.items():
            entry_rows.append({"case": case.name, "method": method, "seed": None,
                               "bitstring": name,
                               "entry_dimension": entry_dimension(pool, state),
                               "entry_step": None})

        # Skipping the diagonalization does not change what is selected.
        seed = case.bark_first_seed
        with_ed, _, _ = bark_run(case, method, seed, diagonalize=True, max_pool_size=200)
        without_ed, _, _ = bark_run(case, method, seed, max_pool_size=200)
        checks[f"{stochastic_name}: same selection without diagonalization"] = bool(
            np.array_equal(with_ed, without_ed))

        # Unmodified runs: where the key enters, and p_t along the way.
        seeds = range(case.bark_first_seed, case.bark_first_seed + UNMODIFIED_RUNS)
        stop_after = [case.key, *case.tracked.values()]
        unmodified = {}
        for seed in seeds:
            pool, _, _ = bark_run(case, method, seed, stop_after=stop_after)
            unmodified[seed] = {name: entry_dimension(pool, state)
                                for name, state in {"key": case.key, **case.tracked}.items()}
            entry_rows.extend({"case": case.name, "method": stochastic_name, "seed": seed,
                               "bitstring": name, "entry_dimension": value,
                               "entry_step": None if value is None else value - 1}
                              for name, value in unmodified[seed].items())

        # The parent folder's runs used the same seeds (with the diagonalization):
        # their fidelity must reach the threshold exactly when the key enters.
        crossings = existing_crossings(case, stochastic_name)
        compared = [seed for seed in crossings if seed in unmodified]
        checks[f"{stochastic_name}: parent seeds compared"] = len(compared)
        checks[f"{stochastic_name}: fraction of parent seeds with "
               f"F >= {case.parent_threshold:.3g} exactly when the key enters"] = float(
            np.mean([crossings[s] == unmodified[s]["key"] for s in compared]))

        # Key-excluded runs: p_t at every step.
        excluded = []
        for seed in range(EXCLUDED_SEED_OFFSET + case.bark_first_seed,
                          EXCLUDED_SEED_OFFSET + case.bark_first_seed + EXCLUDED_RUNS):
            _, record, forced = bark_run(case, method, seed, exclude_key=True)
            probabilities = np.array([probability for _, probability in record])
            if forced:
                probabilities[-1] = 1.0
            excluded.append((probabilities, np.array([size for size, _ in record])))
        checks[f"{stochastic_name}: NaN probabilities"] = int(
            sum(np.isnan(p).sum() for p, _ in excluded))

        steps = max(p.size for p, _ in excluded)
        table = np.full((len(excluded), steps), np.nan)
        frontier = np.full((len(excluded), steps), np.nan)
        survival = np.zeros((len(excluded), steps + 1))
        for row, (probabilities, sizes) in enumerate(excluded):
            table[row, :probabilities.size] = probabilities
            frontier[row, :sizes.size] = sizes
            survival[row, 0] = 1.0
            survival[row, 1:probabilities.size + 1] = np.cumprod(1.0 - probabilities)
            survival[row, probabilities.size + 1:] = survival[row, probabilities.size]

        # P(key pooled at dimension K): estimate from the excluded runs, and the
        # fraction of unmodified runs, for K = 1..steps + 1.
        dimensions = np.arange(1, steps + 2)
        estimate = 1.0 - survival.mean(axis=0)
        entries = np.array([v["key"] if v["key"] is not None else np.inf
                            for v in unmodified.values()])
        empirical = (entries[None, :] <= dimensions[:, None]).mean(axis=1)
        checks[f"{stochastic_name}: max |estimate - unmodified fraction|"] = float(
            np.max(np.abs(estimate - empirical)))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns at the end
            low, high = np.nanquantile(table, BAND, axis=0)
            per_step_rows.extend({
                "case": case.name, "method": stochastic_name, "step": step + 1,
                "dimension_before": step + 1,
                "runs": int(np.sum(~np.isnan(table[:, step]))),
                "median": float(np.nanmedian(table[:, step])),
                "mean": float(np.nanmean(table[:, step])),
                "low": float(low[step]), "high": float(high[step]),
                "median_frontier": float(np.nanmedian(frontier[:, step])),
                "key_pooled_estimate": float(estimate[step + 1]),
                "key_pooled_unmodified": float(empirical[step + 1]),
            } for step in range(steps))

    return {"per_step": per_step_rows, "entries": entry_rows, "skqd": skqd_rows,
            "checks": checks}


def describe(entries: pd.DataFrame, case: Case, bitstring: str = "key") -> dict:
    """Median and range of the dimension at which ``bitstring`` enters, per method."""
    summary = {}
    for method, group in entries[(entries["case"] == case.name)
                                 & (entries["bitstring"] == bitstring)].groupby("method", sort=False):
        values = group["entry_dimension"].dropna().to_numpy()
        if len(group) == 1:
            summary[method] = None if values.size == 0 else int(values[0])
            continue
        summary[method] = {"median": float(np.median(values)),
                           "q10": float(np.quantile(values, 0.1)),
                           "q90": float(np.quantile(values, 0.9)),
                           "min": int(values.min()), "max": int(values.max()),
                           "runs_with_it": int(values.size), "runs": int(len(group))}
    return summary


def compute() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    per_step, entries, skqd, summary = [], [], [], {"cases": {}}
    for case in (transverse_field_case(), energy_bark_case()):
        start = time.time()
        with warnings.catch_warnings():
            # BARK's own numerics (complex casts, 0/0 coefficients of candidates
            # that are never selected); counted in the checks where they matter.
            warnings.simplefilter("ignore")
            result = study_case(case)
        per_step += result["per_step"]
        entries += result["entries"]
        skqd += result["skqd"]
        steps = pd.DataFrame(result["per_step"])
        first = steps[steps["step"] == 1].set_index("method")
        summary["cases"][case.name] = {
            "key_bitstring": int(case.key),
            "initial_bitstring": int(case.initial),
            "skqd": {"t": case.skqd_t, "shots_per_step": case.skqd_shots,
                     "per_shot_probability_step_1": result["skqd"][0]["per_shot"],
                     "per_step_probability_step_1": result["skqd"][0]["per_step"]},
            "stochastic_bark_probability_step_1": first["mean"].to_dict(),
            "key_entry_dimension": describe(pd.DataFrame(result["entries"]), case),
            # BARK only (SKQD samples the key directly): where the path to it opens.
            **{f"{name}_entry_dimension": describe(pd.DataFrame(result["entries"]), case, name)
               for name in case.tracked},
            "checks": result["checks"],
            "seconds": round(time.time() - start, 1),
        }
        print(case.name, json.dumps(summary["cases"][case.name], indent=2))
    summary["runs"] = {"unmodified_per_variant": UNMODIFIED_RUNS,
                       "key_excluded_per_variant": EXCLUDED_RUNS,
                       "skqd": SKQD_RUNS, "band_quantiles": list(BAND)}
    pd.DataFrame(per_step).to_csv(RESULTS / "bark_key_probability_per_step.csv", index=False)
    pd.DataFrame(entries).to_csv(RESULTS / "key_entry_dimension.csv", index=False)
    pd.DataFrame(skqd).to_csv(RESULTS / "skqd_key_probability_per_step.csv", index=False)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                          encoding="utf-8")


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #

def entry_curve(values: np.ndarray, largest: int) -> tuple[np.ndarray, np.ndarray]:
    """Fraction of runs with the key pooled at dimension K = 1..largest."""
    dimensions = np.arange(1, largest + 1)
    values = np.where(np.isnan(values), np.inf, values)
    return dimensions, (values[None, :] <= dimensions[:, None]).mean(axis=1)


def plot() -> Path:
    per_step = pd.read_csv(RESULTS / "bark_key_probability_per_step.csv")
    entries = pd.read_csv(RESULTS / "key_entry_dimension.csv")
    skqd = pd.read_csv(RESULTS / "skqd_key_probability_per_step.csv")
    cases = [transverse_field_case(), energy_bark_case()]

    paper.apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(paper.TEXT_WIDTH, 2 * paper.INFIDELITY_HEIGHT + 1.6),
                             layout="constrained")
    skqd_colour = STYLES["SKQD"][0]
    for row, case in enumerate(cases):
        left, right = axes[row]
        steps = per_step[per_step["case"] == case.name]
        for method in (f"Stochastic {name}" for name in RUNNERS):
            colour, marker, linestyle = STYLES[method]
            rows = steps[steps["method"] == method]
            clip = lambda v: np.clip(v, PROBABILITY_FLOOR, 1.0)  # noqa: E731
            left.plot(rows["step"], clip(rows["mean"]), color=colour, linestyle=linestyle,
                      linewidth=1.2, marker=marker, markersize=2.5, markevery=0.05,
                      label=method)
            left.fill_between(rows["step"], clip(rows["low"]), clip(rows["high"]),
                              color=colour, alpha=paper.BAND_ALPHA, linewidth=0)
        rows = skqd[skqd["case"] == case.name]
        shots = int(rows["shots"].iloc[0])
        left.plot(rows["step"], np.clip(rows["per_step"], PROBABILITY_FLOOR, 1), color=skqd_colour,
                  linestyle="--", linewidth=1.2, marker="s", markersize=2.5,
                  label="SKQD")
        left.plot(rows["step"], np.clip(rows["per_shot"], PROBABILITY_FLOOR, 1), color=skqd_colour,
                  linestyle=":", linewidth=1.2, marker="s", markersize=2.5,
                  markerfacecolor="white", label="SKQD, per shot")
        paper.style(left)
        left.set_xscale("log")
        left.set_yscale("log")
        left.set_ylim(PROBABILITY_FLOOR / 2, 2.0)
        # A probability of exactly 0 (the key not on BARK's frontier) is drawn
        # at the floor, which is labelled as 0 and set off by a thin line.
        left.set_yticks([PROBABILITY_FLOOR, 1e-4, 1e-2, 1.0],
                        ["0", r"$10^{-4}$", r"$10^{-2}$", r"$10^{0}$"])
        left.yaxis.set_minor_locator(NullLocator())
        left.axhline(PROBABILITY_FLOOR * 3, color=paper.MUTED_INK, linewidth=0.5,
                     linestyle=(0, (1, 2)), zorder=1)
        left.set_ylabel("P(step selects key)")
        left.set_title(case.title, loc="left", fontsize=8)

        # Right: probability that the key is in the subspace, against K / 2^N.
        case_entries = entries[(entries["case"] == case.name) & (entries["bitstring"] == "key")]
        largest = int(steps["step"].max()) + 1
        for method, (colour, marker, linestyle) in STYLES.items():
            values = case_entries[case_entries["method"] == method]["entry_dimension"]
            if values.empty:
                continue
            dimensions, fraction = entry_curve(values.to_numpy(dtype=float), largest)
            right.plot(dimensions / DIMENSION, fraction, color=colour, linestyle=linestyle,
                       linewidth=1.2, marker=marker, markersize=2.5, markevery=0.05,
                       drawstyle="steps-post", label=method,
                       zorder=3 if method == "SKQD" else 2)
        paper.style(right)
        right.set_xscale("log")
        right.set_xlim(1.0 / DIMENSION / 1.3, largest / DIMENSION * 1.3)
        right.set_ylim(-0.04, 1.04)
        right.set_ylabel("P(key in subspace)")
        right.set_title(f"{case.key_label}; SKQD with {shots} shots per step",
                        loc="left", fontsize=8)

    axes[1, 0].set_xlabel(r"Step (BARK: one state, SKQD: one $U(t)$ with all shots)")
    axes[1, 1].set_xlabel(r"Bitstrings $K/2^N$")

    # One legend for both columns, in the parent folder's order.
    handles = {}
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    order = [*STYLES, "SKQD, per shot"]
    labels = [label for label in order if label in handles]
    fig.legend([handles[label] for label in labels], labels, loc="outside upper center",
               ncol=4, frameon=False)

    output = HERE / "key_sampling_probability.png"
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
        compute()
    print(plot())


if __name__ == "__main__":
    main()
