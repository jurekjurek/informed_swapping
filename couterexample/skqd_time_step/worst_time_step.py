"""
The parent folders' plots, with SKQD at its worst time step instead of its best.

Only SKQD is rerun, with the parent scripts' seed, shots and iteration cap; only
t changes. The BARK curves are read from the parent folders' CSVs.

* Top-level counterexample (``../counterexample.py``, t = 0.5 there): t = 2 pi.
  Qubit 0 makes full turns between the snapshots, so the bitstring with qubit 0
  flipped -- half of the ground state -- is never sampled.
* m = 9 example (``../energy_bark_counterexample``, t = 1.5 there): t = 0.005,
  the worst t found in a scan of (0, 20]. No t there makes SKQD need more than
  about 5 bitstrings; a small t only makes it apply U(t) more often.

Run from the repository root (writes only into this folder):

    PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg python couterexample/skqd_time_step/worst_time_step.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COUNTEREXAMPLE = HERE.parent
for path in (COUNTEREXAMPLE.parent, COUNTEREXAMPLE, COUNTEREXAMPLE / "energy_bark_counterexample",
             COUNTEREXAMPLE / "sampling_probability"):
    sys.path.insert(0, str(path))

from SKQD import SKQD  # noqa: E402
from PaperFigures import MUTED_INK  # noqa: E402
from counterexample_plots import comparison_figure, save_figure, with_initial_point  # noqa: E402
from hamiltonian_10qubit import make_counterexample  # noqa: E402
from repo_implementation_comparison import exact_ground_state  # noqa: E402
from sampling_probability import transverse_field_case  # noqa: E402

DIMENSION = 2**10
WORST_T = {"top-level": 2 * np.pi, "m9": 0.005}


def skqd_run(hamiltonian, initial, ground_state, t, shots, seed, **limits):
    """The parent scripts' SKQD call, at time step t."""
    np.random.seed(seed)
    skqd = SKQD(hamiltonian)
    sizes, fidelities = skqd.full_skqd_run(initial_state_index=initial, t=t, n_shots=shots,
                                           correct_state=ground_state, **limits)
    print(f"  SKQD at t = {t:.6g}: {skqd.iterations} applications of U(t), "
          f"stopped by {skqd.termination}, final K = {skqd.projection.size}, "
          f"final F = {fidelities[-1] if len(fidelities) else float('nan'):.4f}")
    return with_initial_point(sizes, fidelities, abs(ground_state[initial]) ** 2)


def top_level() -> None:
    """``../counterexample.py``: seed 17, 128 shots, at most 12 applications."""
    print("top-level counterexample")
    hamiltonian = transverse_field_case().hamiltonian      # built as counterexample.py builds it
    ground_state = np.linalg.eigh(hamiltonian.toarray())[1][:, 0]
    runs = {}
    data = pd.read_csv(COUNTEREXAMPLE / "fidelity.csv")
    for (method, _), group in data[data["method"] != "SKQD"].groupby(["method", "seed"],
                                                                     dropna=False, sort=False):
        runs.setdefault(method, []).append((group["subspace_dim"].to_numpy(),
                                            group["fidelity"].to_numpy()))
    runs["SKQD"] = [skqd_run(hamiltonian, 0, ground_state, WORST_T["top-level"], shots=128,
                             seed=17, max_pool_size=DIMENSION, max_iterations=12)]

    fig, axis = comparison_figure(runs, DIMENSION, quantity="fidelity")
    sector = (DIMENSION // 2) / DIMENSION
    axis.axvline(sector, color=MUTED_INK, linestyle="--", linewidth=0.8, zorder=1)
    axis.text(sector / 1.08, 0.15, f"{DIMENSION // 2} states\nwith qubit 0 = 0",
              ha="right", va="center", color=MUTED_INK, fontsize=7)
    save_figure(fig, HERE / "comparison_worst_t.png")
    fig, _ = comparison_figure(runs, DIMENSION)
    save_figure(fig, HERE / "infidelity_vs_bitstrings_worst_t.png")


def m9() -> None:
    """``../energy_bark_counterexample/repo_implementation_comparison.py``: seed 13, 200 shots."""
    print("m = 9 example")
    hamiltonian, ids = make_counterexample(m=9, U=20 * 9**2, embed_qubits=True)
    _, ground_state = exact_ground_state(9, hamiltonian.shape[0], ids)
    results = COUNTEREXAMPLE / "energy_bark_counterexample" / "results_m9"
    runs = {}
    for method, filename in {"Energy-BARK": "bark_fidelity.csv",
                             "Stochastic Energy-BARK": "stochastic_bark_fidelity.csv",
                             "Amplitude-BARK": "amplitude_bark_fidelity.csv",
                             "Stochastic Amplitude-BARK": "stochastic_amplitude_bark_fidelity.csv",
                             "Imaginary-Time BARK": "imaginary_time_bark_fidelity.csv",
                             "Stochastic Imaginary-Time BARK":
                                 "stochastic_imaginary_time_bark_fidelity.csv"}.items():
        data = pd.read_csv(results / filename)
        groups = data.groupby("seed") if "seed" in data else [(None, data)]
        runs[method] = [(g["D"].to_numpy(), g["fidelity"].to_numpy()) for _, g in groups]
    runs["SKQD"] = [skqd_run(hamiltonian, ids["s"], ground_state, WORST_T["m9"], shots=200,
                             seed=13, max_pool_size=(1 << 9) + 4, max_iterations=10_000)]

    fig, _ = comparison_figure(runs, DIMENSION)
    save_figure(fig, HERE / "m9_infidelity_vs_bitstrings_worst_t.png")


if __name__ == "__main__":
    top_level()
    m9()
