"""Compare SKQD and three BARK selection rules on the 10-qubit counterexample.

Run from the repository root with the ``bark-counterexample`` environment:

    conda run -n bark-counterexample python couterexample/counterexample.py

The script writes fidelity and infidelity plots (PNG and PDF, in the style of
PaperFigures.py), ``fidelity.csv`` and ``summary.json`` next to this file. BARK's
amplitude rule is the largest matrix element
``max_{y already expanded} |H_xy|`` on the current global frontier.  Ties are
resolved by the existing stable frontier order. Energy-BARK uses the package's
existing greedy two-dimensional energy-improvement score. Imaginary-Time BARK
(``BARK.imaginary_time_bark_run``, tau = 0.3) ranks by the weight that imaginary-time
evolution of the two-level system (lowest pooled diagonal, candidate) puts on the
candidate. The stochastic variants of all three (``BARK(..., stochastic=True)``)
sample the next state instead; they are run once per seed and plotted as the
median over the seeds.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sp
from qiskit.quantum_info import SparsePauliOp

# Running this file by path puts ``couterexample`` rather than the repository
# root on sys.path; add the root so the repo's top-level algorithms are importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from BARK import BARK
from SKQD import SKQD
from PaperFigures import MUTED_INK
from counterexample_plots import (comparison_figure, first_dimension, run_seeds,
                                  save_figure, with_initial_point)


def generate_compare(
    output_dir: str | Path | None = None,
    seed: int = 17,
    shots: int = 128,
    skqd_dt: float = 0.5,
    max_skqd_iterations: int = 12,
    max_bark_applications: int = 1023,
    target_fidelity: float = 0.995,
    interaction_penalty: float = 81.0,
    stochastic_runs: int = 50,
) -> dict[str, object]:
    """
    Run repository SKQD, energy-, amplitude- and imaginary-time BARK on the counterexample,
    and each BARK variant's stochastic version once per seed
    ``seed + 1, ..., seed + stochastic_runs``.
    """
    destination = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent
    destination.mkdir(parents=True, exist_ok=True)

    # Construct H = -.5 X_0 + sum_i (U/2 I - U/2 Z_i - X_i),
    # which is precisely -.5 X_0 + sum_i (U |1><1| - X_i).
    n_qubits = 10

    def pauli_on(qubit: int, letter: str) -> str:
        label = ["I"] * n_qubits
        label[n_qubits - 1 - qubit] = letter
        return "".join(label)

    terms: list[tuple[str, float]] = [(pauli_on(0, "X"), -0.5)]
    for qubit in range(1, n_qubits):
        terms.extend(
            [
                ("I" * n_qubits, interaction_penalty / 2.0),
                (pauli_on(qubit, "Z"), -interaction_penalty / 2.0),
                (pauli_on(qubit, "X"), -1.0),
            ]
        )
    hamiltonian_pauli = SparsePauliOp.from_list(terms).simplify(atol=1e-12)
    hamiltonian = sp.csr_matrix(hamiltonian_pauli.to_matrix(sparse=True).real)

    # The Hamiltonian is a sum of independent one-qubit terms, so build its
    # exact ground vector from the one-qubit eigenvectors without a full-space
    # diagonalization.
    local_energy = (
        interaction_penalty
        - math.sqrt(interaction_penalty**2 + 4.0)
    ) / 2.0
    local_excited_amplitude = -local_energy
    local_ground = np.array([1.0, local_excited_amplitude], dtype=np.complex128)
    local_ground /= np.linalg.norm(local_ground)
    important_ground = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    exact_ground = np.array([1.0 + 0.0j])
    # Qiskit computational-basis indices place qubit 0 in the least
    # significant bit, so tensor factors are assembled from qubit 9 down to 0.
    for qubit in range(n_qubits - 1, -1, -1):
        factor = important_ground if qubit == 0 else local_ground
        exact_ground = np.kron(exact_ground, factor)
    exact_energy = -0.5 + (n_qubits - 1) * local_energy

    initial_fidelity = float(abs(exact_ground[0]) ** 2)
    dimension = 2**n_qubits
    max_pool_size = min(dimension, max_bark_applications + 1)
    stochastic_seeds = range(seed + 1, seed + 1 + stochastic_runs)
    # method -> one (subspace dimensions, fidelities) per run, initial state included
    runs: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    all_rows: list[dict[str, object]] = []

    def record(method: str, pool_sizes: np.ndarray, fidelities: np.ndarray,
               run_seed: int | None = None) -> None:
        sizes, values = with_initial_point(pool_sizes, fidelities, initial_fidelity)
        runs.setdefault(method, []).append((sizes, values))
        all_rows.extend(
            {
                "method": method,
                "seed": "" if run_seed is None else run_seed,
                "iteration": index,
                "subspace_dim": int(size),
                "fidelity": float(fidelity),
            }
            for index, (size, fidelity) in enumerate(zip(sizes, values))
        )

    # Use the repository's primary implementations directly. The Hamiltonian
    # is sparse, so SKQD uses its sparse time-evolution path, while BARK grows
    # the projected block incrementally.
    np.random.seed(seed)
    skqd = SKQD(hamiltonian)
    skqd_sizes, skqd_fidelities = skqd.full_skqd_run(
        initial_state_index=0,
        t=skqd_dt,
        n_shots=shots,
        correct_state=exact_ground,
        max_pool_size=dimension,
        max_iterations=max_skqd_iterations,
    )
    record("SKQD", skqd_sizes, skqd_fidelities, seed)

    bark_runners = {"Energy-BARK": BARK.full_bark_run,
                    "Amplitude-BARK": BARK.simplified_bark_run,
                    "Imaginary-Time BARK": BARK.imaginary_time_bark_run}
    for method, runner in bark_runners.items():
        arguments = dict(correct_state=exact_ground, initial_state_index=0,
                         max_pool_size=max_pool_size)
        record(method, *runner(BARK(hamiltonian), **arguments))
        stochastic_bark = BARK(hamiltonian, stochastic=True)
        results = run_seeds(lambda: runner(stochastic_bark, **arguments), stochastic_seeds)
        for run_seed, result in zip(stochastic_seeds, results):
            record(f"Stochastic {method}", *result, run_seed)

    csv_path = destination / "fidelity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["method", "seed", "iteration", "subspace_dim", "fidelity"],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    plot_path = destination / "comparison.png"
    fig, axis = comparison_figure(runs, dimension, quantity="fidelity")
    # The qubit-0=0 sector holds at most half of the ground-state weight.
    sector = (dimension // 2) / dimension
    axis.axvline(sector, color=MUTED_INK, linestyle="--", linewidth=0.8, zorder=1)
    axis.text(sector / 1.08, 0.15, f"{dimension // 2} states\nwith qubit 0 = 0",
              ha="right", va="center", color=MUTED_INK, fontsize=7)
    save_figure(fig, plot_path)

    infidelity_plot_path = destination / "infidelity_vs_bitstrings.png"
    fig, _ = comparison_figure(runs, dimension)
    save_figure(fig, infidelity_plot_path)

    summary = {
        "hamiltonian": (
            f"-0.5 X_0 + sum_{{i=1}}^9 "
            f"({interaction_penalty:g} |1><1|_i - X_i)"
        ),
        "qubits": n_qubits,
        "initial_state": "|0>^10",
        "exact_ground_energy": exact_energy,
        "target_fidelity": target_fidelity,
        "skqd_shots_per_iteration": shots,
        "skqd_dt": skqd_dt,
        "skqd_unitary_applications": int(skqd.iterations),
        "skqd_termination": skqd.termination,
        "skqd_pool_growth_steps": int(len(skqd_sizes)),
        "skqd_final_pool_size": int(skqd.projection.size),
        "stochastic_bark_runs": stochastic_runs,
        "stochastic_bark_first_seed": seed + 1,
        # For the stochastic variants: median and range over the seeds.
        "first_dimension_at_target": {
            method: first_dimension(method_runs, target_fidelity)
            for method, method_runs in runs.items()
        },
        # The primary runners expose the projected subspace size rather than
        # every selected index. Fidelity above 1/2 proves q0=1 is present
        # because the q0=0 sector contains at most half the ground state weight.
        "first_dimension_with_qubit_0_flipped": {
            method: first_dimension(method_runs, 0.5 + 1e-10)
            for method, method_runs in runs.items()
        },
        "data_csv": str(csv_path),
        "plot": str(plot_path),
        "infidelity_plot": str(infidelity_plot_path),
    }
    summary_path = destination / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return {
        "plot": plot_path,
        "infidelity_plot": infidelity_plot_path,
        "data": csv_path,
        "summary": summary_path,
        "results": summary,
    }


if __name__ == "__main__":
    results = generate_compare()
    print(json.dumps(results["results"], indent=2))
