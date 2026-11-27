"""Run the repo's SKQD and BARK implementations on this sparse Hamiltonian."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh

REPO_ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE.parent))

from BARK import BARK
from SKQD import SKQD
from counterexample_plots import first_dimension, run_seeds, with_initial_point
from hamiltonian_10qubit import make_counterexample

# Runs of each stochastic BARK variant, one per seed.
STOCHASTIC_RUNS = 50


def exact_ground_state(m: int, dimension: int, ids: dict[str, int]) -> tuple[float, np.ndarray]:
    """Ground vector in the invariant five-state target sector."""
    root_coupling = 2.0
    gateway_coupling = 1.8
    target_diagonal = -2.2
    target_block = np.array(
        [
            [root_coupling, np.sqrt(2.0) * gateway_coupling, 0.0, 0.0],
            [np.sqrt(2.0) * gateway_coupling, 0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0, -1.0],
            [0.0, 0.0, -1.0, target_diagonal],
        ],
        dtype=float,
    )
    eigenvalues, eigenvectors = eigh(target_block)
    coefficients = eigenvectors[:, 0]
    state = np.zeros(dimension, dtype=float)
    state[ids["s"]] = coefficients[0] / np.sqrt(2.0)
    state[ids["a"]] = -coefficients[0] / np.sqrt(2.0)
    state[ids["y"]] = coefficients[1]
    state[ids["d"]] = coefficients[2]
    state[ids["c"]] = coefficients[3]
    return float(eigenvalues[0]), state


def write_curve(path: Path, pool_sizes: np.ndarray, fidelities: np.ndarray,
                initial_fidelity: float) -> None:
    rows = [(1, initial_fidelity)]
    rows.extend((int(size), float(fidelity))
                for size, fidelity in zip(pool_sizes, fidelities))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["D", "fidelity"])
        writer.writerows(rows)


def write_runs(path: Path, seeds, runs: list) -> None:
    """One curve per seed, initial state included, as columns seed, D, fidelity."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "D", "fidelity"])
        for seed, (sizes, fidelities) in zip(seeds, runs):
            writer.writerows((seed, int(size), float(fidelity))
                             for size, fidelity in zip(sizes, fidelities))


def main() -> dict[str, object]:
    m = 9
    shots = 200
    seed = 13
    evolution_time = 1.5
    output = HERE / "results_m9"
    output.mkdir(parents=True, exist_ok=True)

    hamiltonian, ids = make_counterexample(m=m, U=20 * m**2, embed_qubits=True)
    ground_energy, ground_state = exact_ground_state(m, hamiltonian.shape[0], ids)
    initial_fidelity = float(abs(ground_state[ids["s"]]) ** 2)
    target_pool_size = (1 << m) + 4

    np.random.seed(seed)
    skqd = SKQD(hamiltonian)
    skqd_sizes, skqd_fidelities = skqd.full_skqd_run(
        initial_state_index=ids["s"],
        t=evolution_time,
        n_shots=shots,
        correct_state=ground_state,
        max_pool_size=target_pool_size,
        max_iterations=10_000,
    )

    energy_bark = BARK(hamiltonian)
    energy_sizes, energy_fidelities = energy_bark.full_bark_run(
        correct_state=ground_state,
        initial_state_index=ids["s"],
        max_pool_size=target_pool_size,
    )

    amplitude_bark = BARK(hamiltonian)
    amplitude_sizes, amplitude_fidelities = amplitude_bark.simplified_bark_run(
        correct_state=ground_state,
        initial_state_index=ids["s"],
        max_pool_size=target_pool_size,
    )

    imaginary_time_bark = BARK(hamiltonian)
    imaginary_time_sizes, imaginary_time_fidelities = imaginary_time_bark.imaginary_time_bark_run(
        correct_state=ground_state,
        initial_state_index=ids["s"],
        max_pool_size=target_pool_size,
    )

    # The stochastic variants sample the next state, so each is run once per seed.
    stochastic_seeds = range(seed + 1, seed + 1 + STOCHASTIC_RUNS)
    stochastic_runs = {}
    for method, runner, filename in (
            ("Stochastic Energy-BARK", BARK.full_bark_run, "stochastic_bark_fidelity.csv"),
            ("Stochastic Amplitude-BARK", BARK.simplified_bark_run,
             "stochastic_amplitude_bark_fidelity.csv"),
            ("Stochastic Imaginary-Time BARK", BARK.imaginary_time_bark_run,
             "stochastic_imaginary_time_bark_fidelity.csv")):
        stochastic_bark = BARK(hamiltonian, stochastic=True)
        results = run_seeds(lambda: runner(stochastic_bark, correct_state=ground_state,
                                           initial_state_index=ids["s"],
                                           max_pool_size=target_pool_size),
                            stochastic_seeds)
        stochastic_runs[method] = [with_initial_point(*result, initial_fidelity)
                                   for result in results]
        write_runs(output / filename, stochastic_seeds, stochastic_runs[method])

    write_curve(output / "skqd_fidelity.csv", skqd_sizes, skqd_fidelities,
                initial_fidelity)
    write_curve(output / "bark_fidelity.csv", energy_sizes, energy_fidelities,
                initial_fidelity)
    write_curve(output / "amplitude_bark_fidelity.csv", amplitude_sizes,
                amplitude_fidelities, initial_fidelity)
    write_curve(output / "imaginary_time_bark_fidelity.csv", imaginary_time_sizes,
                imaginary_time_fidelities, initial_fidelity)

    def first_above_half(sizes: np.ndarray, fidelities: np.ndarray) -> int | None:
        found = np.flatnonzero(np.asarray(fidelities) > 0.5 + 1e-10)
        return int(sizes[found[0]]) if found.size else None

    result = {
        "hamiltonian_source": "hamiltonian_10qubit.make_counterexample",
        "algorithm_implementations": {
            "SKQD": "SKQD.full_skqd_run",
            "Energy-BARK": "BARK.full_bark_run",
            "Amplitude-BARK": "BARK.simplified_bark_run",
            "Stochastic Energy-BARK": "BARK(..., stochastic=True).full_bark_run",
            "Stochastic Amplitude-BARK": "BARK(..., stochastic=True).simplified_bark_run",
            "Imaginary-Time BARK": "BARK.imaginary_time_bark_run (tau = 0.3)",
            "Stochastic Imaginary-Time BARK":
                "BARK(..., stochastic=True).imaginary_time_bark_run (tau = 0.3)",
        },
        "stochastic_bark_runs": STOCHASTIC_RUNS,
        "stochastic_bark_first_seed": seed + 1,
        "m": m,
        "qubits": 10,
        "hamiltonian_dimension": int(hamiltonian.shape[0]),
        "connected_component_dimension": target_pool_size,
        "ground_energy": ground_energy,
        "initial_fidelity": initial_fidelity,
        "skqd_time": evolution_time,
        "skqd_shots_per_application": shots,
        "skqd_applications": int(skqd.iterations),
        "skqd_termination": skqd.termination,
        "final_subspace_dimensions": {
            "SKQD": int(skqd_sizes[-1]) if skqd_sizes.size else 1,
            "Energy-BARK": int(energy_sizes[-1]) if energy_sizes.size else 1,
            "Amplitude-BARK": int(amplitude_sizes[-1]) if amplitude_sizes.size else 1,
            "Imaginary-Time BARK": (int(imaginary_time_sizes[-1])
                                    if imaginary_time_sizes.size else 1),
        },
        "first_dimension_with_fidelity_above_one_half": {
            "SKQD": first_above_half(skqd_sizes, skqd_fidelities),
            "Energy-BARK": first_above_half(energy_sizes, energy_fidelities),
            "Amplitude-BARK": first_above_half(amplitude_sizes, amplitude_fidelities),
            "Imaginary-Time BARK": first_above_half(imaginary_time_sizes,
                                                    imaginary_time_fidelities),
            # Median and range over the seeds.
            **{method: first_dimension(method_runs, 0.5 + 1e-10)
               for method, method_runs in stochastic_runs.items()},
        },
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n",
                                         encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
