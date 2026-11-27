"""Plot the sparse counterexample trajectories in the style of PaperFigures.py.

Run after ``repo_implementation_comparison.py`` has generated the fidelity CSVs:

    conda run -n bark-counterexample python couterexample/energy_bark_counterexample/plot_infidelity.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from counterexample_plots import comparison_figure, save_figure


RESULTS = HERE / "results_m9"
N_QUBITS = 10
DIMENSION = 2**N_QUBITS
CURVES = {
    "Energy-BARK": "bark_fidelity.csv",
    "Stochastic Energy-BARK": "stochastic_bark_fidelity.csv",
    "Amplitude-BARK": "amplitude_bark_fidelity.csv",
    "Stochastic Amplitude-BARK": "stochastic_amplitude_bark_fidelity.csv",
    "Imaginary-Time BARK": "imaginary_time_bark_fidelity.csv",
    "Stochastic Imaginary-Time BARK": "stochastic_imaginary_time_bark_fidelity.csv",
    "SKQD": "skqd_fidelity.csv",
}


def read_runs(path: Path) -> list:
    """One (D, fidelity) pair of arrays per run; the stochastic files hold one per seed."""
    data = pd.read_csv(path)
    groups = data.groupby("seed") if "seed" in data else [(None, data)]
    return [(group["D"].to_numpy(), group["fidelity"].to_numpy()) for _, group in groups]


def main() -> Path:
    runs = {name: read_runs(RESULTS / filename) for name, filename in CURVES.items()}
    fig, _ = comparison_figure(runs, DIMENSION)
    output = RESULTS / "infidelity_vs_bitstrings.png"
    save_figure(fig, output)
    return output


if __name__ == "__main__":
    print(main())
