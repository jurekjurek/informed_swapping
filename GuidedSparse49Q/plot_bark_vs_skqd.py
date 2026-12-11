"""
One-column paper figure: energy error against subspace dimension on the 49-qubit
guided sparse problem of arXiv:2603.03496, BARK (imaginary-time BARK, tau = 0.3)
against SKQD on ibm_boston as digitized from that paper.

Each curve ends at the first subspace in which it is exact. Exact energies
(error 0 for SKQD's last point, <= 1e-13 for BARK) cannot sit on a log axis, so
they are drawn at FLOOR, which is labelled 0 and set off by a break in the axis;
FLOOR lies two decades below the smallest non-zero error of either curve.

The BARK curve is read from results/it_bark_energy_error_dense.csv (the energy
error at every pool size up to 600); it is recomputed if missing.

    .BARK/bin/python GuidedSparse49Q/plot_bark_vs_skqd.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as transforms  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, LogLocator, NullLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import EqualNumberOfBitstrings as study  # noqa: E402
import PaperFigures as paper  # noqa: E402

COLUMN_WIDTH = 3.4      # one revtex column, as in TauDependence.py
HEIGHT = 2.2
EXACT = 1e-10           # below this an energy error is rounding, i.e. exact
FLOOR = 1e-8            # where exact energies are drawn, labelled 0
BARK_CSV = HERE / "results/it_bark_energy_error_dense.csv"
SKQD_CSV = HERE / "data/skqd_energy_error_digitized.csv"
NAME = "bark_vs_skqd_energy_error"


def bark_curve(max_pool: int = 600) -> pd.DataFrame:
    if not BARK_CSV.exists():
        from scipy.linalg import eigh

        import bark_mf
        from exact_gs import certified_ground_state
        from pauli_ham import PauliHamiltonian

        raw = np.load(HERE / "data/49Q_v1_hamiltonian.npy", allow_pickle=False)
        x0 = int(np.load(HERE / "data/49Q_v1_initial_state_index.npy", allow_pickle=False))
        H = PauliHamiltonian(raw[:, 0], raw[:, 1])
        E0 = certified_ground_state(raw, x0, verbose=False)["energy"]
        pool = bark_mf.imaginary_time(H, x0, max_pool, 0.3)
        P = H.project(pool).toarray()
        E = np.array([eigh(P[:k, :k], eigvals_only=True, subset_by_index=[0, 0])[0]
                      for k in range(1, pool.size + 1)])
        pd.DataFrame({"Subspace_Dimension": np.arange(1, pool.size + 1), "Energy": E,
                      "Energy_Error": E - E0}).to_csv(BARK_CSV, index=False)
    return pd.read_csv(BARK_CSV)


def up_to_exact(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The curve up to and including its first exact point, exact values at FLOOR."""
    k = frame["Subspace_Dimension"].to_numpy(dtype=float)
    error = frame["Energy_Error"].to_numpy(dtype=float)
    exact = np.nonzero(error < EXACT)[0]
    stop = exact[0] + 1 if exact.size else error.size
    k, error = k[:stop], error[:stop]
    return k, np.where(error < EXACT, FLOOR, error)


def axis_break(ax: plt.Axes, y: float) -> None:
    """Two short strokes across the left spine at data height y."""
    trans = transforms.blended_transform_factory(ax.transAxes, ax.transData)
    dx, factor = 0.012, 10 ** 0.12
    for shift in (1 / factor, factor):
        ax.plot([-dx, dx], [y * shift / factor ** 0.5, y * shift * factor ** 0.5],
                transform=trans, color=paper.MUTED_INK, linewidth=0.6, clip_on=False,
                zorder=5)
    # gap in the spine between the strokes
    ax.plot([0, 0], [y / factor, y * factor], transform=trans, color="white",
            linewidth=1.6, clip_on=False, zorder=4)


def make_figure(output: Path, formats=("pdf", "png")) -> None:
    styles = {name: (colour, marker, ls) for name, colour, marker, ls in study.ALGORITHMS}
    bark_k, bark_error = up_to_exact(bark_curve())
    skqd_k, skqd_error = up_to_exact(pd.read_csv(SKQD_CSV, comment="#"))

    paper.apply_style()
    fig, ax = plt.subplots(layout="constrained", figsize=(COLUMN_WIDTH, HEIGHT))

    colour, marker, ls = styles["Imaginary-Time BARK"]
    marks = sorted(set((np.unique(np.round(np.logspace(0, np.log10(bark_k.size), 7))) - 1)
                       .astype(int).tolist()) | {bark_k.size - 1})
    ax.plot(bark_k, bark_error, color=colour, linestyle=ls, linewidth=1.2, marker=marker,
            markersize=3, markevery=marks, label="BARK", zorder=3)
    colour, marker, ls = styles["SKQD"]
    ax.plot(skqd_k, skqd_error, color=colour, linestyle=ls, linewidth=1.2, marker=marker,
            markersize=3, label="SKQD, Kirby et al. (2026)", zorder=3)

    ax.set_xscale("log")
    ax.set_yscale("log")
    paper.style(ax)
    ax.set_xlim(0.7, 2e7)
    ax.xaxis.set_major_locator(LogLocator(numticks=5))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(FLOOR / 3, 20)
    ticks = [FLOOR, 1e-6, 1e-4, 1e-2, 1e0]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["$0$"] + [rf"$10^{{{int(np.log10(t))}}}$" for t in ticks[1:]])
    axis_break(ax, np.sqrt(FLOOR * 1e-6))

    ax.set_xlabel("Subspace dimension")
    ax.set_ylabel(r"Energy error $E - E_0$")
    fig.legend(loc="outside upper center", ncol=2, frameon=False, handlelength=2.4,
               columnspacing=1.5)

    output.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        path = output / f"{NAME}.{fmt}"
        fig.savefig(path, bbox_inches="tight")
        print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=HERE / "results")
    make_figure(parser.parse_args().output)
