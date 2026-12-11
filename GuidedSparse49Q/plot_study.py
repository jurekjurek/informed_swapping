"""
Figure of the 49Q study, in the style of PaperFigures.py / counterexample_plots.py.

Three rows against the number of configurations K in the subspace (log axis):
energy error E(K) - E0, infidelity 1 - F with the (2-fold degenerate) ground
manifold, and how many of the 512 ground-state support configurations the pool
holds. Deterministic protocols are one line each; stochastic IT-BARK is the
median over seeds with the min-max range as band. The SKQD hardware result of
arXiv:2603.03496 is marked at its reported diagonalization dimension.

    .BARK/bin/python GuidedSparse49Q/plot_study.py   # re-plot from results/curves.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import LogLocator, NullLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "couterexample"))
import PaperFigures as paper  # noqa: E402
from counterexample_plots import STYLES  # noqa: E402

SKQD_HARDWARE_DIMENSION = 10.3e6
SUPPORT = 512
FLOOR = 1e-12
ORDER = ["Imaginary-Time BARK", "Amplitude-BARK", "Energy-BARK",
         "Stochastic Imaginary-Time BARK"]


def _style(ax):
    ax.grid(True, which="major", color="#e4e3df", linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(numticks=10))
    ax.xaxis.set_minor_locator(NullLocator())


def make_figure(curves: pd.DataFrame, gs: dict | None, output: Path, fmt=("pdf", "png")):
    paper.apply_style()
    fig, axes = plt.subplots(3, 1, figsize=(paper.TEXT_WIDTH / 2 + 0.6, 4.6), sharex=True,
                             height_ratios=[1.3, 1.3, 0.9], layout="constrained")
    ax_e, ax_f, ax_c = axes
    curves = curves.copy()
    curves["dE"] = np.clip(curves["Energy_Error"], FLOOR, None)
    curves["1-F"] = np.clip(1.0 - curves["Fidelity"], FLOOR, None)

    for name in ORDER:
        rows = curves[curves["Algorithm"] == name]
        if rows.empty:
            continue
        colour, marker, ls = STYLES[name]
        kw = dict(color=colour, linestyle=ls, linewidth=1.2, marker=marker,
                  markersize=2.5, markevery=3, label=name)
        if rows["Seed"].notna().any():
            g = rows.groupby("K")
            for ax, col in ((ax_e, "dE"), (ax_f, "1-F"), (ax_c, "Coverage")):
                med = g[col].median()
                ax.plot(med.index, med.values, **kw)
                ax.fill_between(med.index, g[col].min().values, g[col].max().values,
                                color=colour, alpha=paper.BAND_ALPHA, linewidth=0)
                kw["label"] = None
        else:
            rows = rows.sort_values("K")
            for ax, col in ((ax_e, "dE"), (ax_f, "1-F"), (ax_c, "Coverage")):
                ax.plot(rows["K"], rows[col], **kw)
                kw["label"] = None

    skqd_colour = STYLES["SKQD"][0]
    for ax in axes:
        _style(ax)
        ax.axvline(SUPPORT, color=paper.MUTED_INK, linewidth=0.7, linestyle=(0, (1, 2)))
        ax.axvline(SKQD_HARDWARE_DIMENSION, color=skqd_colour, linewidth=1.0,
                   linestyle=STYLES["SKQD"][2])
    for ax in (ax_e, ax_f):
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(numticks=5))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(FLOOR / 3, 30 if ax is ax_e else 3)
    ax_e.set_ylabel(r"$E(K) - E_0$")
    ax_f.set_ylabel(r"$1 - F$")
    ax_c.set_ylabel("support found")
    ax_c.set_ylim(-20, SUPPORT * 1.08)
    ax_c.set_yticks([0, 256, 512])
    ax_c.set_xlabel(r"configurations in the subspace $K$")
    ax_c.set_xlim(0.8, 3e7)

    ax_e.annotate(r"$|\mathrm{supp}\,\Psi_0| = 512$", (SUPPORT, 3), xytext=(3, 0),
                  textcoords="offset points", fontsize=7, color=paper.MUTED_INK, va="center")
    ax_e.annotate("SKQD on ibm_boston\n(exact, after filter;\narXiv:2603.03496)",
                  (SKQD_HARDWARE_DIMENSION, 1e-6), xytext=(-3, 0), textcoords="offset points",
                  fontsize=7, color=paper.MUTED_INK, ha="right", va="center")
    ax_e.annotate("exact", (1.2, FLOOR), xytext=(0, 3), textcoords="offset points",
                  fontsize=7, color=paper.MUTED_INK, va="bottom")

    handles, labels = ax_e.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=skqd_colour, linestyle=STYLES["SKQD"][2],
                              linewidth=1.0))
    labels.append("SKQD (hardware, paper)")
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False,
               fontsize=7)
    for f in fmt:
        path = output / f"bark_49q_guided_sparse.{f}"
        fig.savefig(path, bbox_inches="tight")
        print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    out = HERE / "results"
    make_figure(pd.read_csv(out / "curves.csv"), None, out)
