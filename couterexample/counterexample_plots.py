"""
Shared plotting of the counterexample comparisons, in the style of PaperFigures.py.

Every figure shows one Hamiltonian: the infidelity 1 - F (or the fidelity F) of
the ground-state estimate against the number of bitstrings K / 2^N on a log axis,
with the fonts, colours, line weights, grid and figure legend of the paper.

A deterministic protocol is a single run and is drawn as one line. Stochastic
BARK samples its next state, so one run is one random trajectory; it is repeated
over seeds and drawn the way the paper draws an ensemble of runs: the median of
log10(1 - F) with the paper's BAND_QUANTILES band around it.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullLocator
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import PaperFigures as paper  # noqa: E402

# name: (colour, marker, linestyle), in legend order. The deterministic protocols
# keep their colours from the paper (Energy-BARK is the paper's BARK,
# Amplitude-BARK its simplified BARK, Imaginary-Time BARK the violet of
# EqualNumberOfBitstrings.ALGORITHMS); each stochastic variant is a darker shade
# of its parent, dotted.
STYLES = {
    "Energy-BARK": ("#2a78d6", "o", "-"),
    "Stochastic Energy-BARK": ("#174a8b", "o", ":"),
    "Amplitude-BARK": ("#3aa66f", "^", "-."),
    "Stochastic Amplitude-BARK": ("#1f6b45", "^", ":"),
    "Imaginary-Time BARK": ("#6a4ce2", "D", (0, (5, 1.5, 1, 1.5, 1, 1.5))),
    "Stochastic Imaginary-Time BARK": ("#3f2a99", "D", ":"),
    "SKQD": ("#eb6834", "s", "--"),
}

# BARK records one point per added state, up to 2^N of them, which on a log axis
# crowd into the right end. Long curves are therefore marked at regular distances
# along the line (a fraction of the axes diagonal) instead of at every point.
MARK_ALL_BELOW = 30
MARK_SPACING = 0.04


def with_initial_point(pool_sizes, fidelities, initial_fidelity: float):
    """The runners record from the first added state on; prepend the initial one."""
    return (np.concatenate(([1], np.asarray(pool_sizes))).astype(int),
            np.concatenate(([initial_fidelity], np.asarray(fidelities, dtype=float))))


def run_seeds(run, seeds) -> list:
    """``run()`` once per seed, with numpy's global generator seeded before each."""
    results = []
    for seed in seeds:
        np.random.seed(seed)
        results.append(run())
    return results


def log_infidelity(fidelities) -> np.ndarray:
    return np.log10(np.clip(1.0 - np.asarray(fidelities, dtype=float),
                            paper.INFIDELITY_FLOOR, 1.0))


def summarize(runs: list) -> tuple:
    """
    ``(dimensions, median, low, high)`` of log10(1 - F) over ``runs``, per subspace
    dimension, with low and high the paper's BAND_QUANTILES. A run that stopped
    early keeps its last value. A single run is returned as it is.
    """
    if len(runs) == 1:
        sizes, fidelities = runs[0]
        values = log_infidelity(fidelities)
        return np.asarray(sizes), values, values, values
    table = pd.concat([pd.Series(log_infidelity(f), index=np.asarray(s, dtype=int))
                       for s, f in runs], axis=1).sort_index().ffill()
    low, high = paper.BAND_QUANTILES
    return (table.index.to_numpy(), table.median(axis=1).to_numpy(),
            table.quantile(low, axis=1).to_numpy(), table.quantile(high, axis=1).to_numpy())


def first_dimension(runs: list, threshold: float):
    """
    First subspace dimension with F >= ``threshold``: a number (or None) for a
    single run, the median and range over the seeds that got there otherwise.
    """
    found = []
    for sizes, fidelities in runs:
        hits = np.flatnonzero(np.asarray(fidelities) >= threshold)
        found.append(int(sizes[hits[0]]) if hits.size else None)
    if len(found) == 1:
        return found[0]
    reached = [value for value in found if value is not None]
    return {"median": float(np.median(reached)) if reached else None,
            "min": min(reached, default=None), "max": max(reached, default=None),
            "seeds_reached": len(reached), "seeds": len(found)}


def comparison_figure(runs: dict, dimension: int, quantity: str = "infidelity"):
    """
    One panel with a curve per entry of ``runs`` (name -> list of (sizes, fidelities)).

    ``quantity`` is "infidelity" (log axis, as in the paper) or "fidelity"
    (linear axis). Returns ``(fig, ax)`` for the caller to annotate and save.
    """
    paper.apply_style()
    fig, ax = plt.subplots(figsize=(paper.TEXT_WIDTH, paper.INFIDELITY_HEIGHT + 0.75),
                           layout="constrained")
    if quantity == "infidelity":
        transform = lambda log_value: 10.0 ** log_value  # noqa: E731
    else:
        transform = lambda log_value: 1.0 - 10.0 ** log_value  # noqa: E731

    largest = 1
    for name, (colour, marker, linestyle) in STYLES.items():
        if name not in runs:
            continue
        sizes, centre, low, high = summarize(runs[name])
        x = sizes / dimension
        largest = max(largest, sizes.max())
        ax.plot(x, transform(centre), color=colour, linestyle=linestyle, linewidth=1.2,
                marker=marker, markersize=2.5,
                markevery=1 if x.size < MARK_ALL_BELOW else MARK_SPACING,
                label=name, zorder=3 if name == "SKQD" else 2)
        if len(runs[name]) > 1:
            ax.fill_between(x, transform(low), transform(high), color=colour,
                            alpha=paper.BAND_ALPHA, linewidth=0)

    paper.style(ax)
    ax.set_xscale("log")
    ax.set_xlim(1.0 / dimension / 1.3, largest / dimension * 1.3)
    ax.set_xlabel(r"Bitstrings $K/2^N$")
    if quantity == "infidelity":
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(numticks=5))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylabel(r"Infidelity $1-F$")
        paper.share_ylimits([ax])
    else:
        ax.set_ylabel(r"Fidelity $F$")
        ax.set_ylim(-0.04, 1.04)
    # The paper's one-row legend outgrows the text width past five entries.
    # Legends fill column by column, so with two rows each column holds one rule
    # with its stochastic variant below it.
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center",
               ncol=len(labels) if len(labels) <= 5 else (len(labels) + 1) // 2,
               frameon=False)
    return fig, ax


def save_figure(fig: plt.Figure, path: Path) -> None:
    """Write ``path`` and, as the paper does, a PDF next to it."""
    for target in (path, path.with_suffix(".pdf")):
        fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
