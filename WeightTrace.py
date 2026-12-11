"""
How the imaginary-time weight q(x) of IT-BARK evolves over a run.

In every iteration ``BARK.imaginary_time_bark_run`` scores each new neighbour x
of the last pooled state l with

    q(x) = |beta t|^2 / ((Omega + t Delta)^2 + |beta t|^2),
    beta = 2 |H_xl|,  Delta = H_xx - E_alpha,  Omega = sqrt(Delta^2 + beta^2),
    t = tanh(tau Omega / 2),

with E_alpha the lowest diagonal energy in the pool, keeps the largest weight
each candidate has ever had, C(x) = max(C(x), q(x)), and pools the candidate
with the largest C. This script replays that selection at tau = TAU, logging
every weight it computes, and draws per iteration, i.e. per pool size K:

    - q(x) of every new neighbour scored in that iteration (cloud),
    - C of the state chosen in that iteration (line): the weight it was
      chosen with,
    - |<x|psi_0>|^2 of the chosen state (dots): its true weight in the ground
      state, which C stands in for.

The runs are the three of the tau figure (TauDependence.py): the typical, a
sensitive and the most sensitive run of its sample, so that tau_dependence.csv
must exist. The replay is checked against BARK's own run: same states, same
order.

Writes to the output folder:

    weight_trace.pdf          the figure
    weight_trace.csv          per run and iteration: the chosen state, its C,
                              when C was set, the anchor, its true weight, its
                              number of 1 bits, and the number and largest q
                              of the new neighbours
    weight_trace_labels.txt   what each panel holds, and a few numbers per run

Usage
-----
    python WeightTrace.py
"""

import argparse
import heapq
import string
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullLocator

import EqualNumberOfBitstrings as study
import PaperFigures as paper
import TauDependence as tau_study
from BARK import BARK, pop_best
from ClusterStudy import solve_ground_state

DEFAULT_OUTPUT = Path("PaperFigures_v6")
NAME = "weight_trace"
TAU = 0.3

# Weights below this are drawn at it: the true weights of late picks reach
# rounding, and the figure says nothing below 1e-16 elsewhere either.
WEIGHT_FLOOR = 1e-16
# Pool sizes at which the labels quote the numbers of a run.
QUOTED_SIZES = (10, 100, 1000)

RUN_KEY = study.RUN_KEY


# --------------------------------------------------------------------------- #
# Replay
# --------------------------------------------------------------------------- #

def replay(bark: BARK, initial_state: int, tau: float, max_pool_size: int) -> tuple:
    """
    The selection of ``BARK.imaginary_time_bark_run``, logged.

    Returns the pool in order, one row per iteration (the state chosen and why),
    and the weights q of all new neighbours scored, as (pool size, q) pairs.
    """
    pool, pooled = [initial_state], {initial_state}
    anchor = float(bark._diagonal[initial_state])
    memory, queue, set_at = {}, [], {}
    last = initial_state
    steps, scored = [], []
    while len(pool) < max_pool_size:
        edges, couplings = bark.apply_hamiltonian_with_amplitudes(last)
        keep = (np.fromiter((state not in pooled for state in edges.tolist()), dtype=bool,
                            count=edges.size) & (couplings != 0))
        candidates = edges[keep]
        weights = bark.imaginary_time_weights(candidates, couplings[keep], anchor, tau)
        size = len(pool) + 1        # the pool size this iteration leads to
        scored.append(np.column_stack([np.full(weights.size, size), weights]))
        for state, weight in zip(candidates.tolist(), weights.tolist()):
            if state not in memory or -weight < memory[state]:
                memory[state] = -weight
                set_at[state] = size
                heapq.heappush(queue, (-weight, state))
        best = pop_best(queue, memory)
        if best is None:
            break
        negative_weight, chosen = best
        steps.append({"Pool_Size": size, "State": chosen, "C": -negative_weight,
                      "Set_At": set_at[chosen], "Anchor": anchor,
                      "Diagonal": float(bark._diagonal[chosen]),
                      "New_Neighbours": weights.size,
                      "Largest_New_q": weights.max() if weights.size else np.nan,
                      "Frontier": len(memory) + 1})
        pool.append(chosen)
        pooled.add(chosen)
        last = chosen
        anchor = min(anchor, float(bark._diagonal[chosen]))
    return np.array(pool), pd.DataFrame(steps), np.vstack(scored)


def trace(cell, initial_state: int) -> tuple:
    """The replay of one run, checked against BARK's own selection."""
    hamiltonian = study.build_hamiltonian(cell).tocsr()
    ground_state = solve_ground_state(hamiltonian, dense_limit=0)[0]
    dimension = hamiltonian.shape[0]
    max_pool_size = int(study.budget_grid(dimension, tau_study.GRID_POINTS,
                                          tau_study.MAX_FRACTION)[-1])
    bark = BARK(hamiltonian)
    bark.lowest_eigenpair = tau_study.skip_diagonalization
    bark.subspace_fidelity = lambda block, target: 0.0
    order, steps, scored = replay(bark, initial_state, TAU, max_pool_size)
    bark.imaginary_time_bark_run(np.zeros(dimension), initial_state,
                                 max_pool_size=max_pool_size, tau=TAU)
    if not np.array_equal(order, np.array(bark.projection.pool)):
        raise RuntimeError("the replay chose other states than BARK")
    steps["True_Weight"] = np.abs(ground_state[steps["State"].to_numpy()]) ** 2
    # Number of 1 bits: the magnetization sector, which the field terms change by one.
    steps["Ones"] = [bin(state).count("1") for state in steps["State"].tolist()]
    steps["Budget_Fraction"] = steps["Pool_Size"] / dimension
    initial_weight = float(np.abs(ground_state[initial_state]) ** 2)
    return steps, scored, initial_weight


def example_runs(shard_dir: Path, tau_folder: Path) -> list:
    """
    The cells and initial states of the three runs of the tau figure, which
    TauDependence.py has written to tau_folder from the shards in shard_dir.
    """
    curves = pd.read_csv(tau_folder / "tau_dependence.csv")
    shards = tau_study.load_shards(shard_dir)
    panels = tau_study.choose_panels(tau_study.per_run(curves, shards))
    args = SimpleNamespace(**tau_study.STUDY, num_sites=[paper.MAIN_N],
                           shard_dir=str(shard_dir))
    cells = {study.cell_key(cell): cell for cell in study.study_cells(args)}
    return [(run, cells[tuple(run[:-1])], int(run[-1])) for run in panels]


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #

def draw(traces: list) -> plt.Figure:
    paper.apply_style()
    fig, axes = plt.subplots(1, len(traces), layout="constrained", sharey=True,
                             figsize=(paper.TEXT_WIDTH, paper.INFIDELITY_HEIGHT + 0.75))
    violet = dict((name, colour) for name, colour, *_ in study.ALGORITHMS)["Imaginary-Time BARK"]
    for ax, letter, title, (steps, scored, _) in zip(axes, string.ascii_lowercase,
                                                    tau_study.PANEL_TITLES, traces):
        ax.scatter(scored[:, 0], np.clip(scored[:, 1], WEIGHT_FLOOR, 1.0), s=1.0, color=violet,
                   alpha=0.06, linewidths=0, rasterized=True, zorder=1)
        ax.scatter(steps["Pool_Size"], np.clip(steps["True_Weight"], WEIGHT_FLOOR, 1.0), s=1.5,
                   color=paper.INK, alpha=0.6, linewidths=0, rasterized=True, zorder=2)
        ax.plot(steps["Pool_Size"], steps["C"], color=violet, linewidth=1.2, zorder=3)
        paper.style(ax)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1.5, steps["Pool_Size"].max() * 1.15)
        ax.set_ylim(WEIGHT_FLOOR / 3, 3.0)
        ax.yaxis.set_major_locator(LogLocator(numticks=6))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_minor_locator(NullLocator())
        ax.set_title(f"({letter})", loc="left", fontweight="bold")
        ax.set_title(title)
        ax.set_xlabel(r"Bitstrings $K$")
    axes[0].set_ylabel("Weight")
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=3, color=violet,
                      alpha=0.4),
               Line2D([], [], color=violet, linewidth=1.2),
               Line2D([], [], linestyle="none", marker="o", markersize=2.5, color=paper.INK)]
    labels = [r"$q(x)$ of the new neighbours", r"$C(x)$ of the state chosen",
              r"$|\langle x|\psi_0\rangle|^2$ of the state chosen"]
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    return fig


def write_labels(runs: list, traces: list, path: Path) -> None:
    lines = [NAME, "",
             f"IT-BARK at tau = {TAU:g}, replayed; per pool size K: q(x) of every new neighbour "
             "of the last pooled state (cloud), C of the state chosen (line), and the true "
             f"ground-state weight of the state chosen (dots); weights below {WEIGHT_FLOOR:g} "
             "drawn at it.", ""]
    for letter, title, (run, _, _), (steps, scored, initial_weight) in zip(
            string.ascii_lowercase, tau_study.PANEL_TITLES, runs, traces):
        info = dict(zip(RUN_KEY, run))
        at = steps.set_index("Pool_Size")
        stale = (steps["Pool_Size"] - steps["Set_At"]).to_numpy()
        ratio = np.log10(np.clip(steps["True_Weight"], WEIGHT_FLOOR, 1.0) / steps["C"])
        lines += [
            f"  ({letter}) {title}: {info['Dimensions']}D, delta = {info['Delta']:g}, bonds up "
            f"to distance {info['Max_Distance']}, J_1 = {info['J']:g}, B = ({info['Bx']:g}, "
            f"{info['By']:g}, {info['Bz']:g}), initial state {info['Initial_State_Index']} "
            f"(true weight {initial_weight:.3g})",
            "      C of the state chosen at K = " + ", ".join(
                f"{size}: {at.loc[size, 'C']:.2g} (true weight {at.loc[size, 'True_Weight']:.2g})"
                for size in QUOTED_SIZES if size in at.index),
            f"      {len(scored)} weights scored, {steps['New_Neighbours'].median():.0f} new "
            f"neighbours per iteration (median); {np.mean(stale == 0):.0%} of the states are "
            f"chosen in the iteration that scored them, the median one {np.median(stale):.0f} "
            "iterations later",
            f"      log10(true weight / C) of the states chosen: median {np.median(ratio):.1f}, "
            f"10% / 90% quantile {np.quantile(ratio, 0.1):.1f} / {np.quantile(ratio, 0.9):.1f}; "
            f"Spearman correlation of C and true weight "
            f"{steps['C'].corr(steps['True_Weight'], method='spearman'):.2f}",
        ]
    path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="folder the figure and its data are written to, and in "
                             "which TauDependence.py has written tau_dependence.csv")
    parser.add_argument("--shards", type=Path, default=tau_study.DEFAULT_SHARDS,
                        help="shard folder of the study")
    parser.add_argument("--format", default="pdf", choices=("pdf", "png", "svg"),
                        help="file format of the figure")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    runs = example_runs(args.shards, args.output)
    traces = []
    for run, cell, initial_state in runs:
        traces.append(trace(cell, initial_state))
        print(f"traced {dict(zip(RUN_KEY, run))}")
    table = pd.concat([steps.assign(**dict(zip(RUN_KEY, run)))
                       for (run, _, _), (steps, _, _) in zip(runs, traces)], ignore_index=True)
    table = table[RUN_KEY + [c for c in table.columns if c not in RUN_KEY]]
    table.to_csv(args.output / f"{NAME}.csv", index=False)
    print(f"Wrote {args.output / f'{NAME}.csv'}")
    paper.save(draw(traces), args.output / f"{NAME}.{args.format}")
    write_labels(runs, traces, args.output / f"{NAME}_labels.txt")


if __name__ == "__main__":
    main()
