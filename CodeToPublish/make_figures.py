"""
Figs. 1 to A4: BARK against SKQD on the Heisenberg Hamiltonians, from
data/heisenberg_results.csv.gz (written by run_study.py).

    python make_figures.py                      # -> figures/*.pdf
    python make_figures.py --format png

Each panel shows the median infidelity 1 - F over the runs against the number
of bitstrings K / 2^N, with the 45%-55% quantiles of log(1 - F) as a band, and
underneath the fraction of runs that have converged (1 - F < 1e-4).
"""
import argparse
import string
from collections import namedtuple
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.text import Annotation
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator
from matplotlib.transforms import Bbox

HERE = Path(__file__).resolve().parent
DATA = HERE / "data/heisenberg_results.csv.gz"
OUTPUT = HERE / "figures"

CELL_KEY = ["Hamiltonian_Index", "Number_of_Sites", "Dimensions", "Delta", "J", "Bx", "By",
            "Bz", "Max_Distance"]
RUN_KEY = CELL_KEY + ["Initial_State_Index"]

MAIN_N = 12                         # system size of the main-text figures
TRIVIAL_GROUND_STATE = 1.0 - 1e-10  # cells whose ground state is one basis state are dropped
MIN_GAP = 1e-4                      # cells with a smaller gap E_1 - E_0 are dropped
CONVERGED = 1e-4                    # a run has converged below this infidelity
INFIDELITY_FLOOR = 1e-16            # exact runs are drawn here
ALTERNATIVE_FLOOR = 1e-8            # the second floor of Fig. A4
BAND_QUANTILES = (0.45, 0.55)
NUM_BINS = 3                        # quantile bins of the ground-state density
OVERLAP_EDGES = np.array([0.0, 2e-3, 2e-2, 1.0])
MATCHED_SEED = 0
GSDENS_SYMBOL = r"\rho_0"
OVERLAP_SYMBOL = r"|\langle b_0|\psi_0\rangle|^2"

TEXT_WIDTH = 7.05                   # inches, two-column revtex
INFIDELITY_HEIGHT = 1.55
CONVERGED_HEIGHT = 0.95
INK = "#2b2a28"
MUTED_INK = "#6b6a66"
GRID_KWARGS = dict(color="#c9c8c3", linewidth=0.6, alpha=0.7)
ALGORITHMS = (
    # name      colour     marker  linestyle
    ("BARK",    "#6a4ce2", "D",    (0, (5, 1.5, 1, 1.5, 1, 1.5))),
    ("SKQD",    "#eb6834", "s",    "--"),
    ("Ceiling", "#52514e", None,   ":"),
)
BANDED = ("BARK", "SKQD")
BAND_ALPHA = 0.15
MARK_EVERY = 2

Panel = namedtuple("Panel", ["title", "group", "label"], defaults=(None,))


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def load(path) -> pd.DataFrame:
    """The runs, without the cells whose ground state is trivial or (quasi-)degenerate."""
    data = pd.read_csv(path)
    data["Budget_Fraction"] = data["Budget"] / 2 ** data["Number_of_Sites"]
    ceiling = data[(data["Algorithm"] == "Ceiling") & (data["Budget"] == 1)]
    trivial = ceiling.loc[ceiling["Fidelity"] >= TRIVIAL_GROUND_STATE, CELL_KEY]
    small_gap = data.loc[data["Gap"] < MIN_GAP, CELL_KEY]
    dropped = pd.concat([trivial, small_gap]).drop_duplicates().set_index(CELL_KEY).index
    return data[~data.set_index(CELL_KEY).index.isin(dropped)].copy()


def summarize(group: pd.DataFrame, floor: float = INFIDELITY_FLOOR) -> pd.DataFrame:
    """
    Per algorithm and budget: median, BAND_QUANTILES, mean and standard error of
    log10(1 - F), and the fraction of converged runs. Every run is read as a step
    function on the union of the budget fractions of the group.
    """
    group = group.assign(Log_Infidelity=np.log10(np.clip(1.0 - group["Fidelity"], floor, 1.0)))
    wide = group.pivot_table(index="Budget_Fraction", columns=RUN_KEY + ["Algorithm"],
                             values="Log_Infidelity").ffill()
    frame = wide.melt(ignore_index=False, value_name="Log_Infidelity").reset_index()
    frame = frame.dropna(subset=["Log_Infidelity"])
    frame["Converged"] = frame["Log_Infidelity"] < np.log10(CONVERGED)
    groups = frame.groupby(["Algorithm", "Budget_Fraction"])
    values = groups["Log_Infidelity"]
    stats = values.agg(median="median", mean="mean", std="std", runs="count")
    stats["q_low"] = values.quantile(BAND_QUANTILES[0])
    stats["q_high"] = values.quantile(BAND_QUANTILES[1])
    stats["sem"] = stats["std"].fillna(0.0) / np.sqrt(stats["runs"])
    stats["converged"] = groups["Converged"].mean()
    return stats.drop(columns="std").reset_index()


def runs_of(group: pd.DataFrame) -> pd.DataFrame:
    return group.drop_duplicates(RUN_KEY)


def bin_names(count: int) -> list:
    return ["low", "mid", "high"] if count == 3 else [f"q{i + 1}" for i in range(count)]


def apply_bins(values: pd.Series, edges: np.ndarray) -> pd.Series:
    return pd.cut(values, edges, labels=bin_names(edges.size - 1),
                  include_lowest=True).astype(str)


def binned(data: pd.DataFrame, column: str, num_sites: int) -> tuple:
    """The runs of one system size in equal-frequency bins of ``column``."""
    block = data[data["Number_of_Sites"] == num_sites]
    values = runs_of(block)[column].to_numpy(dtype=float)
    edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, NUM_BINS + 1)))
    labels = apply_bins(block[column], edges)
    return {name: rows for name, rows in block.groupby(labels)}, edges


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #

def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 8,
        "axes.edgecolor": MUTED_INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED_INK,
        "ytick.color": MUTED_INK,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    })


def style(ax: plt.Axes) -> None:
    ax.grid(True, which="major", **GRID_KWARGS)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def draw_line(ax, rows, name, colour, marker, linestyle, values) -> None:
    ax.plot(rows["Budget_Fraction"], values, color=colour, linestyle=linestyle,
            linewidth=1.2, marker=marker, markersize=2.5, markevery=MARK_EVERY,
            label=name, zorder=1 if name == "Ceiling" else 2)


def draw_infidelity(ax, stats: pd.DataFrame, statistic: str = "median") -> None:
    for name, colour, marker, linestyle in ALGORITHMS:
        rows = stats[stats["Algorithm"] == name].sort_values("Budget_Fraction")
        if rows.empty:
            continue
        if statistic == "median":
            centre, lower, upper = rows["median"], rows["q_low"], rows["q_high"]
        else:
            centre = rows["mean"]
            lower, upper = centre - rows["sem"], centre + rows["sem"]
        draw_line(ax, rows, name, colour, marker, linestyle, 10.0 ** centre.to_numpy())
        if name in BANDED:
            ax.fill_between(rows["Budget_Fraction"], 10.0 ** lower.to_numpy(),
                            10.0 ** upper.to_numpy(), color=colour, alpha=BAND_ALPHA,
                            linewidth=0)
    style(ax)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(numticks=5))
    ax.yaxis.set_minor_locator(NullLocator())


def draw_converged(ax, stats: pd.DataFrame) -> None:
    for name, colour, marker, linestyle in ALGORITHMS:
        rows = stats[stats["Algorithm"] == name].sort_values("Budget_Fraction")
        if not rows.empty:
            draw_line(ax, rows, name, colour, marker, linestyle, rows["converged"].to_numpy())
    style(ax)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=2))


def share_ylimits(infidelity_axes: list, converged_axes: list = ()) -> None:
    lowest = min(ax.dataLim.y0 for ax in infidelity_axes)
    pad = 10.0 ** (-0.04 * np.log10(lowest))
    for ax in infidelity_axes:
        ax.set_ylim(lowest / pad, pad)
    if converged_axes:
        highest = max(ax.dataLim.y1 for ax in converged_axes) or 1.0
        for ax in converged_axes:
            ax.set_ylim(-0.04 * highest, 1.04 * highest)


def budget_limits(group: pd.DataFrame) -> tuple:
    fractions = group["Budget_Fraction"]
    return fractions.min() / 1.3, fractions.max() * 1.3


def figure_legend(fig, ax) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False)


def pair_extent(top, bottom):
    """Where a row label goes: left of both y-axis labels, over the height of the pair."""
    def extent(renderer):
        labels = [ax.yaxis.label.get_window_extent(renderer) for ax in (top, bottom)]
        return Bbox.from_extents(min(box.x0 for box in labels),
                                 bottom.get_window_extent(renderer).y0,
                                 max(box.x1 for box in labels),
                                 top.get_window_extent(renderer).y1)
    return extent


def paired_figure(rows: list, row_labels: list = None) -> plt.Figure:
    """One pair of rows (infidelity, converged fraction) per entry of ``rows``, one column per panel."""
    num_cols = max(len(row) for row in rows)
    heights = [INFIDELITY_HEIGHT, CONVERGED_HEIGHT] * len(rows)
    fig, axes = plt.subplots(2 * len(rows), num_cols, layout="constrained",
                             figsize=(TEXT_WIDTH, sum(heights) + 0.35),
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    letters = iter(string.ascii_lowercase)
    legend_axis = None
    drawn = {draw_infidelity: [], draw_converged: []}

    for r, row in enumerate(rows):
        top, bottom = axes[2 * r], axes[2 * r + 1]
        stats = [summarize(panel.group) if panel.group is not None else None for panel in row]
        for draw, line in ((draw_infidelity, top), (draw_converged, bottom)):
            for c, (panel, panel_stats) in enumerate(zip(row, stats)):
                ax = line[c]
                if panel_stats is None:
                    ax.axis("off")
                    if draw is draw_infidelity:
                        ax.text(0.5, 0.5, f"{panel.title}\n(no runs in this bin)",
                                transform=ax.transAxes, ha="center", va="center",
                                color=MUTED_INK)
                    continue
                draw(ax, panel_stats)
                drawn[draw].append(ax)
                ax.set_xlim(*budget_limits(panel.group))
                ax.set_title(f"({next(letters)})", loc="left", fontweight="bold")
                if draw is draw_infidelity:
                    if panel.label:
                        ax.set_title(panel.label)
                    ax.tick_params(labelbottom=False)
                    legend_axis = legend_axis or ax
                if c > 0:
                    ax.tick_params(labelleft=False)
        top[0].set_ylabel(r"Infidelity $1-F$")
        bottom[0].set_ylabel("Fraction\nconverged")
        if row_labels is not None:
            fig.add_artist(Annotation(row_labels[r], xy=(0.0, 0.5),
                                      xycoords=pair_extent(top[0], bottom[0]),
                                      xytext=(-6, 0), textcoords="offset points",
                                      rotation=90, ha="right", va="center",
                                      fontweight="bold"))
        for c in range(len(row), num_cols):
            top[c].axis("off")
            bottom[c].axis("off")

    for ax in axes[-1]:
        ax.set_xlabel(r"Bitstrings $K/2^N$")
    share_ylimits(drawn[draw_infidelity], drawn[draw_converged])
    figure_legend(fig, legend_axis)
    return fig


# --------------------------------------------------------------------------- #
# Panels of the figures
# --------------------------------------------------------------------------- #

def by_size(data) -> list:
    sizes = sorted(data["Number_of_Sites"].unique())
    return [[Panel(f"$N = {n}$", data[data["Number_of_Sites"] == n], f"$N = {n}$")
             for n in sizes]]


def by_density(data, sizes: list, with_size: bool) -> list:
    """One row per system size, one panel per quantile bin of the ground-state density."""
    rows = []
    for n in sizes:
        groups, _ = binned(data, "Ground_State_Density", n)
        rows.append([Panel(name, groups.get(name), None if with_size else name)
                     for name in bin_names(NUM_BINS)])
    return rows


def by_matched_overlap(data, num_sites: int, with_size: bool = False) -> list:
    """
    One panel per bin of OVERLAP_EDGES, all holding the same Hamiltonians: each
    contributes one initial state (drawn with MATCHED_SEED) to every bin, or is
    left out if it has none in one of them.
    """
    block = data[data["Number_of_Sites"] == num_sites]
    runs = runs_of(block)[RUN_KEY + ["Overlap"]].copy()
    runs["Bin"] = apply_bins(runs["Overlap"], OVERLAP_EDGES).astype(str)
    names = bin_names(OVERLAP_EDGES.size - 1)
    filled = runs.groupby(CELL_KEY)["Bin"].transform("nunique") == len(names)
    chosen = runs[filled].groupby(CELL_KEY + ["Bin"]).sample(1, random_state=MATCHED_SEED)
    row = []
    for name in names:
        keys = chosen.loc[chosen["Bin"] == name, RUN_KEY]
        group = block.merge(keys, on=RUN_KEY)
        row.append(Panel(name, group if len(keys) else None, None if with_size else name))
    return [row]


def by_dimension(data) -> list:
    block = data[data["Number_of_Sites"] == MAIN_N]
    return [[Panel(f"{d}D", rows, f"{d}D") for d, rows in block.groupby("Dimensions")]]


def statistic_figure(data) -> plt.Figure:
    """Fig. A4: the N = MAIN_N runs as median, as mean, and as mean with a higher floor."""
    group = data[data["Number_of_Sites"] == MAIN_N]
    variants = (
        ("median", INFIDELITY_FLOOR, "Median"),
        ("mean", INFIDELITY_FLOOR, rf"Mean, floor $10^{{{np.log10(INFIDELITY_FLOOR):.0f}}}$"),
        ("mean", ALTERNATIVE_FLOOR, rf"Mean, floor $10^{{{np.log10(ALTERNATIVE_FLOOR):.0f}}}$"),
    )
    fig, axes = plt.subplots(1, len(variants), layout="constrained", sharey=True,
                             figsize=(TEXT_WIDTH, INFIDELITY_HEIGHT + 0.75))
    for ax, letter, (statistic, floor, label) in zip(axes, string.ascii_lowercase, variants):
        draw_infidelity(ax, summarize(group, floor), statistic)
        ax.set_xlim(*budget_limits(group))
        ax.set_title(f"({letter})", loc="left", fontweight="bold")
        ax.set_title(label)
        ax.set_xlabel(r"Bitstrings $K/2^N$")
    axes[0].set_ylabel(r"Infidelity $1-F$")
    share_ylimits(list(axes))
    figure_legend(fig, axes[0])
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--format", default="pdf", choices=("pdf", "png", "svg"))
    args = parser.parse_args()

    apply_style()
    data = load(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    others = sorted(n for n in data["Number_of_Sites"].unique() if n != MAIN_N)
    labels = [f"$N = {n}$" for n in others]
    figures = {
        "fig1_system_size": paired_figure(by_size(data)),
        "fig2_ground_state_density": paired_figure(by_density(data, [MAIN_N], False)),
        "fig3_initial_overlap": paired_figure(by_matched_overlap(data, MAIN_N)),
        "figA1_lattice_dimension": paired_figure(by_dimension(data)),
        "figA2_ground_state_density_other_N": paired_figure(
            by_density(data, others, True), labels),
        "figA3_initial_overlap_other_N": paired_figure(
            [row for n in others for row in by_matched_overlap(data, n, True)], labels),
        "figA4_choice_of_statistic": statistic_figure(data),
    }
    for name, fig in figures.items():
        path = args.output / f"{name}.{args.format}"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
