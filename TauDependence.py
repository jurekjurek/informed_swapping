"""
Figure of the paper: how imaginary-time BARK depends on its imaginary time tau.

``BARK.imaginary_time_bark_run`` scores a candidate x by the weight that an
imaginary-time evolution of length tau puts on it, in the two-level system of x
and the last pooled state. For small tau that weight is (tau |H_xl|)^2 to leading
order, so the candidates are ranked by their coupling alone; for large tau it
saturates at the ground-state weight of the two-level system. Study v6 runs at
the default tau = 0.3, in between.

This script re-runs IT-BARK at every tau of TAUS on a random sample of the
N = MAIN_N runs of study v6 -- the Hamiltonians and initial states of the paper
figures, with the same cells dropped -- and draws two figures in the style of
PaperFigures.py.

The paper's, one column wide: one line per run, its infidelity relative to
the default tau against tau, with SKQD's -- median and quartiles over the
runs -- for scale. Flat lines mean tau does not matter.

A detailed one, two columns wide, for the authors and the supplement:

    (a)      every run of the sample: how far its infidelity moves when tau is
             changed from the default, at every tau, next to how far it moves
             when IT-BARK is replaced by SKQD -- the scale against which a
             change matters;
    (b)-(d)  three of the runs: the infidelity against the number of
             bitstrings, one line per tau of PLOT_TAUS, with SKQD and the
             ceiling of the same run, read from the study's shards.

Panel (a) shows the whole sample, so that the three examples hide nothing: the
reader sees where they sit, the most sensitive run included.

Measure. A curve is summarized by its average log10(1 - F) along the K / 2^N
axis of the figure -- the area under the
curve as drawn, divided by the width of the axis -- with 1 - F floored at
METRIC_FLOOR. Averaging over the log-spaced budget grid instead would put half
the weight on the first per cent of the axis, where the figure shows nothing,
and differences between 1e-13 and 1e-15 are rounding. Both figures show, per
run, the difference of this average from the one at DEFAULT_TAU: as a factor in
the paper's figure (a ratio of geometric means of 1 - F), in decades in panel (a).

Which three. A run's sensitivity to tau is the spread of that average over
TAUS. Among the sampled runs
without a level crossing (whose infidelity never rises by more than CLEAN_RISE
decades as bitstrings are added; there 1 - F jumps between sectors and says
little about tau), the panels show the runs at the PANEL_QUANTILES of that
spread: a typical run, a run in the most sensitive 10%, and the most sensitive
one.

Speed-up. The diagonalization after every step is only a metric: the selection
never reads it. So each run is made with it skipped, keeping only the order in
which the pool grows, and the fidelity is computed at the budget grid points
alone -- once per distinct pool, which different tau often share. Every pool
is diagonalized exactly; at tau = 0.3 the result is compared with the study's
own IT-BARK curve of the same run, see ``compare_with_study``.

Writes to the output folder:

    figA5_tau_dependence.pdf     the paper's figure
    figA5_tau_dependence_runs.pdf  the detailed figure
    tau_dependence.csv           every curve of the sample, per tau
    tau_dependence_labels.txt    what each panel holds and the statistics of
                                 the sample, for the caption and the text

Usage
-----
    python TauDependence.py               # sample and draw (about 15 min on 8 cores)
    python TauDependence.py --plot-only   # redraw from tau_dependence.csv
"""

import argparse
import hashlib
import os
import string
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, MultipleLocator, NullLocator

import EqualNumberOfBitstrings as study
import PaperFigures as paper
from BARK import BARK
from ClusterStudy import solve_ground_state
from Subspace import lowest_eigenspace_fidelity

DEFAULT_SHARDS = Path("bitstring_shards_heisenberg_v6")
DEFAULT_OUTPUT = Path("PaperFigures_v6")
NAME = "figA5_tau_dependence"
DETAIL_NAME = "figA5_tau_dependence_runs"
# The paper's figure is one column of revtex wide, 246 pt.
COLUMN_WIDTH = 3.4
OVERVIEW_HEIGHT = 2.2

# The selection of study v6, as submit_bitstrings.sh runs it; only N = MAIN_N is
# used. Must match the study, or the cells are selected anew.
STUDY = dict(num_hamiltonians=20, num_initial_states=6, dimensions=[1, 2],
             deltas=[0.0, 0.5, 1.0, 2.0, 5.0, 10.0], distances=[1, 2, 3], balanced=True)
GRID_POINTS = 30
MAX_FRACTION = 0.5

# Below 10^-2 and above 10 the selection hardly changes any more: from 10^-2 to
# 10^-3, and from 10 to 100, all but a few of the runs move by less than 0.1
# decades. The outer two show that the limits are reached.
TAUS = (1e-3, 1e-2, 1e-1, 0.3, 1.0, 10.0, 100.0)
DEFAULT_TAU = 0.3
PLOT_TAUS = (1e-2, 1e-1, 0.3, 1.0, 10.0)
# One-hue violet ramp, light to dark with tau; tau = 0.3 gets the colour of
# imaginary-time BARK in the other figures. Validated as an ordinal ramp
# (monotone lightness, steps >= 0.06 apart in OKLCH L, light end 2.8:1 on white).
TAU_COLOURS = ("#a08ef0", "#8269e9", "#6a4ce2", "#4f32bd", "#341f86")
# Drawn light to dark with shrinking width, so that where the curves coincide
# -- in most runs, everywhere -- they show as nested stripes instead of the last
# one hiding the others.
TAU_WIDTHS = (3.0, 2.3, 1.7, 1.15, 0.7)

SAMPLE_RUNS = 80
SAMPLE_SEED = 1
# Floor of 1 - F in the statistics: below it, the infidelity is within reach of
# rounding in the fidelity, and two curves that differ there do not differ.
METRIC_FLOOR = 1e-10
# Largest rise of log10(1 - F) from one budget to the next of a run drawn as a
# panel: a factor of two.
CLEAN_RISE = np.log10(2.0)
PANEL_QUANTILES = (0.5, 0.9, 1.0)
PANEL_TITLES = ("Typical run", "Sensitive run", "Most sensitive run")
SUMMARY_TITLE = "All runs"
# A change of the average log10(1 - F) smaller than this, in decades -- a factor
# of 1.26 in 1 - F -- counts as none in the statistics.
NEGLIGIBLE = 0.1
# Panel (a): the runs of a column are spread evenly over this half-width, in
# random order, and SKQD is set apart from the tau columns by this gap.
JITTER = 0.3
JITTER_SEED = 0
SKQD_GAP = 0.6

# Two fidelities of the same pool agree to this, up to the eigensolver.
CHECK_TOLERANCE = 1e-6

RUN_KEY = study.RUN_KEY


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #

def load_shards(shard_dir: Path) -> pd.DataFrame:
    """The study's rows at N = MAIN_N, with the cells the paper figures drop dropped."""
    data = pd.concat([pd.read_csv(path) for path in sorted(shard_dir.glob("shard_*.csv"))],
                     ignore_index=True)
    data = data[data["Number_of_Sites"] == paper.MAIN_N]
    return study.drop_small_gaps(study.drop_trivial_ground_states(data))


def sample_runs(shards: pd.DataFrame, shard_dir: Path) -> list:
    """SAMPLE_RUNS cells of the shards, each with one of its initial states."""
    args = SimpleNamespace(**STUDY, num_sites=[paper.MAIN_N], shard_dir=str(shard_dir))
    kept = set(shards[study.CELL_KEY].drop_duplicates().itertuples(index=False, name=None))
    cells = [cell for cell in study.study_cells(args) if study.cell_key(cell) in kept]
    rng = np.random.default_rng(SAMPLE_SEED)
    chosen = rng.choice(len(cells), SAMPLE_RUNS, replace=False)
    return [(cells[i], int(cells[i].initial_states[rng.integers(len(cells[i].initial_states))]))
            for i in chosen]


def skip_diagonalization(block, previous_vector=None):
    """Stand-in for ``BARK.lowest_eigenpair``: the selection never reads it."""
    return 0.0, np.zeros(block.shape[0])


def tau_scan(task: tuple) -> list:
    """Fidelity against budget of one run, at every tau of TAUS."""
    cell, initial_state = task
    hamiltonian = study.build_hamiltonian(cell).tocsr()
    ground_state = solve_ground_state(hamiltonian, dense_limit=0)[0]
    dimension = hamiltonian.shape[0]
    budgets = study.budget_grid(dimension, GRID_POINTS, MAX_FRACTION)

    bark = BARK(hamiltonian)
    bark.lowest_eigenpair = skip_diagonalization
    bark.subspace_fidelity = lambda block, target: 0.0
    key = dict(zip(study.CELL_KEY, study.cell_key(cell)), Initial_State_Index=initial_state)
    fidelity_of = {}    # pool as a set -> fidelity; the order within it does not matter
    rows = []
    for tau in TAUS:
        bark.imaginary_time_bark_run(np.zeros(dimension), initial_state,
                                     max_pool_size=int(budgets[-1]), tau=tau)
        order = np.array(bark.projection.pool, dtype=np.int64)
        for budget in budgets:
            # A run that ran out of states keeps its last pool, as in fidelity_at_budget.
            pool = order[:budget]
            digest = hashlib.sha1(np.sort(pool).tobytes()).digest()
            if digest not in fidelity_of:
                fidelity_of[digest] = lowest_eigenspace_fidelity(
                    hamiltonian[pool][:, pool].toarray(), ground_state[pool])
            rows.append({**key, "Tau": tau, "Budget": int(budget),
                         "Budget_Fraction": budget / dimension,
                         "Fidelity": fidelity_of[digest]})
    return rows


def compute(shards: pd.DataFrame, shard_dir: Path) -> pd.DataFrame:
    tasks = sample_runs(shards, shard_dir)
    # One BLAS thread per worker, set before the workers start: the blocks are
    # small, and one worker per core is the better use of the cores.
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"
    # The cores this process may use: under SLURM the allocation, not the node.
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    processes = min(cores or 1, len(tasks))
    print(f"IT-BARK at {len(TAUS)} tau on {len(tasks)} runs, {processes} processes", flush=True)
    rows = []
    with get_context("spawn").Pool(processes) as pool:
        for done, chunk in enumerate(pool.imap_unordered(tau_scan, tasks), start=1):
            rows += chunk
            print(f"  {done}/{len(tasks)} runs", flush=True)
    return pd.DataFrame(rows).sort_values(RUN_KEY + ["Tau", "Budget"], ignore_index=True)


def compare_with_study(curves: pd.DataFrame, shards: pd.DataFrame) -> str:
    """
    How closely the curves at tau = DEFAULT_TAU match the study's IT-BARK curves.

    From study v6 on they agree to round-off: the pools are the same -- the
    selection never reads the diagonalization, and the order of a full,
    unmodified run is the one used here -- and both read every pool with an
    exact diagonalization. Study v5 measured each pool with BARK's warm-started
    LOBPCG instead, which in some runs returned a vector other than the pool's
    ground state, by up to 0.15 in F.
    """
    study_rows = shards.loc[shards["Algorithm"] == "Imaginary-Time BARK",
                            RUN_KEY + ["Budget", "Fidelity"]]
    mine = curves[curves["Tau"] == DEFAULT_TAU]
    both = mine.merge(study_rows, on=RUN_KEY + ["Budget"], suffixes=("", "_Study"))
    if len(both) != len(mine):
        raise RuntimeError(f"only {len(both)} of {len(mine)} points found in the shards")
    difference = (both["Fidelity"] - both["Fidelity_Study"]).abs()
    runs_off = (difference > CHECK_TOLERANCE).groupby([both[c] for c in RUN_KEY]).any()
    report = (f"tau = {DEFAULT_TAU:g} against the study's IT-BARK curves: "
              f"{(difference <= CHECK_TOLERANCE).mean():.1%} of the points agree to "
              f"{CHECK_TOLERANCE:g} in F; {int(runs_off.sum())} of {len(runs_off)} runs differ "
              f"somewhere, by at most {difference.max():.2g}")
    print(report)
    return report


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #

def log_infidelity(rows: pd.DataFrame, floor: float = paper.INFIDELITY_FLOOR) -> pd.Series:
    return np.log10(np.clip(1.0 - rows["Fidelity"], floor, 1.0))


def along_axis(rows: pd.DataFrame, keys: list) -> pd.DataFrame:
    """
    Per curve: the average of log10(1 - F) along K / 2^N, and the largest rise
    of log10(1 - F) from one budget to the next, both with 1 - F floored at
    METRIC_FLOOR.
    """
    rows = rows.assign(Log_Infidelity=log_infidelity(rows, METRIC_FLOOR)).sort_values("Budget")

    def summary(curve):
        x, y = curve["Budget_Fraction"].to_numpy(), curve["Log_Infidelity"].to_numpy()
        return pd.Series({"Average": np.trapezoid(y, x) / (x[-1] - x[0]),
                          "Rise": np.diff(y, prepend=np.inf).max()})
    return rows.groupby(keys)[["Budget_Fraction", "Log_Infidelity"]].apply(summary)


def per_run(curves: pd.DataFrame, shards: pd.DataFrame) -> pd.DataFrame:
    """
    One row per run: its average log10(1 - F) along K / 2^N at every tau
    (columns named by tau) and for SKQD, the spread over tau, and whether the run
    is clean, i.e. free of level crossings.
    """
    summary = along_axis(curves, RUN_KEY + ["Tau"])
    table = summary["Average"].unstack("Tau")
    table["SKQD"] = along_axis(shards[shards["Algorithm"] == "SKQD"], RUN_KEY)["Average"]
    table["Spread"] = table[list(TAUS)].max(axis=1) - table[list(TAUS)].min(axis=1)
    table["Clean"] = summary["Rise"].groupby(RUN_KEY).max() <= CLEAN_RISE
    return table


def choose_panels(table: pd.DataFrame) -> list:
    """The clean runs at the PANEL_QUANTILES of the spread over tau."""
    clean = table[table["Clean"]].sort_values("Spread")
    positions = [int(round(q * (len(clean) - 1))) for q in PANEL_QUANTILES]
    return list(clean.index[positions])


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #

def of_run(rows: pd.DataFrame, run: tuple) -> pd.DataFrame:
    mask = np.logical_and.reduce([rows[column] == value for column, value in zip(RUN_KEY, run)])
    return rows[mask].sort_values("Budget")


def change_from_default(table: pd.DataFrame) -> pd.DataFrame:
    """
    Per run, the average log10(1 - F) at every other tau and for SKQD, minus the
    one at DEFAULT_TAU: positive is worse than the default.
    """
    columns = [tau for tau in TAUS if tau != DEFAULT_TAU] + ["SKQD"]
    return table[columns].sub(table[DEFAULT_TAU], axis=0)


def tau_tick(tau: float) -> str:
    exponent = np.log10(tau)
    if abs(exponent) >= 2 and exponent == round(exponent):
        return rf"$10^{{{int(round(exponent))}}}$"
    return f"{tau:g}"


def draw_summary(ax: plt.Axes, table: pd.DataFrame) -> None:
    """Panel (a): every run, one dot per tau and one for SKQD; bars at the medians."""
    change = change_from_default(table)
    positions = np.arange(change.shape[1], dtype=float)
    positions[-1] += SKQD_GAP
    references = {name: (colour, marker) for name, colour, marker, _ in study.ALGORITHMS}
    rng = np.random.default_rng(JITTER_SEED)
    for position, column in zip(positions, change.columns):
        colour, marker = references["SKQD" if column == "SKQD" else "Imaginary-Time BARK"]
        values = change[column].to_numpy()
        offsets = rng.permutation(np.linspace(-JITTER, JITTER, len(values)))
        ax.scatter(position + offsets, values, s=6, marker=marker, color=colour, alpha=0.7,
                   edgecolors="white", linewidths=0.3, zorder=3)
        median = np.median(values)
        ax.plot([position - JITTER - 0.08, position + JITTER + 0.08], [median, median],
                color=paper.INK, linewidth=1.1, solid_capstyle="butt", zorder=4)
    ax.axhline(0.0, color=paper.MUTED_INK, linewidth=0.7, zorder=2)
    ax.axvline((positions[-2] + positions[-1]) / 2, color=study.GRID_KWARGS["color"],
               linewidth=0.6, zorder=1)
    paper.style(ax)
    ax.grid(False, axis="x")
    ax.set_xticks(positions, [tau_tick(tau) for tau in change.columns[:-1]] + ["SKQD"])
    ax.tick_params(axis="x", length=0)
    left, right = positions[0] - 0.6, positions[-1] + 0.6
    ax.set_xlim(left, right)
    # Room above and below the dots for the two direction labels.
    ax.set_ylim(change.min().min() - 0.6, change.max().max() + 0.6)
    ax.yaxis.set_major_locator(MultipleLocator(1))
    # The x label belongs to the tau columns only, not to SKQD.
    ax.set_xlabel(r"$\tau$")
    ax.xaxis.set_label_coords((positions[:-1].mean() - left) / (right - left), -0.12)
    ax.set_ylabel(f"Change in $\\log_{{10}}(1-F)$\nfrom $\\tau = {DEFAULT_TAU:g}$")
    for y, text, va in ((0.99, r"$\uparrow$ worse", "top"), (0.01, r"$\downarrow$ better", "bottom")):
        ax.text(0.02, y, text, transform=ax.transAxes, va=va, ha="left", fontsize=7,
                color=paper.MUTED_INK)


def draw_overview(table: pd.DataFrame) -> plt.Figure:
    """
    The paper's figure: per run, the infidelity relative to DEFAULT_TAU against
    tau, and SKQD's, median and quartiles over the runs, for scale.
    """
    paper.apply_style()
    fig, ax = plt.subplots(layout="constrained", figsize=(COLUMN_WIDTH, OVERVIEW_HEIGHT))
    colours = {name: colour for name, colour, *_ in study.ALGORITHMS}
    decades = table[list(TAUS)].sub(table[DEFAULT_TAU], axis=0)
    skqd = change_from_default(table)["SKQD"].quantile([0.25, 0.5, 0.75]).to_numpy()

    ax.axhspan(10.0 ** skqd[0], 10.0 ** skqd[2], color=colours["SKQD"], alpha=0.15,
               linewidth=0, zorder=1)
    ax.axhline(10.0 ** skqd[1], color=colours["SKQD"], linestyle="--", linewidth=1.2, zorder=1)
    for run in decades.to_numpy():
        ax.plot(TAUS, 10.0 ** run, color=colours["Imaginary-Time BARK"], linewidth=0.6,
                alpha=0.35, zorder=2)
    ax.axvline(DEFAULT_TAU, color=paper.MUTED_INK, linewidth=0.6, linestyle=":", zorder=0)

    ax.set_xscale("log")
    ax.set_yscale("log")
    paper.style(ax)
    ax.set_xlim(TAUS[0], TAUS[-1])
    bound = max(decades.abs().max().max(), abs(skqd[2])) + 0.3
    ax.set_ylim(10.0 ** -bound, 10.0 ** bound)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(numticks=8))
        axis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"Imaginary time $\tau$")
    ax.set_ylabel(rf"Infidelity relative to $\tau = {DEFAULT_TAU:g}$")
    handles = [Line2D([], [], color=colours["Imaginary-Time BARK"], linewidth=0.8),
               (Patch(color=colours["SKQD"], alpha=0.15, linewidth=0),
                Line2D([], [], color=colours["SKQD"], linestyle="--", linewidth=1.2))]
    fig.legend(handles, ["IT-BARK, each run", "SKQD, median and quartiles"],
               loc="outside upper center", ncol=2, frameon=False, handlelength=1.8,
               columnspacing=1.2)
    return fig


def draw(curves: pd.DataFrame, shards: pd.DataFrame, table: pd.DataFrame,
         panels: list) -> plt.Figure:
    paper.apply_style()
    fig, axes = plt.subplots(1, len(panels) + 1, layout="constrained",
                             width_ratios=[1.45] + [1] * len(panels),
                             figsize=(paper.TEXT_WIDTH, paper.INFIDELITY_HEIGHT + 0.75))
    draw_summary(axes[0], table)
    axes[0].set_title("(a)", loc="left", fontweight="bold")
    axes[0].set_title(SUMMARY_TITLE)
    references = {name: (colour, marker, linestyle)
                  for name, colour, marker, linestyle in study.ALGORITHMS}
    for ax, letter, title, run in zip(axes[1:], string.ascii_lowercase[1:], PANEL_TITLES,
                                      panels):
        rows = of_run(curves, run)
        for tau, colour, width in zip(PLOT_TAUS, TAU_COLOURS, TAU_WIDTHS):
            line = rows[rows["Tau"] == tau]
            ax.plot(line["Budget_Fraction"], 10.0 ** log_infidelity(line), color=colour,
                    linewidth=width, solid_capstyle="butt", label=rf"$\tau = {tau:g}$", zorder=2)
        for name in ("SKQD", "Ceiling"):
            colour, marker, linestyle = references[name]
            line = of_run(shards[shards["Algorithm"] == name], run)
            ax.plot(line["Budget_Fraction"], 10.0 ** log_infidelity(line), color=colour,
                    linestyle=linestyle, linewidth=1.2, marker=marker, markersize=2.5,
                    markevery=paper.MARK_EVERY, label=name, zorder=1 if name == "Ceiling" else 3)
        paper.style(ax)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(numticks=5))
        ax.yaxis.set_minor_locator(NullLocator())
        # Each run has a y-range of its own; sharing one would flatten the
        # shallow runs to a sliver.
        paper.share_ylimits([ax])
        ax.set_xlim(*paper.budget_limits(rows))
        ax.set_title(f"({letter})", loc="left", fontweight="bold")
        ax.set_title(title)
        ax.set_xlabel(r"Bitstrings $K/2^N$")
    axes[1].set_ylabel(r"Infidelity $1-F$")
    paper.figure_legend(fig, axes[1])
    return fig


def write_labels(table: pd.DataFrame, panels: list, curves: pd.DataFrame, comparison: str,
                 path: Path) -> None:
    """What every panel holds, and the statistics of the sample, for the caption."""
    taus = list(TAUS)
    worst = table[taus].max(axis=1)
    default = table[DEFAULT_TAU]

    def against_default(tau: float) -> str:
        better = (table[tau] < default - 0.1).mean()
        worse = (table[tau] > default + 0.1).mean()
        return (f"tau = {tau:g} is better than tau = {DEFAULT_TAU:g} by more than 0.1 "
                f"decades in {better:.0%} of the runs, worse in {worse:.0%}")

    change = change_from_default(table)
    within = lambda column: (change[column].abs() < NEGLIGIBLE).mean()
    tau_columns = [column for column in change.columns if column != "SKQD"]
    largest = change[tau_columns].abs().max(axis=1)
    lines = [
        f"{NAME}: per run, the average log10(1 - F) at every tau minus the one at tau = "
        f"{DEFAULT_TAU:g}, drawn as a factor 10^difference; SKQD's difference, median and "
        "quartiles over the runs, for scale. The numbers of panel (a) below hold for it too.",
        "",
        DETAIL_NAME, "",
        f"  (a) {SUMMARY_TITLE}: per run, the average log10(1 - F) at each other tau and for "
        f"SKQD minus the one of IT-BARK at tau = {DEFAULT_TAU:g}, in decades (positive is worse); "
        "bars at the medians.",
        "      Runs within " + f"{NEGLIGIBLE:g} decades of tau = {DEFAULT_TAU:g}: "
        + ", ".join(f"tau = {tau:g} {within(tau):.0%}" for tau in tau_columns)
        + f"; all of them {(largest < NEGLIGIBLE).mean():.0%}.",
        "      Largest change: " + ", ".join(
            f"tau = {tau:g} {change[tau].min():+.2f} / {change[tau].max():+.2f}"
            for tau in tau_columns) + ".",
        f"      SKQD: median {change['SKQD'].median():+.2f}, 10% quantile "
        f"{change['SKQD'].quantile(0.1):+.2f}, worse than the default in "
        f"{(change['SKQD'] > 0).mean():.0%} of the runs; quartiles as factors "
        + " / ".join(f"{10 ** q:.2g}" for q in change["SKQD"].quantile([0.25, 0.5, 0.75]))
        + ". The largest change over tau exceeds "
        f"the gap to SKQD in {int((largest > change['SKQD']).sum())} of {len(change)} runs.",
    ]
    for letter, title, run in zip(string.ascii_lowercase[1:], PANEL_TITLES, panels):
        info = dict(zip(RUN_KEY, run))
        first = of_run(curves[curves["Tau"] == DEFAULT_TAU], run).iloc[0]
        lines.append(f"  ({letter}) {title}: N = {info['Number_of_Sites']}, "
                     f"{info['Dimensions']}D, delta = {info['Delta']:g}, "
                     f"bonds up to distance {info['Max_Distance']}, J_1 = {info['J']:g}, "
                     f"B = ({info['Bx']:g}, {info['By']:g}, {info['Bz']:g}), "
                     f"initial state {info['Initial_State_Index']} "
                     f"(overlap {first['Fidelity']:.3g}); spread over tau "
                     f"{table.loc[run, 'Spread']:.2f} decades")
    lines += [
        "",
        f"Lines: imaginary-time BARK at tau = {', '.join(f'{t:g}' for t in PLOT_TAUS)} "
        f"(light to dark); SKQD and the ceiling of the same run, from study v6.",
        f"Panels: the clean runs (no rise of 1 - F by more than a factor "
        f"{10 ** CLEAN_RISE:g} between budgets) at quantiles "
        f"{', '.join(f'{q:g}' for q in PANEL_QUANTILES)} of the spread over tau.",
        "",
        f"Sample: {len(table)} random runs at N = {paper.MAIN_N} from study v6 "
        f"({int(table['Clean'].sum())} clean), tau = {', '.join(f'{t:g}' for t in taus)}.",
        f"Average of log10(1 - F) along K / 2^N, 1 - F floored at {METRIC_FLOOR:g}; "
        "its spread over tau, in decades:",
        "  " + ", ".join(f"{q:.0%} quantile {table['Spread'].quantile(q):.2f}"
                         for q in (0.25, 0.5, 0.75, 0.9))
        + f", max {table['Spread'].max():.2f}",
        f"Of the runs, {(table['Spread'] < 0.1).mean():.0%} change by less than 0.1 decades "
        "over all tau.",
        f"Against the default: {against_default(min(PLOT_TAUS))}; "
        f"{against_default(max(PLOT_TAUS))}.",
        f"IT-BARK beats SKQD in this average at every tau in "
        f"{(worst < table['SKQD']).mean():.0%} of the runs, at tau = {DEFAULT_TAU:g} in "
        f"{(default < table['SKQD']).mean():.0%}.",
        "",
        comparison + ".",
    ]
    path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {path}")


# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--shards", type=Path, default=DEFAULT_SHARDS,
                        help="shard folder of study v6")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="folder the figure and its data are written to")
    parser.add_argument("--format", default="pdf", choices=("pdf", "png", "svg"),
                        help="file format of the figure")
    parser.add_argument("--plot-only", action="store_true",
                        help="redraw from the saved tau_dependence.csv")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    data_path = args.output / "tau_dependence.csv"
    shards = load_shards(args.shards)
    if args.plot_only:
        curves = pd.read_csv(data_path)
    else:
        curves = compute(shards, args.shards)
        curves.to_csv(data_path, index=False)
        print(f"Wrote {data_path}")
    comparison = compare_with_study(curves, shards)

    table = per_run(curves, shards)
    panels = choose_panels(table)
    paper.save(draw_overview(table), args.output / f"{NAME}.{args.format}")
    paper.save(draw(curves, shards, table, panels), args.output / f"{DETAIL_NAME}.{args.format}")
    write_labels(table, panels, curves, comparison, args.output / "tau_dependence_labels.txt")


if __name__ == "__main__":
    main()
