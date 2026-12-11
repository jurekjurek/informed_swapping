"""
Distributed fidelity-at-fixed-budget study, for a SLURM job array.

This is the counterpart to ClusterStudy.py. There, the target fidelity was fixed
and the question was how many bitstrings each protocol needs to reach it. Here
nothing is fixed: both protocols run until they finish, and the comparison is
the fidelity reached with a given number of unique bitstrings. The fixed-target
study is one contour of this one, and because the Hamiltonians come from the same
``cell_seed`` the two can be checked against each other directly.

Up to five curves are compared: BARK, the simplified BARK that ranks by the
bare coupling instead of Johann's method, the imaginary-time BARK that ranks by
the weight a short imaginary-time evolution of a two-level system puts on the
candidate (``BARK.imaginary_time_bark_run``, at its default tau = 0.3), SKQD,
and the ceiling. ``--bark-variants`` picks which of the three BARK versions are
run; SKQD and the ceiling always are. The ceiling is the
fidelity of the *best possible* pool of K states, i.e. the summed probability of
the K largest components of the true ground state -- no protocol can beat it, so
it turns an A-against-B plot into an absolute scale.

Every full run records its fidelity at the pool sizes it happens to pass
through. BARK adds one state per iteration; SKQD adds a random number, because
its shots routinely resample states that are already pooled. The two are
therefore sampled on different grids and their raw points cannot be averaged
against each other. Instead every run is read as a step function -- the fidelity
at the last pool size not exceeding K, see ``fidelity_at_budget`` -- on a common
log-spaced grid of budgets K. That gives each (Hamiltonian, initial state) run
exactly one value per grid point, so the average over Hamiltonians is a plain
equal-weight mean rather than one weighted by how densely SKQD happened to
sample that region.

The grid is log-spaced and the y-axis is the infidelity 1 - F on a log scale,
because everything that decides the comparison happens at K / 2^N << 1 and in
the last digits of the fidelity. Linear axes spend their resolution on the
regime where all protocols have already won. Curves are not only averaged over
everything: the runs are clustered by system size, lattice dimension,
anisotropy, coupling, field, ground-state density, Hamiltonian density and the
overlap of the initial state, one folder each, and by system size together with
each of the others. See ``plot_results``.

The unit of work is a "cell": one ``(hamiltonian_index, num_sites, dimensions,
delta, J, Bx, By, Bz, max_distance)`` combination, where J holds one coupling per
bond distance up to ``max_distance``. A cell builds one Hamiltonian, solves for its
ground state, and then runs every protocol from every starting state.
Distribution, resuming and merging all work exactly as in ClusterStudy.py and
reuse its machinery -- only the cost model differs, since these runs grow a pool
proportional to the Hilbert space rather than stopping at a target fidelity.

Usage
-----
    # inspect the split before submitting anything
    python EqualNumberOfBitstrings.py plan  --num-hamiltonians 20 --num-jobs 20

    # one array task (this is what the submit script calls)
    python EqualNumberOfBitstrings.py run   --num-hamiltonians 20 --num-jobs 20 --job-index 3

    # collect the shards and draw the figures
    python EqualNumberOfBitstrings.py merge --output equal_bitstrings_results.csv
    python EqualNumberOfBitstrings.py plot  --output equal_bitstrings_results.csv

    # four bins per continuous axis instead of three
    python EqualNumberOfBitstrings.py plot  --num-bins 4

    # Hamiltonians and initial states selected for an even spread of ground-state
    # densities and initial overlaps (plan selects them once and keeps them in
    # the shard directory)
    python EqualNumberOfBitstrings.py plan  --balanced --deltas 0 0.5 1 2 5 10 \
        --shard-dir bitstring_shards_heisenberg_balanced_runs

    # only imaginary-time BARK against SKQD (pass the same flag to run and merge)
    python EqualNumberOfBitstrings.py run   --bark-variants imaginary-time ...

Figures
-------
``plot`` writes one folder per way of clustering the runs, and one subfolder per
cluster inside it, e.g. ``by_N_overlap/N-10_overlap-high/curves_sem.pdf``. Each
holds the fidelity curves and the ratio against SKQD, once with the spread of
the runs, once with the error of the mean and once as the median with its
interquartile range (``_median``), plus where the protocols stopped
by themselves. Whenever the ceiling drops off a cliff -- which it does as soon as
the pool covers the support of the ground state, taking the y-axis down with it
-- a second copy of each curve stopping in front of that jump is written next to
it, with a ``_zoom`` suffix. Next to those, ``distribution_overlap.pdf`` and
its counterparts for the two densities turn the bin names back into numbers:
the histogram of the quantity over all runs, the quantile cuts as labelled
vertical lines, and the band the folder keeps highlighted in the bars.
``plot_index.csv`` lists every cluster with the number of runs behind it, and
``bin_edges.csv`` every cut as a number. The figures of the paper, from
PaperFigures.py, are written to ``PaperFigures/`` in the same folder.
"""

import argparse
import hashlib
import itertools
import os
import sys
import time
from collections import defaultdict, namedtuple
from multiprocessing import get_context
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse.linalg import ArpackNoConvergence, eigsh

import ClusterStudy
from RandomSpinModel import make_heisenberg_hamiltonian
from BARK import BARK
from SKQD import BUDGET, DEFAULT_MAX_ITERATIONS, SECTOR, SKQD, fidelity_at_budget
from ClusterStudy import (DEFAULT_DENSE_LIMIT, assign_all_cells, assign_cells,
                          describe_plan, shard_path, solve_ground_state)

DEFAULT_NUM_SITES = [6, 8, 10, 12]
DEFAULT_DIMENSIONS = [1, 2]
DEFAULT_DELTAS = [0.0, 0.5, 1.0, 10.0, 100.0]
# Largest bond distance of the Hamiltonian, see make_heisenberg_hamiltonian.
# [1] is the nearest-neighbour study.
DEFAULT_DISTANCES = [1]

# Seed of the draw of J and B_z. These are sampled rather than swept, and they
# have to be sampled *once* for the whole study: plan, run and merge each
# enumerate the cells in their own process, so drawing them from the global RNG
# would hand every one of the three a different set of Hamiltonians -- a split
# that is printed but not executed, a resume that never recognises its own
# rows, and a coverage report on cells that were never asked for.
DEFAULT_COUPLING_SEED = 20250921

# Decimals the drawn couplings are rounded to. They are part of the cell key, so
# they have to survive a round trip through a CSV: ``to_csv`` writes floats at
# about 16 significant digits, which drops the last bit of a full double and
# leaves a resumed job -- and merge's coverage report -- unable to recognise the
# rows it wrote itself. Six decimals round-trip exactly and are far finer than
# anything the study resolves.
COUPLING_DECIMALS = 6

# Initial states per Hamiltonian, drawn uniformly at random -- without
# replacement -- from the basis states the ground state is made of, see
# GROUND_STATE_WEIGHT. Unlike ClusterStudy.run_cell, which takes both ends of
# the overlap distribution, this samples the distribution itself, so an average
# over the initial states is an average over a typical starting point instead
# of over a mixture of two tails. With --balanced they are chosen together with
# the Hamiltonians instead, see select_balanced.
DEFAULT_NUM_INITIAL_STATES = 6

# What counts as a basis state of the ground state: a probability above this
# fraction of the uniform one, 1 / 2^N. ground_state_density counts these
# states, and without --balanced the initial states are drawn from them. A fixed
# floor of 1e-12
# instead let the draw land in the exponentially small tail of the ground
# state, at a median overlap of 1e-6.6, and the more so the lower the density;
# see StudyOfHamiltonians/overlap_report.pdf.
GROUND_STATE_WEIGHT = 0.1

# Repeats of the SKQD trajectory per run. BARK is deterministic and needs none.
DEFAULT_N_REPEATS = 3

# Budget grid: this many log-spaced integers from one bitstring up to
# ``max_fraction`` of the Hilbert space. Running truly to the end of the Hilbert
# space costs 2^N growing diagonalizations per BARK run, and the last decade is
# the regime in which a subspace method has lost anyway, so the runs are capped.
DEFAULT_GRID_POINTS = 30
DEFAULT_MAX_FRACTION = 0.5

COLUMNS = ["Hamiltonian_Index", "Number_of_Sites", "Dimensions", "Delta", "J", "Bx", "By", "Bz",
           "Max_Distance", "J_Per_Distance", "Ground_State_Density", "Hamiltonian_Density", "Gap", "Overlap",
           "Initial_State_Index", "Algorithm", "Budget", "Budget_Fraction", "Fidelity",
           "Final_Pool_Size", "Final_Pool_Fraction", "Terminated_Early", "Termination",
           "T", "N_Shots", "N_Applications", "Seed"]

# "J" is the nearest-neighbour coupling; the couplings of the longer bonds are
# fixed by the Hamiltonian index and the maximal distance, and are written out in
# "J_Per_Distance", joined by ";".
CELL_KEY = ["Hamiltonian_Index", "Number_of_Sites", "Dimensions", "Delta", "J", "Bx", "By", "Bz",
            "Max_Distance"]
# What identifies one curve: one protocol on one initial state of one Hamiltonian.
RUN_KEY = CELL_KEY + ["Initial_State_Index"]
PANEL_KEY = ["Number_of_Sites", "Dimensions", "Delta", "J", "Bx", "By", "Bz", "Max_Distance"]

# Categorical slots of the validated default palette, plus grey for the ceiling.
ALGORITHMS = (
    # name                colour     marker  linestyle
    ("BARK",              "#2a78d6", "o",    "-"),
    ("Simplified BARK",   "#3aa66f", "^",    "-."),
    ("Imaginary-Time BARK", "#6a4ce2", "D",  (0, (5, 1.5, 1, 1.5, 1, 1.5))),
    ("SKQD",              "#eb6834", "s",    "--"),
    ("Ceiling",           "#52514e", None,   ":"),
)
REFERENCE = "SKQD"          # denominator of the ratio plots

# The BARK versions ``--bark-variants`` chooses from: key -> (name in the
# Algorithm column, method of BARK that runs it).
BARK_VARIANTS = {
    "full":           ("BARK",                "full_bark_run"),
    "simplified":     ("Simplified BARK",     "simplified_bark_run"),
    "imaginary-time": ("Imaginary-Time BARK", "imaginary_time_bark_run"),
}

GRID_KWARGS = dict(color="#c9c8c3", linewidth=0.6, alpha=0.7)
# Fidelities of exactly 1 do occur once the pool spans the support of the ground
# state, and log(0) is not plottable, so the infidelity is floored.
INFIDELITY_FLOOR = 1e-16

# A ground state whose largest component carries at least this much weight is
# a single basis state, see ``drop_trivial_ground_states``.
TRIVIAL_GROUND_STATE = 1.0 - 1e-10

# Cells whose gap E_1 - E_0 lies below this are dropped from the plots, see
# ``drop_small_gaps``. The gaps of the study do not separate cleanly into two
# groups, so this is a choice: it removes the quasi-degenerate Neel pairs of
# the large anisotropies and little else.
MIN_GAP = 1e-4

OUTPUT_ROOT = Path("equal_bitstrings_plots_heisenberg")

# Density-balanced selection, see ``select_balanced`` and
# StudyOfHamiltonians/report.pdf. Candidates are drawn with a field tilted by
# theta ~ U(0, 90 deg) away from the z axis and a strength measured against the
# largest coupling, |B| = b |J_1| max(1, delta), with b log-uniform in this range.
BALANCED_RATIO_RANGE = (0.1, 10.0)
# Bins of the ground-state density the runs are spread over, of equal width in
# log10(density) across this range. Densities below its lower end go into the
# first bin.
BALANCED_DENSITY_RANGE = (1e-3, 1.0)
# Initial overlaps the runs start from, spread over as many bins of equal width
# in log10(overlap). The range is the same at every N, so that the overlap does
# not shrink with the Hilbert space, and it stops at 0.5: the near-product
# ground states each have one state of nearly all the weight, and a run started
# from it has converged before it begins.
BALANCED_OVERLAP_RANGE = (1e-4, 0.5)
BALANCED_BINS = 10
# Candidates per (N, dimension, delta, distance) before the bins that are still
# short hand their share to the others; the bins that can be filled readily are
# filled long before.
BALANCED_MAX_CANDIDATES = 2000
# Up to this Hilbert-space dimension a candidate is solved densely; from N = 8
# on, eigsh is the faster one.
BALANCED_DENSE_LIMIT = 64
# Restarts of eigsh before a candidate is given up on. A well-behaved one
# converges in a few dozen; at the default of 10 * 2^N a nearly degenerate one
# runs for minutes.
BALANCED_MAX_RESTARTS = 1000
# Name of the table of selected couplings and initial states, kept in the shard
# directory.
BALANCED_TABLE = "balanced_runs.csv"


# --------------------------------------------------------------------------- #
# Work definition and distribution
# --------------------------------------------------------------------------- #

# ClusterStudy's Cell -- and with it its cell_seed -- names a cell by its
# maximum number of interactions, which a uniform XXZ Hamiltonian does not have.
# Both are redefined here rather than changed there, so the fixed-target study
# keeps running unchanged; everything else imported from it only ever reads
# ``num_sites`` off a cell, or hands it to the cost model patched in below.
# ``J`` is a tuple of one coupling per bond distance, ``(J_1, ..., J_max_distance)``.
# ``initial_states`` holds the basis states the runs start from where the
# balanced selection chose them with the Hamiltonian; None has run_cell draw them.
Cell = namedtuple("Cell", ["hamiltonian_index", "num_sites", "dimensions", "delta",
                           "J", "Bx", "By", "Bz", "max_distance", "initial_states"],
                  defaults=[None])


def cell_key(cell: Cell) -> tuple:
    """The cell's values of CELL_KEY, i.e. how it is found among the CSV rows."""
    return (cell.hamiltonian_index, cell.num_sites, cell.dimensions, cell.delta,
            cell.J[0], cell.Bx, cell.By, cell.Bz, cell.max_distance)


def cell_seed(cell: Cell) -> int:
    """
    Deterministic 32-bit seed derived from the cell's identity.

    SHA-256 rather than ``hash()``, as in ClusterStudy.cell_seed: Python salts
    string hashing per process, so ``hash()`` would give different initial
    states in different jobs for the same cell.

    The couplings go into the key through ``repr``, which writes a float
    back exactly. They are drawn from a continuous distribution, so a key that
    rounded them further would hand two different Hamiltonians the same seed.

    A nearest-neighbour cell is keyed as it was before the longer bonds existed
    -- J a bare float, no max_distance -- so that it keeps its seed, and with it
    its initial states and SKQD shots. The chosen initial states, where there
    are any, are not part of the key: they belong to the Hamiltonian, which the
    rest of the key already names.
    """
    fields = list(cell[:-1])
    if cell.max_distance == 1:
        fields = [*cell[:4], cell.J[0], *cell[5:8]]
    key = "|".join(repr(field) for field in fields).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def estimate_cost(cell: Cell) -> float:
    """
    Relative cost of a cell, for load balancing only; the units are irrelevant.

    ClusterStudy.py measured ``dimension ** 2.3`` for the fixed-target study, but
    that exponent does not carry over: those runs stopped at F = 0.9 and never
    grew a pool proportional to the Hilbert space. Here every run goes to the
    same *fraction* of it, so a run pays a growing diagonalization at each of
    O(dimension) steps -- between ``dimension ** 3`` if BARK's warm-started
    LOBPCG keeps converging and ``dimension ** 4`` if it falls back to exact
    solves. The middle of that range is the safer guess for a split.

    This is a scaling argument, not a measurement. The first production array
    prints a wall time per cell; recalibrate from those, as was done for the
    other study.
    """
    dimension = 2.0 ** cell.num_sites
    # The bond count follows from the geometry: per distance d, a chain has just
    # under one bond per site, the open rectangle just under 2d.
    D = cell.max_distance
    bonds_per_site = float(D) if cell.dimensions == 1 else float(D * (D + 1))
    # A cell of the balanced selection runs only the initial states chosen for
    # it, between one and num_initial_states of them.
    runs = 1.0 if cell.initial_states is None else len(cell.initial_states)
    return dimension ** 3.5 * (1.0 + 0.8 * (bonds_per_site - 1)) * runs


# ClusterStudy's splitter weights cells with ClusterStudy's cost model, and it
# takes it from its own module global. Redirect that at ours here, at import
# time, so plan, run and merge all agree on the split -- patching it in only one
# of them would print one split and execute another. The two studies are never
# in the same process, so nothing else is affected.
ClusterStudy.estimate_cost = estimate_cost

def enumerate_cells(num_hamiltonians, num_sites, dimensions, deltas,
                    distances=DEFAULT_DISTANCES, coupling_seed=DEFAULT_COUPLING_SEED,
                    transversal=False):
    """
    All cells of the study, in a fixed order independent of how they are split.

    ``transversal`` puts the drawn field into B_x instead of B_z, i.e. transversal
    to the spins of the delta -> infinity limit. The draw itself is unchanged, so
    the two studies share their couplings and field strengths Hamiltonian by
    Hamiltonian.
    """

    # Sample J and Bz uniformly in [-1, 1] for num_hamiltonian times. Through
    # generators of their own rather than the global RNG: the draw has to come
    # out the same in plan, run and merge (see DEFAULT_COUPLING_SEED), and the
    # global one is also what SKQD shoots with, so seeding it here would move
    # every trajectory of the study as well.
    #
    # One generator per Hamiltonian index rather than one vector draw, so that
    # a Hamiltonian's couplings depend on its index alone. Drawing the whole
    # vector at once would give Hamiltonian 0 different couplings as soon as
    # ``num_hamiltonians`` changes, i.e. raising it to extend a study would
    # quietly turn every shard already on disk into a shard of another study.
    #
    # J_1 and B_z are drawn first and the couplings of the longer bonds after
    # them, so that J_1 and B_z -- and J_d of every distance -- do not depend on
    # which distances are asked for.
    couplings = []
    for index in range(num_hamiltonians):
        rng = np.random.default_rng([coupling_seed, index])
        J_1, Bz = np.round(rng.uniform(-1, 1, 2), COUPLING_DECIMALS)
        J_far = np.round(rng.uniform(-1, 1, max(distances) - 1), COUPLING_DECIMALS)
        couplings.append((J_1, Bz, J_far))

    # Everything is stored as a float, including the two field components that
    # are always zero, so that a cell compares equal to the row it wrote once
    # that row has been through a CSV -- which is what the resume check and the
    # coverage report of merge are.
    return [Cell(hamiltonian_index, n_sites, dim, float(delta),
                 (float(J_1),) + tuple(float(J) for J in J_far[:distance - 1]),
                 float(B) if transversal else 0.0, 0.0, 0.0 if transversal else float(B),
                 int(distance))
            for hamiltonian_index, (J_1, B, J_far) in enumerate(couplings)
            for n_sites in num_sites
            for dim in dimensions
            for delta in deltas
            for distance in distances
            ]


def build_hamiltonian(cell: Cell):
    """The cell's Hamiltonian as a sparse matrix."""
    return make_heisenberg_hamiltonian(
        num_sites=cell.num_sites,
        dimension=cell.dimensions,
        delta=cell.delta,
        J=list(cell.J),
        h = (cell.Bx, cell.By, cell.Bz),
        spin = 1,
        max_distance=cell.max_distance
    )[0].to_matrix(sparse=True)


def ground_state_density(ground_state: np.ndarray) -> float:
    """
    Fraction of the basis states whose probability in the ground state exceeds
    10% of the uniform one, 1 / 2^N -- a threshold that scales with the system
    size, unlike a fixed one.
    """
    return (np.count_nonzero(np.abs(ground_state) ** 2 > GROUND_STATE_WEIGHT / ground_state.size)
            / ground_state.size)


def density_bin(density: float) -> int:
    """Index of the bin of BALANCED_DENSITY_RANGE that ``density`` falls into."""
    low, high = np.log10(BALANCED_DENSITY_RANGE)
    position = (np.log10(density) - low) / (high - low)
    return int(min(max(np.floor(position * BALANCED_BINS), 0), BALANCED_BINS - 1))


def overlap_bins(overlaps: np.ndarray) -> np.ndarray:
    """Indices of the bins of BALANCED_OVERLAP_RANGE that ``overlaps`` fall into."""
    low, high = np.log10(BALANCED_OVERLAP_RANGE)
    position = (np.log10(overlaps) - low) / (high - low)
    return np.clip(np.floor(position * BALANCED_BINS), 0, BALANCED_BINS - 1).astype(int)


def even_split(total: int, count: int) -> np.ndarray:
    """``total`` split into ``count`` integer shares as even as possible, larger ones first."""
    return total // count + (np.arange(count) < total % count)


def select_balanced(num_hamiltonians, num_initial_states, num_sites, dimension, delta,
                    distance, coupling_seed=DEFAULT_COUPLING_SEED):
    """
    Cells of one (N, dimension, delta, distance) together with their initial
    states, ``num_hamiltonians * num_initial_states`` runs in all, spread evenly
    over log10 of the ground-state density and, at the same time, over log10 of
    the initial overlap across BALANCED_OVERLAP_RANGE.

    Neither a longitudinal nor a transversal field covers the density: the first
    keeps the ground state in one magnetization sector, so it never gets above
    about 0.3, and the second only gets low where the ordered states are nearly
    degenerate, which drop_small_gaps then removes. A tilted field covers all
    of it -- in a strong field the angle alone sets the density -- but unevenly,
    and differently at every N. So candidates are drawn from the tilted field
    until every bin holds its share of the runs. Candidates that drop_small_gaps
    or drop_trivial_ground_states would remove are skipped, so that nothing
    selected here is lost in the plots.

    The unit is the run rather than the Hamiltonian, because neither
    distribution comes out even per Hamiltonian. A uniform draw within one
    ground state lands on its many light states, around 1 / 2^N, and the high
    overlaps only exist in the sparse ground states, which offer few states. So
    the initial states of a candidate are taken one at a time, each from the
    overlap bin with the most room left -- the state closest to a random point
    inside that bin, so that the bin is filled evenly, too -- for as long as
    its density bin and that overlap bin have room. That takes as many
    Hamiltonians as the runs need: more of the sparse ones, fewer of the dense
    ones. At small N the lowest overlaps lie below 0.1 / 2^N, i.e. on states
    the density does not count; that is the price of a range that is the same
    at every N.

    The density is a multiple of 1 / 2^N, so at small N the lowest bins cannot
    hold any -- at N = 6 nothing lies below 1/64, three bins up -- and those get
    no share at all. Others can, but hardly ever do: the basis states come in
    symmetry multiplets, so a bin that only, say, exactly two of 64 states fall
    into stays nearly empty, and the overlaps between 0.1 and 0.5 are rare
    everywhere. Whatever is still short after BALANCED_MAX_CANDIDATES is taken
    from all candidates seen instead, one run at a time from the density and
    overlap bins that are least full, so the group still gets all of its runs.

    Returns the cells with their initial states, numbered from 0 in order of
    their density bin, and the number of candidates it took.
    """
    runs = num_hamiltonians * num_initial_states
    dimension_of_space = 2 ** num_sites
    reachable = np.unique([density_bin(count / dimension_of_space)
                           for count in range(1, dimension_of_space + 1)])
    density_targets = np.zeros(BALANCED_BINS, dtype=int)
    density_targets[reachable] = even_split(runs, len(reachable))
    overlap_targets = even_split(runs, BALANCED_BINS)
    density_taken = np.zeros(BALANCED_BINS, dtype=int)
    overlap_taken = np.zeros(BALANCED_BINS, dtype=int)
    overlap_edges = np.linspace(*np.log10(BALANCED_OVERLAP_RANGE), BALANCED_BINS + 1)
    # Every candidate that passed the filters, with its states in
    # BALANCED_OVERLAP_RANGE, their overlap bins and which of them are taken.
    seen = []
    # One generator per group, so that a group's selection depends on nothing
    # but the group itself and the table can be extended one group at a time.
    rng = np.random.default_rng([coupling_seed, num_sites, dimension,
                                 int(round(delta * 1000)), distance])
    candidates = 0
    while candidates < BALANCED_MAX_CANDIDATES and (density_taken < density_targets).any():
        candidates += 1
        J_1, log_b, theta = (rng.uniform(-1, 1), rng.uniform(*np.log10(BALANCED_RATIO_RANGE)),
                             rng.uniform(0, np.pi / 2))
        J_far = rng.uniform(-1, 1, distance - 1)
        B = 10 ** log_b * abs(J_1) * max(1.0, delta)
        J = tuple(float(x) for x in np.round([J_1, *J_far], COUPLING_DECIMALS))
        Bx, Bz = (float(x) for x in np.round([B * np.sin(theta), B * np.cos(theta)],
                                             COUPLING_DECIMALS))
        cell = Cell(-1, num_sites, dimension, float(delta), J, Bx, 0.0, Bz, int(distance))

        hamiltonian = build_hamiltonian(cell)
        if hamiltonian.shape[0] <= BALANCED_DENSE_LIMIT:
            values, vectors = np.linalg.eigh(hamiltonian.toarray())
        else:
            # The start vector from the group's generator: ARPACK's own carries
            # on from whatever the process solved before, which would make the
            # selection depend on how the groups were spread over the workers.
            # Nearly degenerate ground states, which drop_small_gaps would
            # mostly remove anyway, are given up on rather than waited for.
            try:
                values, vectors = eigsh(hamiltonian, k=2, which="SA", tol=1e-10,
                                        v0=rng.uniform(-1, 1, hamiltonian.shape[0]),
                                        maxiter=BALANCED_MAX_RESTARTS)
            except ArpackNoConvergence:
                continue
            order = np.argsort(values)
            values, vectors = values[order], vectors[:, order]
        ground_state = vectors[:, 0]
        if (values[1] - values[0] < MIN_GAP
                or np.max(np.abs(ground_state) ** 2) >= TRIVIAL_GROUND_STATE):
            continue
        probabilities = np.abs(ground_state) ** 2
        low, high = BALANCED_OVERLAP_RANGE
        states = np.flatnonzero((probabilities >= low) & (probabilities <= high))
        candidate = dict(cell=cell, density=density_bin(ground_state_density(ground_state)),
                         states=states, logs=np.log10(probabilities[states]),
                         overlaps=overlap_bins(probabilities[states]),
                         taken=np.zeros(states.size, dtype=bool))
        seen.append(candidate)

        index = candidate["density"]
        while (candidate["taken"].sum() < num_initial_states
               and density_taken[index] < density_targets[index]):
            room = ((overlap_targets - overlap_taken) / np.maximum(overlap_targets, 1))[
                candidate["overlaps"]]
            room[candidate["taken"]] = 0
            if room.size == 0 or room.max() <= 0:
                break
            bin_ = rng.choice(np.unique(candidate["overlaps"][room == room.max()]))
            members = np.flatnonzero((candidate["overlaps"] == bin_) & ~candidate["taken"])
            target = rng.uniform(overlap_edges[bin_], overlap_edges[bin_ + 1])
            state = members[np.argmin(np.abs(candidate["logs"][members] - target))]
            candidate["taken"][state] = True
            density_taken[index] += 1
            overlap_taken[bin_] += 1

    # The runs of the bins that stayed short, one at a time from the least full
    # density and overlap bins among every candidate seen.
    while density_taken.sum() < runs:
        best, best_fill = None, np.inf
        for candidate in seen:
            if (candidate["taken"].sum() == num_initial_states
                    or candidate["taken"].all()):
                continue
            index = candidate["density"]
            fill = (density_taken[index] / max(density_targets[index], 1)
                    + (overlap_taken / np.maximum(overlap_targets, 1))[candidate["overlaps"]])
            fill[candidate["taken"]] = np.inf
            if fill.min() < best_fill:
                best, best_fill = (candidate, int(np.argmin(fill))), fill.min()
        if best is None:
            break
        candidate, state = best
        candidate["taken"][state] = True
        density_taken[candidate["density"]] += 1
        overlap_taken[candidate["overlaps"][state]] += 1

    chosen = sorted((candidate for candidate in seen if candidate["taken"].any()),
                    key=lambda candidate: candidate["density"])
    cells = [candidate["cell"]._replace(
                 hamiltonian_index=index,
                 initial_states=tuple(int(s) for s in candidate["states"][candidate["taken"]]))
             for index, candidate in enumerate(chosen)]
    return cells, candidates


def select_group(group: tuple) -> tuple:
    """``select_balanced`` for one group of ``balanced_cells``, timed."""
    coupling_seed, num_hamiltonians, num_initial_states, n_sites, dim, delta, distance = group
    start = time.time()
    cells, candidates = select_balanced(num_hamiltonians, num_initial_states, n_sites, dim,
                                        delta, distance, coupling_seed)
    return group, cells, candidates, time.time() - start


def available_cpus() -> int:
    """Cores this process may run on -- under SLURM those of the job, not the node."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        return os.cpu_count() or 1


def balanced_cells(num_hamiltonians, num_initial_states, num_sites, dimensions, deltas,
                   distances, table_path, coupling_seed=DEFAULT_COUPLING_SEED):
    """
    All cells of the density-balanced study, in a fixed order.

    Selecting costs about an hour of CPU time, and plan, run and merge each
    enumerate the cells, so the selection is kept in a table at ``table_path``
    and only the groups it does not hold yet are selected -- normally all of
    them by plan, none by the array jobs. The groups are independent, so they
    are selected in parallel, one per available core. The selection is
    deterministic, so jobs that find no table and select for themselves all
    come to the same one. The table is replaced in one step, so a job never
    reads one that is half written.
    """
    key = ["Coupling_Seed", "Num_Hamiltonians", "Num_Initial_States", "Number_of_Sites",
           "Dimensions", "Delta", "Max_Distance"]
    table = (pd.read_csv(table_path, dtype={"J_Per_Distance": str, "Initial_States": str})
             if os.path.exists(table_path) else pd.DataFrame(columns=key))
    stored = {group: block for group, block in table.groupby(key)} if len(table) else {}

    groups, missing, added = {}, [], []
    for n_sites, dim, delta, distance in itertools.product(num_sites, dimensions, deltas,
                                                           distances):
        group = (coupling_seed, num_hamiltonians, num_initial_states, n_sites, dim,
                 float(delta), distance)
        groups[group] = None    # keeps the order of the groups
        if group not in stored:
            missing.append(group)
            continue
        groups[group] = [Cell(int(row.Hamiltonian_Index), n_sites, dim, float(delta),
                              tuple(float(J) for J in row.J_Per_Distance.split(";")),
                              float(row.Bx), float(row.By), float(row.Bz), distance,
                              tuple(int(state) for state in row.Initial_States.split(";")))
                         for row in stored[group].itertuples()]

    if missing:
        # One BLAS thread per worker: a candidate is far too small to gain from
        # more, and with one worker per core more would only oversubscribe
        # them. Spawned rather than forked, so that the workers start BLAS with
        # that setting instead of inheriting the parent's.
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                         "VECLIB_MAXIMUM_THREADS"):
            os.environ[variable] = "1"
        processes = min(available_cpus(), len(missing))
        print(f"selecting {len(missing)} groups on {processes} cores", flush=True)
        with get_context("spawn").Pool(processes) as pool:
            for group, cells, candidates, seconds in pool.imap_unordered(select_group, missing):
                _, _, _, n_sites, dim, delta, distance = group
                runs = sum(len(cell.initial_states) for cell in cells)
                print(f"selected {runs} of {num_hamiltonians * num_initial_states} runs on "
                      f"{len(cells)} Hamiltonians for n={n_sites} dimensions={dim} "
                      f"delta={delta} max_distance={distance} from {candidates} candidates "
                      f"({seconds:.0f}s)", flush=True)
                groups[group] = cells
                added += [dict(zip(key, group), Hamiltonian_Index=cell.hamiltonian_index,
                               J_Per_Distance=";".join(str(J) for J in cell.J),
                               Bx=cell.Bx, By=cell.By, Bz=cell.Bz,
                               Initial_States=";".join(str(s) for s in cell.initial_states),
                               Candidates=candidates)
                          for cell in cells]

    if added:
        table = (pd.concat([table, pd.DataFrame(added)], ignore_index=True) if len(table)
                 else pd.DataFrame(added))
        os.makedirs(os.path.dirname(table_path) or ".", exist_ok=True)
        partial = f"{table_path}.{os.getpid()}.tmp"
        table.to_csv(partial, index=False)
        os.replace(partial, table_path)

    # Hamiltonian index outermost, as in enumerate_cells.
    return [cells[index]
            for index in range(max(len(cells) for cells in groups.values()))
            for cells in groups.values() if index < len(cells)]


def study_cells(args) -> list:
    """
    All cells of the study, in a fixed order independent of how they are split.

    ``enumerate_cells`` draws J and B_z itself, from a fixed seed rather than
    from the CLI, so that plan, run and merge all see the same Hamiltonians
    without the couplings having to be passed around as arguments. With
    ``--balanced`` the couplings are selected instead, see ``balanced_cells``.
    """
    if args.balanced:
        return balanced_cells(args.num_hamiltonians, args.num_initial_states, args.num_sites,
                              args.dimensions, args.deltas, args.distances,
                              os.path.join(args.shard_dir, BALANCED_TABLE))
    return enumerate_cells(args.num_hamiltonians, args.num_sites,
                           args.dimensions, args.deltas, args.distances,
                           transversal=args.transversal)


# --------------------------------------------------------------------------- #
# Running a cell
# --------------------------------------------------------------------------- #

def budget_grid(dimension: int, grid_points: int, max_fraction: float) -> np.ndarray:
    """Log-spaced integer budgets from one bitstring up to a fraction of the Hilbert space."""
    grid = np.logspace(0.0, np.log10(max_fraction * dimension), grid_points)
    return np.unique(np.round(grid).astype(int))


def with_initial_point(pool_sizes: np.ndarray, fidelities: np.ndarray,
                       overlap: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Prepend the pool of size one to a recorded trajectory.

    Both protocols only record after they have added a state, so neither reports
    anything at a budget of one bitstring -- even though a one-state pool is a
    perfectly well defined subspace whose ground state is that basis state, with
    fidelity equal to its overlap. Without this the first grid point reads as a
    fidelity of zero for every run.
    """
    if pool_sizes.size and pool_sizes[0] <= 1:
        return pool_sizes, fidelities
    return (np.concatenate(([1], pool_sizes)), np.concatenate(([overlap], fidelities)))


def rows_per_initial_state(cell: Cell, args) -> int:
    """
    How many rows one initial state of a cell contributes.

    This, rather than the total, is what a ``.partial`` is checked against: it
    depends on the grid, so a partial written under a different grid or a
    different cap fails the check and is redone rather than mixed in, while a
    cell that simply had fewer initial states to draw still passes. See
    ``load_partial``.
    """
    budgets = budget_grid(2 ** cell.num_sites, args.grid_points, args.max_fraction)
    # The chosen BARK versions, plus SKQD and the ceiling.
    return (len(args.bark_variants) + 2) * budgets.size


def expected_rows(cell: Cell, args) -> int:
    """
    How many rows a finished cell contributes at most.

    A ground state supported on fewer than ``num_initial_states`` basis states
    contributes fewer. The Ising-like anisotropies of this family, and every
    coupling the field dominates, give a ground state of one or two components,
    so this is an upper bound on the row count and not the row count itself; it
    is used to say how large a complete run would be, never to decide whether a
    cell is finished. A cell of the balanced selection runs exactly the initial
    states chosen for it.
    """
    runs = (args.num_initial_states if cell.initial_states is None
            else len(cell.initial_states))
    return runs * rows_per_initial_state(cell, args)


def run_cell(cell: Cell, args) -> list:
    """
    Run every protocol on one Hamiltonian, for every initial state.

    The Hamiltonian, the eigendecomposition and the protocol objects are built
    once for the whole cell, as in ClusterStudy.run_cell.

    Returns the cell's rows as a list of dicts. The termination of a run is
    repeated on each of its rows rather than kept in a second table: it costs a
    few duplicated columns and saves a second shard, a second merge and a second
    resume check.
    """
    seed = cell_seed(cell)
    # Every SKQD run draws its shots from a generator of its own, seeded with
    # (seed, initial state, ...) below, so a run cannot shift the shots of another.

    hamiltonian = build_hamiltonian(cell)

    ground_state, all_eigenvalues, all_eigenvectors = solve_ground_state(
        hamiltonian, args.dense_limit)
    probabilities = np.abs(ground_state) ** 2

    dimension = hamiltonian.shape[0]
    density = ground_state_density(ground_state)
    hamiltonian_density = hamiltonian.nnz / dimension ** 2

    # Gap above the ground state, so that the plots can drop the cells where the
    # ground state is (quasi-)degenerate and its fidelity is ill-defined.
    if all_eigenvalues is not None:
        gap = float(all_eigenvalues[1] - all_eigenvalues[0])
    else:
        lowest = np.sort(eigsh(hamiltonian, k=2, which="SA")[0])
        gap = float(lowest[1] - lowest[0])

    budgets = budget_grid(dimension, args.grid_points, args.max_fraction)
    max_pool_size = int(budgets[-1])

    # The best pool of K states is the K most probable ones, so the ceiling is a
    # cumulative sum of the sorted probabilities. It bounds *any* protocol at
    # pool size K: the fidelity of a vector supported on the pool cannot exceed
    # the probability mass of the ground state that the pool covers.
    ceiling = np.cumsum(np.sort(probabilities)[::-1])

    bark_protocol = BARK(hamiltonian)
    skqd_protocol = SKQD(hamiltonian, eigenvalues=all_eigenvalues,
                         eigenvectors=all_eigenvectors)

    # Initial states: a uniform sample, without replacement, from the basis
    # states the ground state is made of, i.e. the ones ground_state_density
    # counts. A state of exactly zero overlap is not a starting point at all --
    # BARK has nothing to rank from it and SKQD's first shot is uncorrelated
    # with the target -- and the symmetry sectors of these Hamiltonians make a
    # large part of the basis exactly that. The exponentially small tail of the
    # ground state is hardly better, and it would tie the overlap to the
    # density: the sparser the ground state, the more tail there is to draw.
    # Drawing uniformly from the rest makes the overlap column a sample of the
    # overlap distribution of the ground state, so the plots can be read as
    # statements about a typical starting point; the earlier extremes-only choice
    # sampled two tails that no run would ever draw by itself.
    # ``rng`` is separate from the generators of SKQD's shots, seeded per run
    # below, so that changing this selection leaves those shots as they were.
    # With --balanced the selection has chosen them already, see select_balanced.
    rng = np.random.default_rng(seed)
    ground_state_indices = np.flatnonzero(probabilities > GROUND_STATE_WEIGHT / dimension)
    indices_to_test = (np.array(cell.initial_states) if cell.initial_states is not None
                       else rng.choice(ground_state_indices,
                                       size=min(args.num_initial_states,
                                                ground_state_indices.size),
                                       replace=False))

    rows = []
    for initial_state_index in indices_to_test:
        overlap = float(probabilities[initial_state_index])
        # name -> (fidelity per budget, mean final pool size)
        results = {}
        # name -> why the run stopped; for SKQD one entry per repeat, joined by
        # ";", so that runs cut off by the iteration cap can be found and reported.
        terminations = {"Ceiling": ""}

        for name, method in (BARK_VARIANTS[key] for key in args.bark_variants):
            run = getattr(bark_protocol, method)
            # Imaginary-time BARK diagonalizes only where the budgets are read.
            options = {"budgets": budgets} if method == "imaginary_time_bark_run" else {}
            pool_sizes, fidelities = run(ground_state, initial_state_index,
                                         max_pool_size=max_pool_size, **options)
            final_pool_size = float(pool_sizes[-1]) if pool_sizes.size else 1.0
            pool_sizes, fidelities = with_initial_point(pool_sizes, fidelities, overlap)
            results[name] = (fidelity_at_budget(pool_sizes, fidelities, budgets),
                             final_pool_size)
            terminations[name] = BUDGET if final_pool_size >= max_pool_size else SECTOR

        # (t, n_shots) are tuned once per run, for the mean infidelity along the
        # whole budget grid, and then held fixed along the whole curve. Tuning
        # for the largest budget alone chose on a point where every setting has
        # already exhausted the symmetry sector. Re-optimizing at every budget
        # would draw an envelope over hyperparameters that no single SKQD run
        # realizes. The evaluation repeats below draw fresh shots -- seeds
        # (seed, initial state, 1, repeat) against (seed, initial state, 0, ...)
        # in the optimizer -- so the reported curve is not the noise the optimum
        # was selected on.
        skqd_seed = (seed, int(initial_state_index))
        t, n_shots = skqd_protocol.optimize_general(
            initial_state_index, ground_state, max_pool_size=max_pool_size,
            n_repeats=args.n_repeats, budgets=budgets,
            max_iterations=args.skqd_max_iterations, seed=(*skqd_seed, 0))
        # Applications of U(t) in each repeat, joined like the terminations.
        runs, skqd_terminations, applications = [], [], []
        for repeat in range(args.n_repeats):
            runs.append(skqd_protocol.full_skqd_run(initial_state_index, t, n_shots,
                                                    ground_state, max_pool_size=max_pool_size,
                                                    budgets=budgets,
                                                    max_iterations=args.skqd_max_iterations,
                                                    seed=(*skqd_seed, 1, repeat)))
            skqd_terminations.append(skqd_protocol.termination)
            applications.append(str(skqd_protocol.iterations))
        terminations["SKQD"] = ";".join(skqd_terminations)
        skqd_applications = ";".join(applications)
        results["SKQD"] = (
            np.mean([fidelity_at_budget(*with_initial_point(pool_sizes, fidelities, overlap),
                                        budgets)
                     for pool_sizes, fidelities in runs], axis=0),
            float(np.mean([pool_sizes[-1] if pool_sizes.size else 1
                           for pool_sizes, _ in runs])),
        )

        results["Ceiling"] = (ceiling[budgets - 1], float(max_pool_size))

        for name, (fidelities, final_pool_size) in results.items():
            for budget, fidelity in zip(budgets, fidelities):
                rows.append({
                    "Hamiltonian_Index": cell.hamiltonian_index,
                    "Number_of_Sites": cell.num_sites,
                    "Dimensions": cell.dimensions,
                    "Delta": cell.delta,
                    "J": cell.J[0],
                    "Bx": cell.Bx,
                    "By": cell.By,
                    "Bz": cell.Bz,
                    "Max_Distance": cell.max_distance,
                    "J_Per_Distance": ";".join(str(J) for J in cell.J),
                    "Ground_State_Density": density,
                    "Hamiltonian_Density": hamiltonian_density,
                    "Gap": gap,
                    "Overlap": overlap,
                    "Initial_State_Index": int(initial_state_index),
                    "Algorithm": name,
                    "Budget": int(budget),
                    "Budget_Fraction": budget / dimension,
                    "Fidelity": float(fidelity),
                    "Final_Pool_Size": final_pool_size,
                    "Final_Pool_Fraction": final_pool_size / dimension,
                    # A run that used up the budget was cut off by us, not by
                    # itself; only a shorter one ran out of states to add.
                    "Terminated_Early": final_pool_size < max_pool_size,
                    "Termination": terminations[name],
                    # SKQD's tuned hyperparameters; the other curves have none.
                    "T": t if name == "SKQD" else np.nan,
                    "N_Shots": n_shots if name == "SKQD" else np.nan,
                    "N_Applications": skqd_applications if name == "SKQD" else "",
                    "Seed": seed,
                })
    return rows


# --------------------------------------------------------------------------- #
# Shards
# --------------------------------------------------------------------------- #

def load_partial(path, cells, args):
    """
    Rows already written by an earlier, interrupted run of this job.

    A cell counts as finished only if the partial holds its full set of rows
    *and* it is still part of the study, i.e. it appears in ``cells``. Without
    the membership check a re-submission with a changed grid would silently mix
    two studies into one shard; checking membership rather than comparing the
    requested settings is what makes a genuine resume still work.

    Returns ``(rows, finished_cell_keys)``.
    """
    if not os.path.exists(path):
        return [], set()

    try:
        frame = pd.read_csv(path)
    except Exception as error:
        print(f"  ignoring unreadable partial {path}: {error}", flush=True)
        return [], set()

    if frame.empty or not set(COLUMNS).issubset(frame.columns):
        return [], set()

    counts = frame.groupby(CELL_KEY).size()
    wanted = {cell_key(cell): rows_per_initial_state(cell, args) for cell in cells}

    # A cell is written in one piece -- run_cell hands back all of its rows at
    # once and the partial is rewritten after every cell -- so a cell holding
    # fewer rows than a full set is not an interrupted one, it is a cell whose
    # ground state lived on fewer basis states than ``num_initial_states``.
    # Matching on the block one initial state writes therefore still rejects a
    # partial written under a different grid, which is the point of the check,
    # without re-running every near-product Hamiltonian on every resume.
    finished = set()
    for key, count in counts.items():
        block = wanted.get((int(key[0]), int(key[1]), int(key[2]),
                            float(key[3]), float(key[4]), float(key[5]),
                            float(key[6]), float(key[7]), int(key[8])))
        if block and count % block == 0 and count <= block * args.num_initial_states:
            finished.add(key)

    dropped = len(counts) - len(finished)
    if dropped:
        print(f"  ignoring {dropped} cell(s) in {path}: incomplete, or not part of "
              f"this job under the current settings", flush=True)
    if not finished:
        return [], set()

    keep = frame.set_index(CELL_KEY).index.isin(finished)
    return frame[keep][COLUMNS].to_dict("records"), finished


def run_job(args):
    """Run every cell assigned to this job and write one shard."""
    cells = study_cells(args)
    mine = assign_cells(cells, args.num_jobs, args.job_index, args.balance)

    os.makedirs(args.shard_dir, exist_ok=True)
    destination = shard_path(args.shard_dir, args.job_index)
    if os.path.exists(destination) and not args.overwrite:
        print(f"[job {args.job_index}] {destination} exists, nothing to do "
              f"(pass --overwrite to force a re-run)", flush=True)
        return

    counts = defaultdict(int)
    for cell in mine:
        counts[cell.num_sites] += 1
    composition = ", ".join(f"{count} x n={n}" for n, count in sorted(counts.items()))
    print(f"[job {args.job_index}/{args.num_jobs}] {len(mine)} cells ({composition})",
          flush=True)

    rows, finished = [], set()
    if args.resume and not args.overwrite:
        rows, finished = load_partial(destination + ".partial", mine, args)
        if finished:
            print(f"[job {args.job_index}] resuming: {len(finished)} of {len(mine)} "
                  f"cells already in {destination}.partial", flush=True)

    started = time.time()
    for position, cell in enumerate(mine, start=1):
        label = (f"n={cell.num_sites} dimensions={cell.dimensions} delta={cell.delta} J={cell.J} "
                 f"Bx={cell.Bx} By={cell.By} Bz={cell.Bz} max_distance={cell.max_distance} "
                 f"ham={cell.hamiltonian_index}")
        if cell_key(cell) in finished:
            print(f"[job {args.job_index}] {position}/{len(mine)} {label} "
                  f"already done, skipping", flush=True)
            continue

        cell_started = time.time()
        rows.extend(run_cell(cell, args))
        print(f"[job {args.job_index}] {position}/{len(mine)} {label} "
              f"took {time.time() - cell_started:.1f}s "
              f"(elapsed {time.time() - started:.1f}s)", flush=True)

        # Write after every cell so a timeout or preemption keeps the finished work.
        pd.DataFrame(rows, columns=COLUMNS).to_csv(destination + ".partial", index=False)

    pd.DataFrame(rows, columns=COLUMNS).to_csv(destination, index=False)
    if os.path.exists(destination + ".partial"):
        os.remove(destination + ".partial")
    print(f"[job {args.job_index}] wrote {len(rows)} rows to {destination} "
          f"in {time.time() - started:.1f}s", flush=True)


def merge_shards(args):
    """Concatenate the shards into one CSV and report anything missing."""
    cells = study_cells(args)
    jobs = assign_all_cells(cells, args.num_jobs, args.balance)

    frames, partials, missing = [], [], []
    for job_index in range(args.num_jobs):
        path = shard_path(args.shard_dir, job_index)
        if os.path.exists(path):
            frames.append(pd.read_csv(path))
            continue
        # A job that ran out of wall clock left its finished cells behind in a
        # .partial; those cells are complete results, so they are worth merging
        # even though the job as a whole never got to write its shard.
        rows, finished = ([], set())
        if args.include_partial:
            rows, finished = load_partial(path + ".partial", jobs[job_index], args)
        if rows:
            frames.append(pd.DataFrame(rows, columns=COLUMNS))
            partials.append(job_index)
        elif jobs[job_index]:
            missing.append(job_index)

    if not frames:
        hint = "" if args.include_partial else " (pass --include-partial to also " \
                                              "merge finished cells from .partial files)"
        sys.exit(f"no shards found in {args.shard_dir}{hint}")

    merged = pd.concat(frames, ignore_index=True)
    merged.sort_values(RUN_KEY + ["Algorithm", "Budget"], inplace=True, ignore_index=True)
    merged.to_csv(args.output, index=False)

    expected = sum(expected_rows(cell, args) for cell in cells)
    print(f"merged {len(frames)} shards -> {args.output}: {len(merged)} rows "
          f"({expected} expected for a complete run)")
    if partials:
        print(f"note: {len(partials)} of those came from unfinished jobs' .partial "
              f"files (jobs {partials}); only complete cells were taken")

    # Which parts of the grid are usable matters more than the row total when a
    # run was cut short, so spell the coverage out per n.
    have = set(merged.set_index(CELL_KEY).index)
    print("coverage per number of sites:")
    for num_sites in sorted(args.num_sites):
        wanted = [c for c in cells if c.num_sites == num_sites]
        done = sum(1 for c in wanted
                   if cell_key(c) in have)
        print(f"  n={num_sites:>3}: {done:>4}/{len(wanted)} cells"
              f"{'  COMPLETE' if done == len(wanted) else ''}")

    if missing:
        print(f"WARNING: {len(missing)} shards missing (jobs {missing}); "
              f"re-submit those array indices, then merge again")


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #

def drop_trivial_ground_states(data: pd.DataFrame) -> pd.DataFrame:
    """
    Remove every cell whose ground state is a single basis state.

    There the only initial state of non-zero overlap is the ground state itself,
    so every protocol has F = 1 with one bitstring and the cell compares nothing.
    These are the ferromagnetic cells with delta >= 1 and the ones whose field
    saturates the magnetization. The ceiling at a budget of one bitstring is the
    weight of the largest component, so it identifies them exactly.
    """
    ceiling = data[(data["Algorithm"] == "Ceiling") & (data["Budget"] == 1)]
    trivial = ceiling.loc[ceiling["Fidelity"] >= TRIVIAL_GROUND_STATE, CELL_KEY].drop_duplicates()
    keep = ~data.set_index(CELL_KEY).index.isin(trivial.set_index(CELL_KEY).index)
    print(f"Dropped {len(trivial)} of {len(data.drop_duplicates(CELL_KEY))} cells "
          f"with a trivial ground state")
    return data[keep].copy()


def drop_small_gaps(data: pd.DataFrame) -> pd.DataFrame:
    """
    Remove every cell whose ground state is (quasi-)degenerate.

    At large anisotropies the two Neel-like states are split only by high-order
    tunnelling. The fidelity with one eigenvector is then ill-defined: a pool
    holding one of the two Neel sectors has an essentially exact energy, but a
    fidelity near 1/2. Results written before the ``Gap`` column existed are
    left untouched.
    """
    if "Gap" not in data.columns:
        print("No Gap column in the data, skipping the gap filter")
        return data
    cells = data.drop_duplicates(CELL_KEY)
    small = cells.loc[cells["Gap"] < MIN_GAP, CELL_KEY]
    keep = ~data.set_index(CELL_KEY).index.isin(small.set_index(CELL_KEY).index)
    print(f"Dropped {len(small)} of {len(cells)} cells with a gap below {MIN_GAP:g}")
    return data[keep].copy()


def add_log_infidelity(curves: pd.DataFrame) -> pd.DataFrame:
    """Add log10(1 - F), which is what the averages are taken in."""
    infidelity = np.clip(1.0 - curves["Fidelity"], INFIDELITY_FLOOR, 1.0)
    curves["Log_Infidelity"] = np.log10(infidelity)
    return curves


def on_common_grid(group: pd.DataFrame) -> pd.DataFrame:
    """
    Read every run of a cluster at every budget fraction the cluster contains.

    Budgets are whole bitstrings and the axis is K / 2^N, so two system sizes
    share a grid point only by accident. Grouping the recorded rows by
    Budget_Fraction therefore averages a *different subset of the runs* at every
    point as soon as a cluster mixes system sizes, which shows up as a zigzag and
    is not a property of the protocols. Here each run is instead read as the step
    function it is -- its value at the last budget it recorded that does not
    exceed the grid point, the same reading ``fidelity_at_budget`` performs when
    the runs are recorded -- on the union of the cluster's budget fractions.

    A run contributes nothing below its own first budget and is not extrapolated
    backwards: a fraction of 10^-3 is less than one bitstring of a 2^6
    dimensional space, and no reading of that run can invent one. Clusters that
    do fix the system size are untouched, since there the union is exactly the
    grid every run was already recorded on.
    """
    wide = group.pivot_table(index="Budget_Fraction", columns=RUN_KEY + ["Algorithm"],
                             values="Log_Infidelity").ffill()
    curves = wide.melt(ignore_index=False, value_name="Log_Infidelity").reset_index()
    return curves.dropna(subset=["Log_Infidelity"])


def aggregate(frame: pd.DataFrame, column: str, error: str) -> pd.DataFrame:
    """
    Mean of ``column`` per (algorithm, budget), with a spread of ``error``.

    Averaging is done in the log of the infidelity: it runs over several decades,
    so the arithmetic mean of the fidelity would be dominated by whichever run
    happens to be furthest from converged, and a symmetric band around it would
    leave the interval (0, 1] that the fidelity lives in.

    ``error="std"`` is the spread of the runs -- how much the protocols differ
    from Hamiltonian to Hamiltonian. ``error="sem"`` is the uncertainty of the
    plotted mean itself, which is the one to read when asking whether two curves
    are actually distinguishable.

    ``error="median"`` replaces the mean by the median and the band by the
    interquartile range. Runs that reach F = 1 to machine precision all sit at
    INFIDELITY_FLOOR, an arbitrary constant that the mean depends on strongly
    and the median does not. The median is still stored in the ``mean`` column,
    so the plotting code reads every kind of average the same way.
    """
    groups = frame.groupby(["Algorithm", "Budget_Fraction"])[column]
    if error == "median":
        stats = groups.agg(["median", "count"]).reset_index().rename(columns={"median": "mean"})
        stats["lower"] = groups.quantile(0.25).to_numpy()
        stats["upper"] = groups.quantile(0.75).to_numpy()
        return stats

    stats = groups.agg(["mean", "std", "count"]).reset_index()
    # A single sample has no spread rather than an undefined one.
    stats["std"] = stats["std"].fillna(0.0)
    spread = stats["std"] if error == "std" else stats["std"] / np.sqrt(stats["count"])
    stats["lower"] = stats["mean"] - spread
    stats["upper"] = stats["mean"] + spread
    return stats


def ratio_frame(curves: pd.DataFrame) -> pd.DataFrame:
    """
    Log infidelity of every algorithm relative to REFERENCE, run by run.

    The ratio is formed within a run before averaging, so the reference and the
    algorithm are compared on the same Hamiltonian and the same initial state.
    Dividing the two ensemble means instead would compare averages taken over
    different mixtures whenever a run is missing from one of them.
    """
    keys = RUN_KEY + ["Budget_Fraction"]
    reference = curves[curves["Algorithm"] == REFERENCE][keys + ["Log_Infidelity"]]
    ratios = curves.merge(reference, on=keys, suffixes=("", "_Reference"))
    ratios["Log_Ratio"] = ratios["Log_Infidelity"] - ratios["Log_Infidelity_Reference"]
    return ratios


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #

def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def style_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(True, which="both", **GRID_KWARGS)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, fontsize=9)


def _band_label(error: str) -> str:
    if error == "median":
        return "interquartile range, line: median"
    return "standard deviation" if error == "std" else "standard error"


def _annotate_counts(ax: plt.Axes, stats: pd.DataFrame) -> None:
    """State how many runs entered each average."""
    counts = stats.groupby("Algorithm")["count"].agg(["min", "max"])
    # Below their own first budget the runs of the smaller systems are absent,
    # so a cluster that mixes system sizes has a range rather than one number.
    text = ", ".join(f"{name}: {int(row['min'])}" if row["min"] == row["max"]
                     else f"{name}: {int(row['min'])}-{int(row['max'])}"
                     for name, row in counts.iterrows())
    ax.text(0.0, -0.22, f"runs per point -- {text}", transform=ax.transAxes,
            fontsize=7, color="#52514e", va="top")


def plot_curves(group: pd.DataFrame, title: str, path: Path, error: str) -> None:
    """Infidelity against budget, one line per algorithm plus the ceiling."""
    stats = aggregate(group, "Log_Infidelity", error)

    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    for name, colour, marker, linestyle in ALGORITHMS:
        rows = stats[stats["Algorithm"] == name].sort_values("Budget_Fraction")
        if rows.empty:
            continue
        mean = rows["mean"].to_numpy()
        ax.plot(rows["Budget_Fraction"], 10.0 ** mean, marker=marker, markersize=5,
                linewidth=2, linestyle=linestyle, color=colour,
                markeredgecolor="white", markeredgewidth=0.8, label=name)
        ax.fill_between(rows["Budget_Fraction"], 10.0 ** rows["lower"].to_numpy(),
                        10.0 ** rows["upper"].to_numpy(), color=colour, alpha=0.12, linewidth=0)

    style_axes(ax, f"{title}\n(band: {_band_label(error)})",
               "Number of bitstrings K / Hilbert space dimension", "Infidelity 1 - F")
    _annotate_counts(ax, stats)
    save_figure(fig, path)


def plot_ratio(group: pd.DataFrame, title: str, path: Path, error: str) -> None:
    """Infidelity relative to REFERENCE on the same runs; the reference is 1 by construction."""
    stats = aggregate(ratio_frame(group), "Log_Ratio", error)

    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    for name, colour, marker, linestyle in ALGORITHMS:
        rows = stats[stats["Algorithm"] == name].sort_values("Budget_Fraction")
        if rows.empty or name == REFERENCE:
            continue
        mean = rows["mean"].to_numpy()
        ax.plot(rows["Budget_Fraction"], 10.0 ** mean, marker=marker, markersize=5,
                linewidth=2, linestyle=linestyle, color=colour,
                markeredgecolor="white", markeredgewidth=0.8, label=name)
        ax.fill_between(rows["Budget_Fraction"], 10.0 ** rows["lower"].to_numpy(),
                        10.0 ** rows["upper"].to_numpy(), color=colour, alpha=0.12, linewidth=0)

    ax.axhline(1.0, color=dict((n, c) for n, c, *_ in ALGORITHMS)[REFERENCE],
               linewidth=2, label=REFERENCE)
    style_axes(ax, f"{title}\n(band: {_band_label(error)})",
               "Number of bitstrings K / Hilbert space dimension",
               f"Infidelity relative to {REFERENCE}")
    _annotate_counts(ax, stats)
    save_figure(fig, path)


def plot_termination(group: pd.DataFrame, title: str, path: Path) -> None:
    """
    Where the protocols stop when they stop by themselves.

    A run that reached the budget was cut off by the study, so only the early
    terminators are averaged here -- BARK when the states reachable from the
    initial state are exhausted, SKQD when it has pooled them as well, has
    converged, or has hit its iteration cap (see the Termination column). The
    share of runs that got there at all is printed on top of each bar, because a
    mean over a handful of runs says little on its own.
    """
    # One row per run: the termination is repeated on all of a run's curve rows.
    group = group.drop_duplicates(RUN_KEY + ["Algorithm"])

    names, values, spreads, colours, labels = [], [], [], [], []
    for name, colour, *_ in ALGORITHMS:
        if name == "Ceiling":
            continue   # not a run, it has no termination
        rows = group[group["Algorithm"] == name]
        if rows.empty:
            continue   # not run in this study, see --bark-variants
        early = rows[rows["Terminated_Early"]]
        names.append(name)
        colours.append(colour)
        values.append(early["Final_Pool_Fraction"].mean() if len(early) else 0.0)
        spreads.append(early["Final_Pool_Fraction"].std(ddof=1) if len(early) > 1 else 0.0)
        labels.append(f"{len(early)}/{len(rows)}")

    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    positions = np.arange(len(names))
    bars = ax.bar(positions, values, yerr=spreads, color=colours, width=0.6,
                  capsize=4, error_kw=dict(elinewidth=1.2))

    # Clear of the error bar, so the share is readable next to the mean.
    top = max([value + spread for value, spread in zip(values, spreads)] or [1.0]) or 1.0
    for bar, spread, label in zip(bars, spreads, labels):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + spread + 0.02 * top,
                label, ha="center", va="bottom", fontsize=8, color="#52514e")

    ax.set_xticks(positions, names)
    ax.set_ylabel("Pool size at early termination / Hilbert space dimension")
    ax.set_title(f"{title}\n(bars: mean over the runs that terminated early; "
                 f"labels: how many did)", fontsize=10)
    ax.set_ylim(0.0, top * 1.2)
    ax.grid(True, axis="y", **GRID_KWARGS)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    save_figure(fig, path)


# --------------------------------------------------------------------------- #
# Clustering the runs
# --------------------------------------------------------------------------- #

# The axes the runs can be clustered by, in the order the folder names list
# them. ``binned`` says whether the column is continuous and has to be cut into
# bins before it can be grouped on.
FACETS = (
    # short name  column                  binned  name in the titles
    ("N",         "Number_of_Sites",      False,  "N"),
    ("dim",       "Dimensions",           False,  "lattice dimension"),
    ("delta",     "Delta",                False,  "anisotropy delta"),
    ("J",         "J",                    True,   "coupling J"),
    ("Bz",        "Bz",                   True,   "field B_z"),
    ("gsdens",    "Ground_State_Density", True,   "ground-state density"),
    ("hamdens",   "Hamiltonian_Density",  True,   "Hamiltonian density"),
    ("overlap",   "Overlap",              True,   "initial overlap"),
)

DEFAULT_NUM_BINS = 3
# Below this many runs a cluster is skipped instead of drawn -- see plot_results.
DEFAULT_MIN_RUNS = 5
# Decades the ceiling has to lose in one grid step to count as a jump.
DEFAULT_CEILING_JUMP = 2.0


def bin_names(count: int) -> list:
    """Readable names for ``count`` quantile bins."""
    if count == 2:
        return ["low", "high"]
    if count == 3:
        return ["low", "mid", "high"]
    return [f"q{i + 1}" for i in range(count)]


def quantile_edges(values: pd.Series, num_bins: int) -> np.ndarray:
    """
    Equal-frequency bin edges of ``values``.

    Equal frequency rather than equal width: the densities, and the overlaps far
    more so, are spread over decades -- the initial states are sampled from the
    overlap distribution of the ground state, which is itself heavy-tailed --
    and equal-width bins would leave nearly every run in a single one. Repeated
    values share an edge, which is dropped, so a column with few distinct values
    comes out with fewer bins rather than with ties split between them.
    """
    quantiles = np.linspace(0.0, 1.0, num_bins + 1)
    return np.unique(np.quantile(values.to_numpy(dtype=float), quantiles))


def apply_bins(values: pd.Series, edges: np.ndarray) -> pd.Series:
    """Name the bin every value falls in."""
    if edges.size < 3:
        # A single bin: the column does not vary here, so it clusters nothing.
        return pd.Series("all", index=values.index)
    return pd.cut(values, edges, labels=bin_names(edges.size - 1),
                  include_lowest=True).astype(str)


def add_facet_labels(data: pd.DataFrame, runs: pd.DataFrame, num_bins: int,
                     scope: str) -> tuple:
    """
    Add one label column per facet; return their names and the edges cut on.

    The edges come back keyed by ``(short name, number of sites)`` -- with
    ``None`` in place of the number of sites under ``scope="global"``, where one
    cut covers the whole study -- so the figures can say in numbers what a
    folder called ``overlap-low`` actually holds. See plot_bin_histogram.

    The edges come from the runs, not from the rows: a run contributes one row
    per algorithm and budget and the number of budgets grows with the system
    size, so cutting on the rows would let the large systems decide where the
    bins of the small ones lie.

    ``scope="per-N"`` bins within each system size. Both densities and the
    overlaps shrink with N -- a ground state spread over 5% of a 2^12 dimensional
    space is a wide one -- so global bins would largely re-sort the runs by N and
    the density folders would be showing the size dependence again under another
    name. ``scope="global"`` is the literal reading, for when the absolute value
    is what matters.
    """
    labels, edges = [], {}
    for name, column, binned, _ in FACETS:
        label = f"Facet_{name}"
        if not binned:
            # ``%g`` rather than ``astype(int)``: the anisotropies are not all
            # integers, and truncating them would put delta = 0.5 and delta = 0
            # into the same folder while still calling it delta-0.
            data[label] = f"{name}-" + data[column].astype(float).map("{:g}".format)
        elif scope == "per-N":
            data[label] = ""
            for num_sites, block in data.groupby("Number_of_Sites"):
                cut = quantile_edges(runs.loc[runs["Number_of_Sites"] == num_sites, column],
                                     num_bins)
                edges[(name, int(num_sites))] = cut
                data.loc[block.index, label] = f"{name}-" + apply_bins(block[column], cut)
        else:
            cut = quantile_edges(runs[column], num_bins)
            edges[(name, None)] = cut
            data[label] = f"{name}-" + apply_bins(data[column], cut)
        labels.append(label)
    return labels, edges


# --------------------------------------------------------------------------- #
# What the bins mean in numbers
# --------------------------------------------------------------------------- #

# Neutral bars for every run, one categorical slot for the band a cluster keeps
# and the grey ink of the ceiling for the cuts: a histogram carries one series,
# so the accent is free to mark the selection instead of an identity.
HIST_COLOUR = "#d6d5d0"
HIST_SELECTED_COLOUR = "#2a78d6"
CUT_COLOUR = "#52514e"

HIST_NUM_BINS = 24
# Ratio of largest to smallest value above which the axis is drawn logarithmic.
HIST_LOG_SPAN = 50.0
# Decades a logarithmic axis is allowed to span. The overlap of a basis state
# that lies in another symmetry sector is zero up to round-off -- 1e-280 and
# exact zeros both occur -- and an axis reaching down there would squeeze the
# runs that have any overlap at all into its last inch. Everything further down
# than this goes into one bar outside the axis instead, which is the honest
# reading anyway: below the floor the values are numerically indistinguishable
# from zero and only their count means anything.
HIST_MAX_DECADES = 12.0


# One histogram's geometry: the bin edges, whether the axis is logarithmic,
# the value under which everything is drawn off the scale, the limits (fixed
# rather than autoscaled, so the panels of one figure agree and a label can be
# placed in axes coordinates), and whether anything is off the scale at all.
Layout = namedtuple("Layout", "bins log floor xlim underflow")


def format_cut(value: float) -> str:
    """A bin edge as a number that can be carried over into the text."""
    return f"{value:.2e}" if 0.0 < abs(value) < 1e-2 else f"{value:.3g}"


def histogram_layout(values: np.ndarray) -> Layout:
    """
    Bins and axis for a distribution of run properties.

    The overlaps and the densities run over decades, so equal-width bins on a
    linear axis would pile nearly every run into the first one -- the same
    reason quantile_edges cuts on equal frequency. Anything spanning less than
    HIST_LOG_SPAN is left linear, where the eye reads the shape more easily, and
    nothing is off the scale there: a linear axis holds zeros without trouble.

    On a logarithmic axis everything more than HIST_MAX_DECADES below the
    largest value is taken out of the bins and drawn in one bar off the scale
    instead, and the axis then starts at the smallest value that survives rather
    than at that threshold, so the decades between the negligible tail and the
    bulk of the runs do not take up most of the figure.
    """
    positive = values[values > 0.0]
    high = float(values.max()) if values.size else 0.0
    if positive.size and high > 0.0 and high / float(positive.min()) >= HIST_LOG_SPAN:
        kept = positive[positive >= high * 10.0 ** -HIST_MAX_DECADES]
        floor = float(kept.min()) if kept.size else high * 10.0 ** -HIST_MAX_DECADES
        bins = np.geomspace(floor, high, HIST_NUM_BINS + 1)
        underflow = bool((values < floor).any())
        ratio = bins[1] / bins[0]
        left = bins[0] / ratio ** 3 if underflow else bins[0] / np.sqrt(ratio)
        return Layout(bins, True, floor, (left, bins[-1] * np.sqrt(ratio)), underflow)

    low = float(values.min()) if values.size else 0.0
    if not high > low:
        # A single distinct value: a narrow window, so the one bar is visible.
        margin = abs(low) * 0.05 or 1.0
        bins = np.linspace(low - margin, high + margin, 4)
    else:
        bins = np.linspace(low, high, HIST_NUM_BINS + 1)
    pad = 0.04 * (bins[-1] - bins[0])
    return Layout(bins, False, -np.inf, (bins[0] - pad, bins[-1] + pad), False)


def underflow_bar(layout: Layout) -> tuple:
    """Left edge, width and centre of the bar holding what is off the scale."""
    ratio = layout.bins[1] / layout.bins[0]
    # A bin width clear of the first bin, so the bar reads as being off the
    # scale rather than as the start of it.
    left, right = layout.bins[0] / ratio ** 2, layout.bins[0] / ratio
    return left, right - left, float(np.sqrt(left * right))


def layout_fraction(layout: Layout, position: float) -> float:
    """Where ``position`` sits across the axes, as a fraction of their width."""
    low, high = layout.xlim
    fraction = ((np.log10(position / low) / np.log10(high / low)) if layout.log
                else (position - low) / (high - low))
    return float(min(max(fraction, 0.0), 1.0))


def place_label(ax: plt.Axes, fraction: float, height: float, text: str,
                colour: str, size: float) -> None:
    """
    Write ``text`` at ``fraction`` of the axes, kept inside them where it would
    otherwise hang over the edge -- the outermost band of a cut often ends at
    the last bin, and a tie can leave it one bin wide.
    """
    align = "left" if fraction < 0.06 else "right" if fraction > 0.94 else "center"
    ax.text(fraction, height, text, transform=ax.transAxes, ha=align,
            va="bottom" if height > 1.0 else "top", fontsize=size, color=colour)


def draw_bin_panel(ax: plt.Axes, values: pd.Series, held, edges: np.ndarray,
                   selected, layout: Layout) -> None:
    """
    One distribution with the cuts that named its bins written on top.

    ``held`` are the runs of the folder the figure is written into, drawn over
    the others. For a folder cut on this axis alone that is exactly the band
    between two cuts; for one cut on several axes it is the part of the band
    that survived the other cuts, which is what the folder actually averages.
    """
    array = values.to_numpy(dtype=float)
    names = bin_names(edges.size - 1) if edges.size >= 3 else ["all"]
    labels = apply_bins(values, edges)
    chosen = (np.empty(0) if held is None else held.to_numpy(dtype=float))
    inside = array >= layout.floor
    chosen_inside = chosen >= layout.floor

    ax.hist(array[inside], bins=layout.bins, color=HIST_COLOUR, label="all runs")
    if chosen_inside.any():
        ax.hist(chosen[chosen_inside], bins=layout.bins, color=HIST_SELECTED_COLOUR,
                label="runs in this folder")

    # Everything under the floor in one bar left of the axis. A cut down there
    # is drawn inside that bar, since its own place is not on the scale.
    under = None
    if layout.underflow:
        left, width, under = underflow_bar(layout)
        ax.bar(left, int((~inside).sum()), width=width, align="edge", color=HIST_COLOUR)
        if (~chosen_inside).any():
            ax.bar(left, int((~chosen_inside).sum()), width=width, align="edge",
                   color=HIST_SELECTED_COLOUR)

    if layout.log:
        ax.set_xscale("log")
    # Fixed limits, so every panel of the figure shows the same window and the
    # labels below can be placed as a fraction of it.
    ax.set_xlim(*layout.xlim)

    # The cuts, with their value spelled out -- the whole point of the figure.
    # Two cuts under the floor share the one bar, and so share one label.
    drawn = defaultdict(list)
    for edge in edges[1:-1]:
        position = under if under is not None and edge < layout.floor else edge
        drawn[position].append(format_cut(edge))
    for position, texts in drawn.items():
        ax.axvline(position, color=CUT_COLOUR, linestyle="--", linewidth=1.2, zorder=3)
        place_label(ax, layout_fraction(layout, position), 1.02, " / ".join(texts),
                    CUT_COLOUR, 7.0)

    # Which band is which, and how many runs ended up in it. A band reaching
    # under the floor is labelled over the part of it that is on the scale, or
    # over the off-scale bar if none of it is. Ties in a column with few
    # distinct values can leave a band a bin wide, so a label that would land on
    # its neighbour is dropped a line instead.
    counts = labels.value_counts()
    height, previous = 0.95, None
    for name, low, high in zip(names, edges[:-1], edges[1:]):
        if not layout.log:
            position = 0.5 * (low + high)
        elif high <= layout.floor:
            position = under if under is not None else layout.bins[0]
        else:
            position = float(np.sqrt(max(low, layout.bins[0])
                                     * min(high, layout.bins[-1])))
        fraction = layout_fraction(layout, position)
        if previous is not None and abs(fraction - previous) < 0.14:
            height = 0.76 if height == 0.95 else 0.95
        # The band holds this many runs; the folder, whose runs are the bars
        # drawn over them, can hold fewer once the other cuts have had their say.
        text = f"{name}\n{int(counts.get(name, 0))} runs"
        if name == selected and chosen.size and chosen.size != counts.get(name, 0):
            text += f", {chosen.size} here"
        place_label(ax, fraction, height, text,
                    HIST_SELECTED_COLOUR if name == selected else CUT_COLOUR, 7.5)
        previous = fraction

    ax.margins(y=0.35)
    ax.grid(True, axis="y", **GRID_KWARGS)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def name_underflow_bar(ax: plt.Axes, layout: Layout, values: np.ndarray) -> None:
    """Label the off-scale bar where its tick label would be."""
    ticks = [tick for tick in ax.get_xticks()
             if layout.bins[0] <= tick <= layout.bins[-1]]
    zeros = "0 or\n" if (values == 0.0).any() else ""
    ax.set_xticks(ticks + [underflow_bar(layout)[2]],
                  labels=[f"$10^{{{int(round(np.log10(tick)))}}}$" for tick in ticks]
                         + [f"{zeros}$<${format_cut(layout.floor)}"])
    ax.set_xlim(*layout.xlim)


def plot_bin_histogram(runs: pd.DataFrame, cluster_runs: pd.DataFrame, column: str,
                       axis_title: str, edges: dict, sites: list, selected,
                       title: str, path: Path) -> None:
    """
    The distribution a cut was taken from, with the cut drawn as a line.

    ``low``, ``mid`` and ``high`` in a folder name say where a run sits relative
    to the others and nothing about the value itself. This puts the numbers back:
    the histogram of every run the cut was taken over, a vertical line at each
    edge labelled with its value, and the runs this folder holds drawn over the
    rest, so the name, the number and the runs behind it are in one figure.

    Under ``bin_scope="per-N"`` every system size has its own cut, so there is
    one panel per size the folder holds. The bins are taken from all of them at
    once and the axis is shared, so the shift of the whole distribution with N
    is visible next to the cuts that follow it.
    """
    def per_site(frame):
        return dict((site, frame[column] if site is None
                     else frame.loc[frame["Number_of_Sites"] == site, column])
                    for site in sites)

    values, held = per_site(runs), per_site(cluster_runs)
    pooled = pd.concat(values.values()).to_numpy(dtype=float)
    layout = histogram_layout(pooled)
    # A folder holding every run it would highlight -- ``all/``, ``by_N/`` --
    # has nothing to pick out of its own distribution.
    if sum(len(held[site]) for site in sites) == pooled.size:
        held = dict((site, None) for site in sites)

    fig, axes = plt.subplots(len(sites), 1, sharex=True, squeeze=False,
                             figsize=(5.5, 1.1 + 1.9 * len(sites)))
    for ax, site in zip(axes[:, 0], sites):
        draw_bin_panel(ax, values[site], held[site], edges[site], selected, layout)
        ax.set_ylabel("runs" if site is None else f"runs (N = {site})")
    axes[-1, 0].set_xlabel(axis_title)
    if layout.underflow:
        name_underflow_bar(axes[-1, 0], layout, pooled)

    fig.suptitle(f"{axis_title} over all runs, and the cuts behind the bins"
                 f"\n{title}", fontsize=10)
    fig.tight_layout()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if len(handles) > 1:
        fig.legend(handles, labels, frameon=False, fontsize=8, ncol=len(handles),
                   loc="lower center", bbox_to_anchor=(0.5, -0.02))
    save_figure(fig, path)


def cluster_histograms(group: pd.DataFrame, names: list, key: tuple,
                       runs: pd.DataFrame, edges: dict, title: str,
                       directory: Path, scope: str) -> int:
    """
    The distributions behind one cluster's bins; returns how many were written.

    Drawn for the continuous axes the cluster is actually cut on, so the folder
    holding ``overlap-low`` also holds the histogram that says what low means.
    A cluster cut on none of them -- ``all/``, ``by_N/``, ``by_dim/`` -- gets
    all of them instead: it holds every run at that size, which is exactly the
    distribution the other folders are carved out of.
    """
    selected = dict(zip(names, (value.split("-", 1)[1] for value in key)))
    binned = [(name, column, axis_title) for name, column, is_binned, axis_title
              in FACETS if is_binned]
    targets = [facet for facet in binned if facet[0] in selected] or binned

    sites = ([None] if scope == "global"
             else sorted(int(site) for site in group["Number_of_Sites"].unique()))
    cluster_runs = group.drop_duplicates(RUN_KEY)
    for name, column, axis_title in targets:
        plot_bin_histogram(runs, cluster_runs, column, axis_title,
                           dict((site, edges[(name, site)]) for site in sites),
                           sites, selected.get(name), title,
                           directory / f"distribution_{name}.pdf")
    return len(targets)


def bin_edge_table(runs: pd.DataFrame, edges: dict) -> pd.DataFrame:
    """Every cut as a row, so the bins can also be read off a table."""
    columns = dict((name, column) for name, column, *_ in FACETS)
    rows = []
    for (name, site), cut in sorted(edges.items(), key=lambda item: (item[0][0],
                                                                    item[0][1] or 0)):
        values = (runs[columns[name]] if site is None
                  else runs.loc[runs["Number_of_Sites"] == site, columns[name]])
        labels = apply_bins(values, cut)
        names = bin_names(cut.size - 1) if cut.size >= 3 else ["all"]
        for bin_name, low, high in zip(names, cut[:-1], cut[1:]):
            rows.append({"Axis": name, "Column": columns[name],
                         "Number_of_Sites": "all" if site is None else site,
                         "Bin": bin_name, "Lower": low, "Upper": high,
                         "Runs": int((labels == bin_name).sum())})
    return pd.DataFrame(rows)


def cluster_title(names: list, key: tuple) -> str:
    """Human-readable version of a cluster's label tuple."""
    titles = dict((name, title) for name, _, _, title in FACETS)
    return ", ".join(f"{titles[name]} = {value.split('-', 1)[1]}"
                     for name, value in zip(names, key))


def ceiling_cutoff(group: pd.DataFrame, min_drop: float):
    """
    The budget just before the ceiling falls off a cliff, or None if it does not.

    Once a pool covers the support of the ground state the ceiling's infidelity
    drops to the numerical floor within one grid step. The y-axis then has to
    span every decade down to that floor and the region where the protocols
    actually differ is squeezed into the top of the figure. This finds the first
    step in which the ceiling loses more than ``min_drop`` decades -- a smooth
    stretch loses a fraction of one -- and returns the last budget before it,
    which is where a zoomed figure should stop.
    """
    ceiling = group[group["Algorithm"] == "Ceiling"]
    if ceiling.empty:
        return None
    mean = ceiling.groupby("Budget_Fraction")["Log_Infidelity"].mean().sort_index()
    drops = -mean.diff()
    jumps = drops.index[drops > min_drop]
    if not len(jumps):
        return None
    before = mean.index[mean.index < jumps[0]]
    # Cutting down to a couple of points does not make a figure worth drawing.
    return float(before[-1]) if before.size >= 3 else None


def cluster_plots(group: pd.DataFrame, title: str, directory: Path, min_drop: float) -> int:
    """Every figure of one cluster of runs; returns how many were written."""
    written = 0
    curves = on_common_grid(group)
    cutoff = ceiling_cutoff(curves, min_drop)
    zoomed = curves[curves["Budget_Fraction"] <= cutoff] if cutoff is not None else None
    for error in ("std", "sem", "median"):
        plot_curves(curves, title, directory / f"curves_{error}.pdf", error)
        plot_ratio(curves, title, directory / f"ratio_{error}.pdf", error)
        written += 2
        if zoomed is not None:
            zoom_title = f"{title} -- up to the jump in the ceiling"
            plot_curves(zoomed, zoom_title, directory / f"curves_{error}_zoom.pdf", error)
            plot_ratio(zoomed, zoom_title, directory / f"ratio_{error}_zoom.pdf", error)
            written += 2
    plot_termination(group, title, directory / "termination.pdf")
    return written + 1


def plot_results(data_file: str, output_root: Path = OUTPUT_ROOT,
                 num_bins: int = DEFAULT_NUM_BINS, min_runs: int = DEFAULT_MIN_RUNS,
                 bin_scope: str = "per-N", ceiling_jump: float = DEFAULT_CEILING_JUMP) -> None:
    """
    Every figure, in one folder per way of clustering the runs.

    The runs are cut by the axes of FACETS -- system size, lattice dimension,
    anisotropy, coupling, field, ground-state density, Hamiltonian density and
    the overlap of the initial state. The plain average over everything goes to
    ``all/``, each axis alone to ``by_<axis>/`` (``by_gsdens/``), and system size
    together with each of the other axes to ``by_N_<axis>/`` (``by_N_gsdens/``).
    Deeper combinations are not drawn: they cut the runs into hundreds of
    clusters, most of which hold too few runs to say anything. Every
    cluster gets a subfolder holding the same figures, so the path says exactly
    what is held fixed and nothing has to be read off a file name:

        by_N_overlap/N-10_overlap-high/curves_sem.pdf

    Since the x-axis is K / 2^N and not K, clusters that do not fix N are
    averages over system sizes, which is a different statement from the panels
    per (N, lattice dimension) -- those live in ``by_N_dim/``.

    Clusters holding fewer than ``min_runs`` runs are skipped rather than drawn:
    the deep combinations cut the runs into hundreds of cells, and a mean with a
    standard error over two of them is a figure that invites conclusions it
    cannot carry. ``plot_index.csv`` lists everything that was drawn together
    with the run count behind it.

    Since ``overlap-low`` says only where a run sits among the others, every
    cluster also gets ``distribution_<axis>.pdf`` for the continuous axes it is
    cut on: the histogram of that quantity over all runs, with the quantile cuts
    as labelled vertical lines and the band this folder keeps picked out of the
    bars. The same numbers are tabulated once in ``bin_edges.csv``.

    Finally the figures of the paper are drawn from the same file, by
    PaperFigures.make_figures, into ``output_root / "PaperFigures"``.
    """
    data = add_log_infidelity(pd.read_csv(data_file))
    print(f"Loaded {len(data)} rows from {data_file}")
    # Results written before the longer bonds existed are nearest-neighbour ones.
    if "Max_Distance" not in data.columns:
        data["Max_Distance"] = 1
    data = drop_trivial_ground_states(data)
    data = drop_small_gaps(data)

    # One row per run, which is what the cuts are taken on and what the
    # histograms of them show -- a run contributes many rows to ``data``.
    runs_frame = data.drop_duplicates(RUN_KEY).copy()
    labels, edges = add_facet_labels(data, runs_frame, num_bins, bin_scope)
    names = [name for name, *_ in FACETS]
    # Everything, each axis alone, and system size with each of the others.
    size = names.index("N")
    combinations = ([()] + [(i,) for i in range(len(FACETS))]
                    + [(size, i) for i in range(len(FACETS)) if i != size])

    index, written, skipped = [], 0, 0
    for combination in combinations:
        folder = ("by_" + "_".join(names[i] for i in combination)) if combination else "all"
        groups = (data.groupby([labels[i] for i in combination]) if combination
                  else [((), data)])
        for key, group in groups:
            key = key if isinstance(key, tuple) else (key,)
            runs = len(group.drop_duplicates(RUN_KEY))
            if runs < min_runs:
                skipped += 1
                continue
            directory = output_root / folder / "_".join(key) if key else output_root / folder
            title = cluster_title([names[i] for i in combination], key) or "all runs"
            written += cluster_plots(group, title, directory, ceiling_jump)
            written += cluster_histograms(group, [names[i] for i in combination],
                                          key, runs_frame, edges, title,
                                          directory, bin_scope)
            index.append({"Folder": folder, "Cluster": "_".join(key) or "all",
                          "Runs": runs, "Path": str(directory)})
        print(f"{folder}: {len(index)} clusters so far, {written} figures")

    output_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(index).to_csv(output_root / "plot_index.csv", index=False)
    bin_edge_table(runs_frame, edges).to_csv(output_root / "bin_edges.csv", index=False)
    print(f"Wrote {written} PDF files in {len(index)} clusters under {output_root}/ "
          f"({skipped} clusters skipped for holding fewer than {min_runs} runs)")
    print(f"index: {output_root / 'plot_index.csv'}")
    print(f"bins:  {output_root / 'bin_edges.csv'}")

    # Imported here rather than at the top: PaperFigures imports this module.
    import PaperFigures
    PaperFigures.make_figures(data_file, output_root / "PaperFigures", "pdf")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["plan", "run", "merge", "plot"])
    parser.add_argument("--num-hamiltonians", type=int, default=20,
                        help="number of (J, B_z) draws; each one is run at every "
                             "(num_sites, dimension, delta, max_distance)")
    parser.add_argument("--num-sites", type=int, nargs="+", default=DEFAULT_NUM_SITES)
    parser.add_argument("--dimensions", type=int, nargs="+", default=DEFAULT_DIMENSIONS,
                        help="lattice dimensions: 1 for a chain, 2 for the "
                             "most-square open rectangle")
    parser.add_argument("--deltas", type=float, nargs="+", default=DEFAULT_DELTAS,
                        help="anisotropies of the XXZ Hamiltonians")
    parser.add_argument("--distances", type=int, nargs="+", default=DEFAULT_DISTANCES,
                        help="largest bond distances of the Hamiltonians, one study "
                             "each; 1 is nearest neighbours only")
    parser.add_argument("--num-initial-states", type=int, default=DEFAULT_NUM_INITIAL_STATES,
                        help="initial states per Hamiltonian, drawn uniformly at "
                             "random from the basis states the ground state is "
                             "made of (see GROUND_STATE_WEIGHT); with --balanced, "
                             "runs per Hamiltonian at most, chosen with it")
    parser.add_argument("--bark-variants", nargs="+", choices=list(BARK_VARIANTS),
                        default=list(BARK_VARIANTS),
                        help="BARK versions to run next to SKQD; must match between "
                             "run and merge (a .partial is checked against it)")
    parser.add_argument("--n-repeats", type=int, default=DEFAULT_N_REPEATS,
                        help="repeats of the SKQD trajectory per run")
    parser.add_argument("--grid-points", type=int, default=DEFAULT_GRID_POINTS,
                        help="log-spaced budgets at which the curves are read")
    parser.add_argument("--max-fraction", type=float, default=DEFAULT_MAX_FRACTION,
                        help="largest budget, as a fraction of the Hilbert space")
    parser.add_argument("--skqd-max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS,
                        help="safety cap on the applications of U(t) in one SKQD run; "
                             "runs that hit it are marked max_iterations in the "
                             "Termination column")
    parser.add_argument("--num-jobs", type=int, default=20,
                        help="size of the SLURM array")
    parser.add_argument("--job-index", type=int, default=None,
                        help="this task's index; defaults to $SLURM_ARRAY_TASK_ID")
    parser.add_argument("--shard-dir", default="bitstring_shards_heisenberg")
    parser.add_argument("--output", default="equal_bitstrings_results.csv",
                        help="merge mode: where to write the combined CSV; "
                             "plot mode: which CSV to read")
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT),
                        help="plot mode: where to write the figures")
    parser.add_argument("--num-bins", type=int, default=DEFAULT_NUM_BINS,
                        help="plot mode: quantile bins the continuous axes "
                             "(the densities and the overlap) are cut into")
    parser.add_argument("--bin-scope", choices=["per-N", "global"], default="per-N",
                        help="plot mode: whether those bins are taken within each "
                             "system size or over the whole study")
    parser.add_argument("--min-runs", type=int, default=DEFAULT_MIN_RUNS,
                        help="plot mode: clusters holding fewer runs than this are "
                             "not drawn")
    parser.add_argument("--ceiling-jump", type=float, default=DEFAULT_CEILING_JUMP,
                        help="plot mode: decades the ceiling has to lose in one "
                             "budget step for the extra figures that stop in front "
                             "of it to be drawn")
    parser.add_argument("--balance", choices=["cost", "stratified"], default="cost",
                        help="how cells are spread over the array; must match "
                             "between plan, run and merge")
    parser.add_argument("--dense-limit", type=int, default=DEFAULT_DENSE_LIMIT,
                        help="Hilbert-space dimension up to which the full dense "
                             "eigendecomposition is computed and handed to SKQD "
                             "(0 disables it)")
    field = parser.add_mutually_exclusive_group()
    field.add_argument("--transversal", action="store_true",
                       help="draw the field into B_x and set B_z to 0, transversal "
                            "to the spins of the delta -> infinity limit; must "
                            "match between plan, run and merge")
    field.add_argument("--balanced", action="store_true",
                       help="select the Hamiltonians, with a tilted field, together "
                            "with their initial states, so that the runs spread "
                            "evenly over log10(density) in [-3, 0] and over "
                            "log10(overlap) in [-4, log10(0.5)] "
                            f"for every (N, dimension, delta, distance); kept in "
                            f"<shard-dir>/{BALANCED_TABLE}; must match between plan, "
                            "run and merge")
    parser.add_argument("--overwrite", action="store_true",
                        help="re-run a job even if its shard already exists")
    parser.add_argument("--no-resume", dest="resume", action="store_false",
                        help="ignore any .partial file and re-run every cell")
    parser.add_argument("--include-partial", action="store_true",
                        help="merge: also take the finished cells out of the "
                             ".partial files of jobs that never completed")
    parser.set_defaults(resume=True)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    # A variant named twice would be run twice and break the row count.
    args.bark_variants = list(dict.fromkeys(args.bark_variants))

    if args.mode == "run" and args.job_index is None:
        env = os.environ.get("SLURM_ARRAY_TASK_ID")
        if env is None:
            sys.exit("--job-index is required outside a SLURM array")
        args.job_index = int(env)

    if args.mode == "plan":
        cells = study_cells(args)
        plan = describe_plan(cells, args.num_jobs, args.balance)
        rows = sum(expected_rows(cell, args) for cell in cells)
        print(f"{len(cells)} cells over {args.num_jobs} jobs "
              f"({rows} rows total, balance={args.balance})\n")
        print(plan.to_string(index=False))
        spread = plan["Cells"].max() - plan["Cells"].min()
        print(f"\ncells per job: min {plan['Cells'].min()}, max {plan['Cells'].max()} "
              f"(spread {spread})")
        imbalance = plan["Load"].max() / max(plan["Load"].min(), 1e-9)
        print(f"estimated load: min {plan['Load'].min()}, max {plan['Load'].max()} "
              f"(heaviest job is {imbalance:.2f}x the lightest)")
        print(f"\nsbatch --array=0-{args.num_jobs - 1} submit_bitstrings.sh")
    elif args.mode == "run":
        run_job(args)
    elif args.mode == "merge":
        merge_shards(args)
    else:
        plot_results(args.output, Path(args.output_root), num_bins=args.num_bins,
                     min_runs=args.min_runs, bin_scope=args.bin_scope,
                     ceiling_jump=args.ceiling_jump)


if __name__ == "__main__":
    main()
