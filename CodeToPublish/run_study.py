"""
Generates data/heisenberg_results.csv.gz, the data of Figs. 1 to A4.

Every row of data/heisenberg_selection.csv is one Hamiltonian (a "cell"),

    H = sum_d J_d sum_<ij>_d (X_i X_j + Y_i Y_j + Delta Z_i Z_j) - sum_i (B_x X_i + B_y Y_i + B_z Z_i),

on an open chain or rectangle of N sites with bonds up to distance d_max,
together with the basis states the runs start from. For every initial state,
imaginary-time BARK, SKQD (hyperparameters tuned per run, then averaged over
three runs) and the ceiling (the K largest ground-state weights) are read at 30
log-spaced budgets K up to 2^N / 2.

The full study takes a few thousand CPU hours, so it is split into jobs:

    python run_study.py --num-jobs 40 --job-index 0     # ... up to 39, writes results/
    python run_study.py --merge                         # -> results/heisenberg_results.csv.gz
    python run_study.py --num-sites 6                   # only the N = 6 cells (minutes)
"""
import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit.quantum_info import SparsePauliOp
from scipy.linalg import eigh

from protocols import SKQD, bark_fidelities, fidelity_at_budget

HERE = Path(__file__).resolve().parent
SELECTION = HERE / "data/heisenberg_selection.csv"
RESULTS = HERE / "results"

GRID_POINTS = 30
MAX_FRACTION = 0.5
SKQD_REPEATS = 3
GROUND_STATE_WEIGHT = 0.1       # a basis state counts towards the density above 0.1 / 2^N
RUN_KEY = ["Hamiltonian_Index", "Number_of_Sites", "Dimensions", "Delta", "J", "Bx", "By",
           "Bz", "Max_Distance", "Initial_State_Index"]


def lattice_edges(num_sites: int, dimension: int, distance: int) -> list:
    """Bonds of Manhattan distance ``distance`` on an open chain or most-square rectangle."""
    if dimension == 1:
        return [(i, i + distance) for i in range(num_sites - distance)]
    rows = next(r for r in range(math.isqrt(num_sites), 0, -1) if num_sites % r == 0)
    cols = num_sites // rows
    edges = []
    for r in range(rows):
        for c in range(cols):
            for dr in range(distance + 1):
                for dc in {distance - dr, dr - distance}:
                    if (dr > 0 or dc >= 0) and r + dr < rows and 0 <= c + dc < cols:
                        edges.append((r * cols + c, (r + dr) * cols + c + dc))
    return sorted(edges)


def hamiltonian(cell):
    """The cell's Hamiltonian as a canonical CSR matrix."""
    terms = []
    for distance, J in enumerate(cell.J, start=1):
        edges = lattice_edges(cell.num_sites, cell.dimensions, distance)
        for pauli, coupling in (("XX", J), ("YY", J), ("ZZ", J * cell.delta)):
            if coupling != 0.0:
                terms += [(pauli, [i, j], coupling) for i, j in edges]
    for pauli, field in (("X", cell.Bx), ("Y", cell.By), ("Z", cell.Bz)):
        if field != 0.0:
            terms += [(pauli, [i], -field) for i in range(cell.num_sites)]
    H = SparsePauliOp.from_sparse_list(terms, num_qubits=cell.num_sites).simplify(atol=1e-12)
    H = H.to_matrix(sparse=True).tocsr()
    H.sum_duplicates()
    H.eliminate_zeros()
    return H


def cell_seed(cell) -> int:
    """Seed of the SKQD shots, a hash of the Hamiltonian's parameters."""
    fields = [cell.index, cell.num_sites, cell.dimensions, cell.delta, cell.J[0],
              cell.Bx, cell.By, cell.Bz]
    if cell.max_distance > 1:
        fields[4:] = [cell.J, cell.Bx, cell.By, cell.Bz, cell.max_distance]
    key = "|".join(repr(field) for field in fields).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def load_cells() -> list:
    cells = []
    for row in pd.read_csv(SELECTION, dtype={"J_Per_Distance": str,
                                             "Initial_States": str}).itertuples():
        cells.append(argparse.Namespace(
            index=int(row.Hamiltonian_Index), num_sites=int(row.Number_of_Sites),
            dimensions=int(row.Dimensions), delta=float(row.Delta),
            J=tuple(float(J) for J in row.J_Per_Distance.split(";")),
            Bx=float(row.Bx), By=float(row.By), Bz=float(row.Bz),
            max_distance=int(row.Max_Distance),
            initial_states=[int(s) for s in row.Initial_States.split(";")]))
    return cells


def run_cell(cell) -> list:
    seed = cell_seed(cell)
    H = hamiltonian(cell)
    dimension = H.shape[0]
    eigenvalues, eigenvectors = eigh(H.toarray())
    ground_state = eigenvectors[:, 0]
    probabilities = np.abs(ground_state) ** 2
    budgets = np.unique(np.round(np.logspace(0.0, np.log10(MAX_FRACTION * dimension),
                                             GRID_POINTS)).astype(int))
    ceiling = np.cumsum(np.sort(probabilities)[::-1])[budgets - 1]
    skqd = SKQD(H, eigenvalues, eigenvectors)
    cell_columns = {
        "Hamiltonian_Index": cell.index, "Number_of_Sites": cell.num_sites,
        "Dimensions": cell.dimensions, "Delta": cell.delta, "J": cell.J[0],
        "Bx": cell.Bx, "By": cell.By, "Bz": cell.Bz, "Max_Distance": cell.max_distance,
        "Ground_State_Density": np.count_nonzero(
            probabilities > GROUND_STATE_WEIGHT / dimension) / dimension,
        "Gap": float(eigenvalues[1] - eigenvalues[0]),
    }

    rows = []
    for initial_state in cell.initial_states:
        overlap = float(probabilities[initial_state])
        curves = {"BARK": bark_fidelities(H, initial_state, ground_state, budgets)}
        t, n_shots = skqd.optimize(initial_state, ground_state, budgets,
                                   (seed, initial_state, 0), SKQD_REPEATS)
        runs = [skqd.run(initial_state, t, n_shots, ground_state, budgets,
                         (seed, initial_state, 1, repeat))
                for repeat in range(SKQD_REPEATS)]
        # The pool of one bitstring, which neither protocol records, has fidelity = overlap.
        curves["SKQD"] = np.mean([fidelity_at_budget(np.append(1, sizes),
                                                     np.append(overlap, fidelities), budgets)
                                  for sizes, fidelities in runs], axis=0)
        curves["Ceiling"] = ceiling
        for algorithm, fidelities in curves.items():
            rows += [dict(cell_columns, Overlap=overlap, Initial_State_Index=initial_state,
                          Algorithm=algorithm, Budget=int(budget), Fidelity=float(fidelity))
                     for budget, fidelity in zip(budgets, fidelities)]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-jobs", type=int, default=1)
    parser.add_argument("--job-index", type=int, default=0)
    parser.add_argument("--num-sites", type=int, nargs="+", help="only these system sizes")
    parser.add_argument("--merge", action="store_true", help="merge the jobs' results")
    args = parser.parse_args()

    if args.merge:
        frame = pd.concat(pd.read_csv(path, float_precision="round_trip")
                          for path in sorted(RESULTS.glob("job_*.csv")))
        frame.sort_values(RUN_KEY + ["Algorithm", "Budget"]).to_csv(
            RESULTS / "heisenberg_results.csv.gz", index=False)
        return

    cells = load_cells()[args.job_index::args.num_jobs]
    if args.num_sites:
        cells = [cell for cell in cells if cell.num_sites in args.num_sites]
    rows = []
    for number, cell in enumerate(cells, start=1):
        rows += run_cell(cell)
        print(f"cell {number}/{len(cells)} done", flush=True)
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / f"job_{args.job_index:03d}.csv", index=False)


if __name__ == "__main__":
    main()
