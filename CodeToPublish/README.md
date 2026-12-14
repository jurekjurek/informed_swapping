# BARK against SKQD: code and data of the figures

Reproduces Figs. 1–3 and A1–A4 (Heisenberg Hamiltonians) and the comparison
with SKQD on the 49-qubit guided sparse ground-state problem of Kirby et al.
(2026).

```
pip install -r requirements.txt       # Python 3.11
python make_figures.py                # figures/fig1_*.pdf ... figA4_*.pdf   (~3 min)
python guided_sparse_49q.py           # figures/bark_vs_skqd_energy_error.pdf (~20 s)
```

| File | Content |
| --- | --- |
| `protocols.py` | Imaginary-time BARK and SKQD |
| `LICENSE` | Apache License 2.0, for the code |
| `run_study.py` | Generates `data/heisenberg_results.csv.gz` |
| `make_figures.py` | Figs. 1–3 and A1–A4 from `data/heisenberg_results.csv.gz` |
| `guided_sparse_49q.py` | Runs BARK on the 49-qubit Hamiltonian and plots it against SKQD |
| `data/heisenberg_selection.csv` | The 4679 Hamiltonians (couplings `J_Per_Distance` = J_1;J_2;..., fields, lattice) and the initial states of their 17280 runs |
| `data/heisenberg_results.csv.gz` | Fidelity of BARK, SKQD and the ceiling at 30 budgets D per run |
| `data/49Q_v1_*.npy` | Hamiltonian and initial state of Kirby et al., from [quantum-advantage-tracker](https://github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io/tree/main/data/variational-problems/hamiltonians/guided_sparse_ground_state_problem/49Q_v1) (Apache-2.0, see `data/LICENSE-49Q_v1`) |
| `data/skqd_49q_energy_error_digitized.csv` | SKQD energy error against subspace dimension, digitized from arXiv:2603.03496 |

## The Heisenberg data

One row of `heisenberg_results.csv.gz` is one run (Hamiltonian, initial state),
one algorithm and one budget:

| Column | Meaning |
| --- | --- |
| `Hamiltonian_Index`, `Number_of_Sites`, `Dimensions`, `Delta`, `J`, `Bx`, `By`, `Bz`, `Max_Distance` | The Hamiltonian (J = J_1; all couplings are in the selection table) |
| `Ground_State_Density` | Fraction of basis states with ground-state weight above 0.1 / 2^N |
| `Gap` | E_1 - E_0 |
| `Initial_State_Index`, `Overlap` | Initial basis state b_0 and its ground-state weight |
| `Algorithm` | `BARK`, `SKQD` (mean fidelity of three runs) or `Ceiling` (sum of the D largest ground-state weights) |
| `Budget`, `Fidelity` | Number of bitstrings D and the fidelity reached with them |

To regenerate it (about 5000 CPU hours, split into independent jobs):

```
python run_study.py --num-jobs 40 --job-index 0    # ... to 39
python run_study.py --merge                        # results/heisenberg_results.csv.gz
python make_figures.py --data results/heisenberg_results.csv.gz
```

`python run_study.py --num-sites 6` runs only the N = 6 Hamiltonians, in
minutes.

The results are the same on every machine, up to round-off:

- Wherever a protocol picks the best of several candidates (BARK its next
  bitstring, SKQD its t and number of shots), scores within a relative
  `TIE_TOLERANCE` = 1e-10 of the best count as tied, and a fixed order decides:
  the smallest bitstring, the first grid point. In these symmetric Hamiltonians
  many candidates are exactly equal, and which of them comes out ahead by a few
  ulps depends on the numpy, scipy and qiskit versions.
- The t that SKQD's parabolic refinement finds between grid points is rounded
  to three significant digits; unrounded, it differs in its last digits from
  machine to machine.
- Where the lowest eigenvalue of H projected onto the pool is degenerate, the
  fidelity is that of the whole lowest eigenspace, not of one of its
  eigenvectors, which would be an arbitrary choice.
- Every SKQD run draws its shots from a generator of its own, seeded with the
  hash `cell_seed` of the Hamiltonian, the initial state and the run.

## License

The code is licensed under the Apache License 2.0 (`LICENSE`). The 49-qubit
Hamiltonian and initial state come from quantum-advantage-tracker under the same
license (`data/LICENSE-49Q_v1`).
