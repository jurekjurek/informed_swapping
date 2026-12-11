"""
Energy error against subspace dimension on the 49-qubit instance of the guided
sparse ground-state problem of Kirby et al., arXiv:2603.03496 (2026): BARK
(imaginary-time BARK, tau = 0.3) against SKQD on IBM hardware, digitized from
that paper.

    python guided_sparse_49q.py       # -> figures/bark_vs_skqd_energy_error.pdf

The Hamiltonian and the initial state are those of the paper's SKQD run, from
github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io
(data/variational-problems/hamiltonians/guided_sparse_ground_state_problem/49Q_v1,
Apache-2.0). Nothing here builds a 2^49 object: H is applied term by term.
"""
import heapq
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.ticker import FixedLocator, LogLocator, NullLocator
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh

from make_figures import ALGORITHMS, MUTED_INK, OUTPUT, apply_style, style
from protocols import DEFAULT_TAU, imaginary_time_weights, pop_best

HERE = Path(__file__).resolve().parent
HAMILTONIAN = HERE / "data/49Q_v1_hamiltonian.npy"
INITIAL_STATE = HERE / "data/49Q_v1_initial_state_index.npy"
SKQD_DATA = HERE / "data/skqd_49q_energy_error_digitized.csv"
MAX_POOL = 600
EXACT = 1e-10           # below this an energy error is round-off, i.e. exact
FLOOR = 1e-8            # where exact energies are drawn, labelled 0


class PauliHamiltonian:
    """
    A real Pauli Hamiltonian on up to 63 qubits. Basis states are integers with
    bit q = qubit q (Qiskit order). A term P = i^{n_Y} X^a Z^b maps x to x ^ a
    with matrix element i^{n_Y} (-1)^{popcount(b & x)}.
    """

    def __init__(self, labels, coeffs):
        labels = [str(p) for p in labels]
        x = np.array([int(p.translate(str.maketrans("IXYZ", "0110")), 2) for p in labels],
                     dtype=np.uint64)
        z = np.array([int(p.translate(str.maketrans("IXYZ", "0011")), 2) for p in labels],
                     dtype=np.uint64)
        num_y = np.array([p.count("Y") for p in labels])
        assert not (num_y % 2).any(), "only real Hamiltonians are supported"
        c = np.array([complex(c).real for c in coeffs]) * (-1.0) ** (num_y // 2)
        diagonal = x == 0
        self.diag_z, self.diag_c = z[diagonal], c[diagonal]
        self.off_z, self.off_c = z[~diagonal], c[~diagonal]
        self.masks, group = np.unique(x[~diagonal], return_inverse=True)
        # (terms, masks) indicator: terms with the same X-mask reach the same state
        self.group = sp.csr_matrix((np.ones(group.size), (np.arange(group.size), group)),
                                   shape=(group.size, self.masks.size))

    @staticmethod
    def _signs(states, z_masks):
        return 1.0 - 2.0 * (np.bitwise_count(states[:, None] & z_masks[None, :]) & 1)

    def diagonal(self, states) -> np.ndarray:
        states = np.atleast_1d(np.asarray(states, dtype=np.uint64))
        return self._signs(states, self.diag_z) @ self.diag_c

    def rows(self, states):
        """Off-diagonal neighbours x ^ mask and values <x ^ mask|H|x>, shape (states, masks)."""
        states = np.atleast_1d(np.asarray(states, dtype=np.uint64))
        values = np.asarray((self.group.T @ (self._signs(states, self.off_z) * self.off_c).T).T)
        values[np.abs(values) <= 1e-14] = 0.0
        return states[:, None] ^ self.masks[None, :], values

    def project(self, pool, chunk: int = 20000) -> sp.csr_matrix:
        """H restricted to the states in pool, in that order."""
        pool = np.asarray(pool, dtype=np.uint64)
        order = np.argsort(pool)
        ordered = pool[order]
        rows, cols, data = [np.arange(pool.size)], [np.arange(pool.size)], [self.diagonal(pool)]
        for start in range(0, pool.size, chunk):
            neighbours, values = self.rows(pool[start:start + chunk])
            position = np.minimum(np.searchsorted(ordered, neighbours), pool.size - 1)
            hit = (ordered[position] == neighbours) & (values != 0)
            rows.append(start + np.nonzero(hit)[0])
            cols.append(order[position[hit]])
            data.append(values[hit])
        return sp.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(pool.size, pool.size))


def bark_pool(H: PauliHamiltonian, initial_state: int, max_pool_size: int,
              tau: float = DEFAULT_TAU) -> np.ndarray:
    """Imaginary-time BARK, as protocols.bark_pool but with H applied matrix-free."""
    pool, pooled = [initial_state], {initial_state}
    anchor_energy = float(H.diagonal([initial_state])[0])
    memory, queue = {}, []
    last = initial_state
    while len(pool) < max_pool_size:
        neighbours, couplings = H.rows([last])
        neighbours, couplings = neighbours[0][couplings[0] != 0], couplings[0][couplings[0] != 0]
        keep = np.fromiter((int(s) not in pooled for s in neighbours.tolist()), dtype=bool,
                           count=neighbours.size)
        candidates = neighbours[keep]
        if candidates.size:
            weights = imaginary_time_weights(H.diagonal(candidates), couplings[keep],
                                             anchor_energy, tau)
            for state, weight in zip(candidates.tolist(), weights.tolist()):
                if state not in memory or -weight < memory[state]:
                    memory[state] = -weight
                    heapq.heappush(queue, (-weight, state))
        best = pop_best(queue, memory)
        if best is None:
            break
        last = best[1]
        pool.append(last)
        pooled.add(last)
        anchor_energy = min(anchor_energy, float(H.diagonal([last])[0]))
    return np.array(pool, dtype=np.uint64)


def ground_energy_lower_bound(labels, coeffs) -> float:
    """
    A lower bound on E_0 (Kirby et al., App. C). The XX and YY terms split the
    qubits into patches; every term between two patches is c X_u Z_v with
    |c| <= 1/2, i.e. part of C = (I + s Z_v)/2 (I + X_u), s = 2c, which is
    positive semidefinite. H - sum C is a sum of independent patches, so the sum
    of their ground energies bounds E_0 from below.
    """
    labels = [str(p) for p in labels]
    n = len(labels[0])
    letters = [{n - 1 - k: ch for k, ch in enumerate(p) if ch != "I"} for p in labels]
    patch = list(range(n))

    def find(q):
        while patch[q] != q:
            q = patch[q]
        return q

    for term in letters:
        if len(term) == 2 and len(set(term.values())) == 1 and set(term.values()) <= {"X", "Y"}:
            a, b = term
            patch[find(a)] = find(b)

    def label(term):
        chars = ["I"] * n
        for q, ch in term.items():
            chars[n - 1 - q] = ch
        return "".join(chars)

    operator, constant = defaultdict(float), 0.0
    for p, c in zip(labels, coeffs):
        operator[p] += complex(c).real
    for p, c, term in zip(labels, coeffs, letters):
        if len({find(q) for q in term}) == 2:
            c = complex(c).real
            assert abs(c) <= 0.5 + 1e-12 and sorted(term.values()) == ["X", "Z"]
            u, v = (next(q for q in term if term[q] == ch) for ch in "XZ")
            operator[p] -= c
            operator[label({u: "X"})] -= 0.5
            operator[label({v: "Z"})] -= c
            constant += 0.5

    per_patch = defaultdict(list)
    for p, c in operator.items():
        if abs(c) > 1e-14:
            term = {q: ch for q, ch in zip(range(n - 1, -1, -1), p) if ch != "I"}
            roots = {find(q) for q in term}
            assert len(roots) == 1, f"{p} still couples two patches"
            per_patch[roots.pop()].append((term, c))
    bound = -constant
    for root, terms in per_patch.items():
        qubits = [q for q in range(n) if find(q) == root]
        local = {q: j for j, q in enumerate(qubits)}
        m = len(qubits)
        patch_labels = []
        for term, _ in terms:
            chars = ["I"] * m
            for q, ch in term.items():
                chars[m - 1 - local[q]] = ch
            patch_labels.append("".join(chars))
        matrix = PauliHamiltonian(patch_labels, [c for _, c in terms]).project(
            np.arange(2 ** m, dtype=np.uint64))
        bound += eigsh(matrix, k=4, which="SA", tol=1e-13)[0].min()
    return float(bound)


def bark_energy_error() -> pd.DataFrame:
    raw = np.load(HAMILTONIAN, allow_pickle=False)
    initial_state = int(np.load(INITIAL_STATE, allow_pickle=False))
    H = PauliHamiltonian(raw[:, 0], raw[:, 1])
    pool = bark_pool(H, initial_state, MAX_POOL)
    projected = H.project(pool).toarray()
    energies = np.array([eigh(projected[:k, :k], eigvals_only=True, subset_by_index=[0, 0])[0]
                         for k in range(1, pool.size + 1)])
    # E_0 lies between the lower bound and the lowest variational energy; they agree.
    E0 = ground_energy_lower_bound(raw[:, 0], raw[:, 1])
    assert energies.min() - E0 < EXACT, "E_0 is not certified"
    print(f"E_0 = {E0:.12f}; BARK is exact from K = {np.argmax(energies - E0 < EXACT) + 1}")
    return pd.DataFrame({"Subspace_Dimension": np.arange(1, pool.size + 1),
                         "Energy_Error": energies - E0})


def up_to_exact(frame: pd.DataFrame) -> tuple:
    """The curve up to its first exact point, exact values drawn at FLOOR."""
    k = frame["Subspace_Dimension"].to_numpy(dtype=float)
    error = frame["Energy_Error"].to_numpy(dtype=float)
    exact = np.nonzero(error < EXACT)[0]
    stop = exact[0] + 1 if exact.size else error.size
    return k[:stop], np.where(error[:stop] < EXACT, FLOOR, error[:stop])


def axis_break(ax, y: float) -> None:
    """Two short strokes across the left spine at height y."""
    trans = transforms.blended_transform_factory(ax.transAxes, ax.transData)
    dx, factor = 0.012, 10 ** 0.12
    for shift in (1 / factor, factor):
        ax.plot([-dx, dx], [y * shift / factor ** 0.5, y * shift * factor ** 0.5],
                transform=trans, color=MUTED_INK, linewidth=0.6, clip_on=False, zorder=5)
    ax.plot([0, 0], [y / factor, y * factor], transform=trans, color="white",
            linewidth=1.6, clip_on=False, zorder=4)


def main() -> None:
    styles = {name: (colour, marker, ls) for name, colour, marker, ls in ALGORITHMS}
    bark_k, bark_error = up_to_exact(bark_energy_error())
    skqd_k, skqd_error = up_to_exact(pd.read_csv(SKQD_DATA, comment="#"))

    apply_style()
    fig, ax = plt.subplots(layout="constrained", figsize=(3.4, 2.2))
    colour, marker, ls = styles["BARK"]
    marks = sorted(set((np.unique(np.round(np.logspace(0, np.log10(bark_k.size), 7))) - 1)
                       .astype(int).tolist()) | {bark_k.size - 1})
    ax.plot(bark_k, bark_error, color=colour, linestyle=ls, linewidth=1.2, marker=marker,
            markersize=3, markevery=marks, label="BARK", zorder=3)
    colour, marker, ls = styles["SKQD"]
    ax.plot(skqd_k, skqd_error, color=colour, linestyle=ls, linewidth=1.2, marker=marker,
            markersize=3, label="SKQD, Kirby et al. (2026)", zorder=3)

    ax.set_xscale("log")
    ax.set_yscale("log")
    style(ax)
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

    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "bark_vs_skqd_energy_error.pdf"
    fig.savefig(path, bbox_inches="tight")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
