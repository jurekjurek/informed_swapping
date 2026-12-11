"""
Metrics for a pool trajectory on the 49Q problem.

* coverage(k): how many of the 512 ground-state support configurations (for the
  better of the two degenerate copies, qubit 48 = 0 / 1) are in pool[:k].
* k_exact: first k with a full copy of the support in the pool; from there on
  the projected ground energy equals E0 (to machine precision).
* E(k), F(k) at checkpoints: lowest eigenpair of H projected onto pool[:k];
  F is the weight of that vector on the (2-fold degenerate) ground manifold.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as sla
from scipy.linalg import eigh

Q48 = np.uint64(1 << 48)


class Reference:
    """The ground state; both copies of the qubit-48 degeneracy count as exact."""

    def __init__(self, states, amps, energy):
        self.E0 = float(energy)
        s = np.asarray(states, dtype=np.uint64)
        a = np.asarray(amps, dtype=float)
        self.copies = [(s, a), (s ^ Q48, a)]

    @property
    def all_support(self):
        return np.concatenate([c[0] for c in self.copies])

    def positions(self, pool):
        """Position in pool of every support configuration (inf if absent)."""
        order = np.argsort(pool)
        sp_ = pool[order]
        out = []
        for s, _ in self.copies:
            p = np.searchsorted(sp_, s)
            p[p >= pool.size] = 0
            hit = sp_[p] == s
            pos = np.full(s.size, np.inf)
            pos[hit] = order[p[hit]]
            out.append(pos)
        return out

    def coverage_curve(self, pool, ks):
        pos = self.positions(pool)
        cov = np.array([[np.sum(p < k) for p in pos] for k in ks])
        return cov.max(axis=1)

    def k_exact(self, pool):
        return min(float(np.max(p)) + 1 for p in self.positions(pool))

    def fidelity(self, pool_k, vec):
        idx = {int(x): i for i, x in enumerate(pool_k.tolist())}
        f = 0.0
        for s, a in self.copies:
            ov = 0.0
            for x, amp in zip(s.tolist(), a.tolist()):
                j = idx.get(x)
                if j is not None:
                    ov += amp * vec[j]
            f += ov ** 2
        return f


def lowest(block):
    k = block.shape[0]
    if k <= 1500:
        w, v = eigh(block.toarray(), subset_by_index=[0, 0])
        return float(w[0]), v[:, 0]
    w, v = sla.eigsh(block, k=1, which="SA", tol=1e-12, maxiter=20000)
    return float(w[0]), v[:, 0]


def checkpoints(kmax, per_decade=12):
    ks = np.unique(np.round(np.logspace(0, np.log10(kmax), int(per_decade * np.log10(kmax)) + 1)).astype(int))
    return ks[(ks >= 1) & (ks <= kmax)]


def evaluate(H, ref: Reference, pool, ks=None, energies=True):
    pool = np.asarray(pool, dtype=np.uint64)
    if ks is None:
        ks = checkpoints(pool.size)
    ks = np.asarray(ks)
    cov = ref.coverage_curve(pool, ks)
    E = np.full(ks.size, np.nan)
    F = np.full(ks.size, np.nan)
    if energies:
        P = H.project(pool).tocsr()
        for i, k in enumerate(ks):
            e, v = lowest(P[:k, :k])
            E[i] = e
            F[i] = ref.fidelity(pool[:k], v)
    return {"k": ks, "coverage": cov, "E": E, "dE": E - ref.E0, "F": F,
            "k_exact": ref.k_exact(pool)}
