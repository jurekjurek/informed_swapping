"""
Matrix-free access to a real Pauli Hamiltonian on up to 63 qubits.

Basis states are integers in Qiskit ordering (bit q of the integer is qubit q,
which is character n-1-q of a Pauli label). For a Pauli P = i^{nY} X^a Z^b,

    <x ^ a | P | x> = i^{nY} (-1)^{popcount(b & x)},

so every term with the same X-mask ``a`` contributes to the same matrix element
and a row of H has at most (#distinct X-masks) entries. Only Hamiltonians with
an even number of Y's per term (i.e. real H) are supported.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class PauliHamiltonian:
    def __init__(self, labels, coeffs, atol: float = 1e-14):
        labels = [str(p) for p in labels]
        coeffs = np.asarray([complex(c) for c in coeffs])
        self.n = len(labels[0])
        assert self.n <= 63
        n = self.n

        xm, zm, cf = [], [], []
        for p, c in zip(labels, coeffs):
            a = b = 0
            ny = 0
            for k, ch in enumerate(p):
                q = n - 1 - k
                if ch in "XY":
                    a |= 1 << q
                if ch in "ZY":
                    b |= 1 << q
                ny += ch == "Y"
            phase = 1j ** ny
            value = complex(c * phase)
            if abs(value.imag) > 1e-12:
                raise ValueError("only real Hamiltonians are supported")
            xm.append(a)
            zm.append(b)
            cf.append(value.real)
        xm = np.array(xm, dtype=np.uint64)
        zm = np.array(zm, dtype=np.uint64)
        cf = np.array(cf)

        self.diag_z = zm[xm == 0]
        self.diag_c = cf[xm == 0]

        off = xm != 0
        masks, inverse = np.unique(xm[off], return_inverse=True)
        self.masks = masks                      # (G,) distinct off-diagonal X-masks
        self.off_z = zm[off]                    # (T,)
        self.off_c = cf[off]
        # (T, G) indicator: term t belongs to group g
        self.group = sp.csr_matrix((np.ones(off.sum()), (np.arange(off.sum()), inverse)),
                                   shape=(off.sum(), masks.size))
        self.atol = atol

    # ------------------------------------------------------------------ #
    @staticmethod
    def _signs(states: np.ndarray, zmasks: np.ndarray) -> np.ndarray:
        par = np.bitwise_count(states[:, None] & zmasks[None, :]) & 1
        return 1.0 - 2.0 * par

    def diagonal(self, states) -> np.ndarray:
        states = np.atleast_1d(np.asarray(states, dtype=np.uint64))
        return self._signs(states, self.diag_z) @ self.diag_c

    def rows(self, states):
        """
        For a batch of states x, return (neighbours, values) of shape (m, G):
        neighbours[i, g] = x_i ^ mask_g, values[i, g] = <x_i ^ mask_g | H | x_i>.
        Entries whose value vanishes (|v| <= atol) are flagged by value 0.
        """
        states = np.atleast_1d(np.asarray(states, dtype=np.uint64))
        vals = (self.group.T @ (self._signs(states, self.off_z) * self.off_c).T).T
        vals = np.asarray(vals)
        vals[np.abs(vals) <= self.atol] = 0.0
        return states[:, None] ^ self.masks[None, :], vals

    def row(self, state: int):
        nb, v = self.rows([state])
        keep = v[0] != 0
        return nb[0][keep], v[0][keep]

    # ------------------------------------------------------------------ #
    def project(self, pool, chunk: int = 20000) -> sp.csr_matrix:
        """Sparse H restricted to ``pool`` (in the given order)."""
        pool = np.asarray(pool, dtype=np.uint64)
        order = np.argsort(pool)
        sorted_pool = pool[order]
        rows, cols, data = [], [], []
        for start in range(0, pool.size, chunk):
            block = pool[start:start + chunk]
            nb, v = self.rows(block)
            pos = np.searchsorted(sorted_pool, nb)
            pos[pos >= pool.size] = 0
            hit = (sorted_pool[pos] == nb) & (v != 0)
            r = np.nonzero(hit)
            rows.append(start + r[0])
            cols.append(order[pos[hit]])
            data.append(v[hit])
        idx = np.arange(pool.size)
        rows.append(idx)
        cols.append(idx)
        data.append(self.diagonal(pool))
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        data = np.concatenate(data)
        return sp.csr_matrix((data, (rows, cols)), shape=(pool.size, pool.size))

    def apply(self, states, amps):
        """H applied to a sparse vector given as (states, amplitudes)."""
        states = np.asarray(states, dtype=np.uint64)
        amps = np.asarray(amps, dtype=float)
        nb, v = self.rows(states)
        out_s = np.concatenate([states, nb.ravel()])
        out_a = np.concatenate([self.diagonal(states) * amps, (v * amps[:, None]).ravel()])
        keep = out_a != 0
        u, inv = np.unique(out_s[keep], return_inverse=True)
        acc = np.zeros(u.size)
        np.add.at(acc, inv, out_a[keep])
        return u, acc


def load(path_h, path_x0):
    H = np.load(path_h, allow_pickle=False)
    x0 = int(np.load(path_x0, allow_pickle=False))
    return PauliHamiltonian(H[:, 0], H[:, 1]), x0, H
