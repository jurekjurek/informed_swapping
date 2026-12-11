"""
Certified exact ground state of the 49-qubit guided-sparse Hamiltonian.

The XX+YY ("hopping") terms split the 49 qubits into three 16-qubit patches and
the padding qubit 48. Every two-qubit term between different patches is half of
a coupling of the form (arXiv:2603.03496, Eq. 31)

    C_e = (I + s Z_v)/2 (x) (lam I + X_u),     s = +-1 (obfuscation),

which is positive semidefinite for every lam >= 1. Subtracting all C_e leaves a
sum of independent patch Hamiltonians, so

    E0 >= sum_patch min eig(H_patch)              (rigorous lower bound),

and the product of the patch ground states attains the bound exactly when every
C_e annihilates it. We check that matrix-free on all 49 qubits (energy and
residual), which certifies E0 and the ground state.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import scipy.sparse.linalg as sla

from pauli_ham import PauliHamiltonian


def _letters(p, n):
    return {n - 1 - k: ch for k, ch in enumerate(p) if ch != "I"}


def patches_from_hopping(labels, n):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for p in labels:
        L = _letters(p, n)
        if len(L) == 2 and len(set(L.values())) == 1 and set(L.values()) <= {"X", "Y"}:
            a, b = L
            parent[find(a)] = find(b)
    comps = defaultdict(list)
    for q in range(n):
        comps[find(q)].append(q)
    return sorted(comps.values(), key=lambda c: (-len(c), c))


def certified_ground_state(raw, x0: int, lam: float = 1.0, verbose: bool = True):
    labels = [str(p) for p in raw[:, 0]]
    coeffs = [complex(c).real for c in raw[:, 1]]
    n = len(labels[0])
    H = PauliHamiltonian(labels, coeffs)
    patches = patches_from_hopping(labels, n)
    where = {q: i for i, c in enumerate(patches) for q in c}

    def label(d):
        s = ["I"] * n
        for q, ch in d.items():
            s[n - 1 - q] = ch
        return "".join(s)

    op = defaultdict(float)
    for p, c in zip(labels, coeffs):
        op[p] += c
    const = 0.0
    couplings = []
    for p, c in zip(labels, coeffs):
        L = _letters(p, n)
        if len(L) == 2 and len({where[q] for q in L}) == 2:
            u = next(q for q in L if L[q] == "X")
            v = next(q for q in L if L[q] == "Z")
            s = 2.0 * c
            op[p] -= c
            op[label({u: "X"})] -= 0.5
            op[label({v: "Z"})] -= 0.5 * lam * s
            const += 0.5 * lam
            couplings.append((u, v, s))

    per = defaultdict(list)
    for p, c in op.items():
        if abs(c) > 1e-14:
            ws = {where[q] for q in _letters(p, n)}
            assert len(ws) == 1, f"term {p} still couples patches"
            per[ws.pop()].append((p, c))

    lower_bound = -const
    factors = []
    patch_info = []
    for i, qs in enumerate(patches):
        m = len(qs)
        local = {q: j for j, q in enumerate(qs)}
        if i not in per:  # free qubit(s): any state is a ground state of the remainder
            bits = sum((((x0 >> q) & 1) << j) for j, q in enumerate(qs))
            factors.append((qs, np.array([bits]), np.array([1.0])))
            patch_info.append({"qubits": qs, "free": True})
            continue
        ll, lc = [], []
        for p, c in per[i]:
            s = ["I"] * m
            for q, ch in _letters(p, n).items():
                s[m - 1 - local[q]] = ch
            ll.append("".join(s))
            lc.append(c)
        M = PauliHamiltonian(ll, lc).project(np.arange(2 ** m, dtype=np.uint64))
        w, V = sla.eigsh(M, k=4, which="SA", tol=1e-13)
        o = np.argsort(w)
        w, V = w[o], V[:, o]
        sup = np.nonzero(np.abs(V[:, 0]) > 1e-10)[0]
        lower_bound += w[0]
        factors.append((qs, sup, V[sup, 0]))
        patch_info.append({"qubits": qs, "free": False, "lowest": w.tolist(),
                           "gap": float(w[1] - w[0]), "support": int(sup.size)})

    states = np.array([0], dtype=np.uint64)
    amps = np.array([1.0])
    for qs, sup, a in factors:
        glob = np.zeros(sup.size, dtype=np.uint64)
        for j, q in enumerate(qs):
            glob |= ((sup.astype(np.uint64) >> np.uint64(j)) & np.uint64(1)) << np.uint64(q)
        states = (states[:, None] | glob[None, :]).ravel()
        amps = (amps[:, None] * a[None, :]).ravel()
    amps /= np.linalg.norm(amps)

    out_s, Hpsi = H.apply(states, amps)
    pos = np.searchsorted(out_s, states)
    E = float(amps @ Hpsi[pos])
    psi = np.zeros_like(Hpsi)
    psi[pos] = amps
    residual = float(np.linalg.norm(Hpsi - E * psi))
    x0_weight = float((amps[states == np.uint64(x0)] ** 2).sum())

    # Padding qubit: is the ground state degenerate in it?
    flipped = states ^ np.uint64(1 << 48)
    fs, fH = H.apply(flipped, amps)
    E_flip = float(amps @ fH[np.searchsorted(fs, flipped)])

    result = {"energy": E, "lower_bound": float(lower_bound), "residual": residual,
              "support": int(states.size), "x0_weight": x0_weight,
              "energy_qubit48_flipped": E_flip, "patches": patch_info,
              "couplings": len(couplings), "states": states, "amps": amps}
    if verbose:
        print(f"patches {[len(c) for c in patches]}, {len(couplings)} coupling terms")
        for i, info in enumerate(patch_info):
            if not info["free"]:
                print(f"  patch {i}: E = {info['lowest'][0]:.12f}, gap {info['gap']:.4g}, "
                      f"support {info['support']}")
        print(f"lower bound {lower_bound:.12f}, product state <H> = {E:.12f}, "
              f"residual {residual:.1e}, support {states.size}, |<x0|GS>|^2 = {x0_weight:.3e}")
        print(f"qubit 48 flipped: <H> = {E_flip:.12f} (degenerate: {abs(E_flip - E) < 1e-10})")
    return result
