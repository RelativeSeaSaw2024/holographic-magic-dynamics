#!/usr/bin/env python3
"""
Joint Experiment (Testing Grok's Spectral-Gap Mixing Conjecture):
  1 - (S1 - S2) / (S1 - S2)_Haar  <=  C * exp(-c * d * delta)
where delta = 1 - lambda_2 is the spectral gap of the interaction graph's
single-layer random-walk transition matrix T.

Fixed parameters:
  n_bulge = 8, n_out = 4, p = 4 (Page equipartition slice)
  Fixed depth d = 16, fixed magic k_T = 16 (Clifford + T-gate doping)
Sweeps a continuous family of exact same-gate-density interaction topologies
from pure 1D open chain (alpha=0, tiny delta) to full expander (alpha=1, delta~1),
plus a 2-cluster bottleneck graph, and fits log(deficit) vs. d * delta.
"""

import math
import numpy as np


def build_single_qubit_clifford_group():
    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2)
    S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    group = [np.eye(2, dtype=np.complex128)]

    def same_up_to_phase(A, B):
        idx = np.unravel_index(np.argmax(np.abs(A)), A.shape)
        if abs(B[idx]) < 1e-8:
            return False
        return np.allclose(A, (A[idx] / B[idx]) * B, atol=1e-7)

    q = list(group)
    while q:
        u = q.pop(0)
        for g in (H, S):
            c = g @ u
            if not any(same_up_to_phase(c, e) for e in group):
                group.append(c)
                q.append(c)
    return group


CLIFFORD_1Q = build_single_qubit_clifford_group()
CNOT = np.array(
    [[1, 0, 0, 0],
     [0, 1, 0, 0],
     [0, 0, 0, 1],
     [0, 0, 1, 0]],
    dtype=np.complex128,
)
T_GATE = np.array([[1, 0], [0, np.exp(1j * math.pi / 4)]], dtype=np.complex128)


def random_clifford_2q(rng):
    c = [CLIFFORD_1Q[int(rng.integers(24))] for _ in range(4)]
    return np.kron(c[2], c[3]) @ CNOT @ np.kron(c[0], c[1])


def apply_1q(state, gate2, q, n):
    axes = [q] + [i for i in range(n) if i != q]
    inv = np.argsort(axes)
    s = np.transpose(state, axes)
    orig = s.shape
    return np.transpose((gate2 @ s.reshape(2, -1)).reshape(orig), inv)


def apply_2q(state, gate4, q1, q2, n):
    axes = [q1, q2] + [i for i in range(n) if i not in (q1, q2)]
    inv = np.argsort(axes)
    s = np.transpose(state, axes)
    orig = s.shape
    return np.transpose((gate4 @ s.reshape(4, -1)).reshape(orig), inv)


def matching_transition_matrix(n, matchings):
    """Exact 1-layer lazy random-walk transition matrix T for a uniform family of matchings."""
    T = np.zeros((n, n), dtype=np.float64)
    for pairs in matchings:
        M = np.eye(n, dtype=np.float64)
        for u, v in pairs:
            M[u, u] = 0.5
            M[v, v] = 0.5
            M[u, v] = 0.5
            M[v, u] = 0.5
        T += M
    return T / len(matchings)


def spectral_gap(T):
    evals = np.sort(np.linalg.eigvalsh(T))[::-1]
    return float(1.0 - evals[1])


def renyi_split(state, n_out, p):
    psi = state.reshape(2 ** n_out, 2 ** p)
    rho = psi @ psi.conj().T
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-13]
    s1 = float(-np.sum(ev * np.log(ev)))
    s2 = float(-math.log(float(np.sum(ev ** 2))))
    return max(0.0, s1 - s2)


def haar_ref_d12(n_bulge, n_out, p, trials, rng):
    vals = []
    d_b = 2 ** n_bulge
    for _ in range(trials):
        psi = rng.normal(size=d_b) + 1j * rng.normal(size=d_b)
        psi /= np.linalg.norm(psi)
        vals.append(renyi_split(psi, n_out, p))
    return float(np.mean(vals))


def run_hybrid_topology(n, n_out, depth, k_t, alpha, trials, rng):
    """
    Each layer picks:
      - with prob (1 - alpha): 1D open-chain brickwork layer (even/odd alternating)
      - with prob alpha:       random perfect matching (expander / K_n)
    """
    p = n - n_out
    even_pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    odd_pairs = [(1, 2), (3, 4), (5, 6)]

    # Exact average 1-layer transition matrix T(alpha)
    T_1d = matching_transition_matrix(n, [even_pairs, odd_pairs])
    T_kn = np.full((n, n), 0.5 / (n - 1), dtype=np.float64)
    np.fill_diagonal(T_kn, 0.5)
    T = (1.0 - alpha) * T_1d + alpha * T_kn
    delta = spectral_gap(T)

    d12s = []
    for _ in range(trials):
        state = np.zeros((2,) * n, dtype=np.complex128)
        state[(0,) * n] = 1.0

        all_slots = [(l, q) for l in range(depth) for q in range(n)]
        chosen = rng.choice(len(all_slots), size=min(k_t, len(all_slots)), replace=False)
        t_slots = {all_slots[int(i)] for i in chosen}

        for layer in range(depth):
            if rng.random() < alpha:
                perm = rng.permutation(n)
                pairs = [(int(perm[2 * i]), int(perm[2 * i + 1])) for i in range(n // 2)]
            else:
                pairs = even_pairs if (layer % 2 == 0) else odd_pairs
            for q1, q2 in pairs:
                state = apply_2q(state, random_clifford_2q(rng), q1, q2, n)
            for q in range(n):
                if (layer, q) in t_slots:
                    state = apply_1q(state, T_GATE, q, n)

        d12s.append(renyi_split(state, n_out, p))

    return delta, float(np.mean(d12s)), float(np.std(d12s) / math.sqrt(trials))


def run_named_regular_graph(name, matchings, n, n_out, depth, k_t, trials, rng):
    p = n - n_out
    T = matching_transition_matrix(n, matchings)
    delta = spectral_gap(T)
    d12s = []
    for _ in range(trials):
        state = np.zeros((2,) * n, dtype=np.complex128)
        state[(0,) * n] = 1.0
        all_slots = [(l, q) for l in range(depth) for q in range(n)]
        chosen = rng.choice(len(all_slots), size=min(k_t, len(all_slots)), replace=False)
        t_slots = {all_slots[int(i)] for i in chosen}
        for layer in range(depth):
            pairs = matchings[layer % len(matchings)]
            for q1, q2 in pairs:
                state = apply_2q(state, random_clifford_2q(rng), q1, q2, n)
            for q in range(n):
                if (layer, q) in t_slots:
                    state = apply_1q(state, T_GATE, q, n)
        d12s.append(renyi_split(state, n_out, p))
    return name, delta, float(np.mean(d12s)), float(np.std(d12s) / math.sqrt(trials))


def main():
    rng = np.random.default_rng(20261202)
    n, n_out, p = 8, 4, 4
    depth = 16
    k_t = 16
    trials = 45

    haar_d12 = haar_ref_d12(n, n_out, p, 200, rng)
    print(f"Exact Haar Reference (n={n}, n_out={n_out}, p={p}): (S1 - S2)_Haar = {haar_d12:.5f} nats\n")

    print("=== TEST 1: TUNABLE SPECTRAL-GAP HYBRID FAMILY (d=16, k_T=16, n=8) ===")
    print(f"{'alpha':>6} | {'Gap delta':>9} | {'d * delta':>9} | {'S1 - S2':>8} | {'Frac Haar':>9} | {'Deficit 1-f':>11}")
    xs, ys = [], []
    for alpha in [0.0, 0.05, 0.12, 0.25, 0.45, 0.70, 1.0]:
        delta, m_d12, se = run_hybrid_topology(n, n_out, depth, k_t, alpha, trials, rng)
        frac = m_d12 / haar_d12
        deficit = 1.0 - frac
        print(f"{alpha:>6.2f} | {delta:>9.4f} | {depth*delta:>9.3f} | {m_d12:>8.4f} | {frac*100:>8.1f}% | {deficit:>11.4f}")
        if deficit > 0.03:
            xs.append(depth * delta)
            ys.append(math.log(deficit))

    # Log-linear fit: ln(deficit) = ln(C) - c * (d * delta)
    if len(xs) >= 3:
        slope, intercept = np.polyfit(xs, ys, 1)
        c_fit = -slope
        C_fit = math.exp(intercept)
        y_pred = slope * np.array(xs) + intercept
        ss_res = float(np.sum((np.array(ys) - y_pred) ** 2))
        ss_tot = float(np.sum((np.array(ys) - np.mean(ys)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        print(f"\nExponential Mixing Fit (deficit > 3%):  1 - f ~= {C_fit:.3f} * exp(-{c_fit:.3f} * d * delta)   [R^2 = {r2:.4f}]")

    print("\n=== TEST 2: NAMED REGULAR GRAPHS AT FIXED d=16, k_T=16 ===")
    # 1. 2-regular 1D Ring C_8
    c8 = [[(0, 1), (2, 3), (4, 5), (6, 7)], [(1, 2), (3, 4), (5, 6), (7, 0)]]
    # 2. 3-regular 2-Cluster Bottleneck (two K4-minus-1 cliques linked by 1 bridge each)
    bottleneck = [
        [(0, 1), (2, 3), (4, 5), (6, 7)],
        [(0, 2), (1, 3), (4, 6), (5, 7)],
        [(0, 3), (1, 2), (4, 7), (5, 6)],
        [(0, 1), (2, 3), (4, 5), (6, 7)],
        [(3, 4), (0, 2), (1, 3), (5, 6)],  # weak single bridge (3,4)
    ]
    # Clean 3-regular 2-bridge prism/dumbbell on 8 vertices (exact 3-edge-coloring):
    dumbbell = [
        [(0, 1), (2, 3), (4, 5), (6, 7)],
        [(0, 2), (1, 3), (4, 6), (5, 7)],
        [(0, 3), (1, 4), (2, 5), (6, 7)],  # two bridges (1,4) and (2,5)
    ]
    # 3. 3-regular Hypercube Q_3 (3 exact edge-disjoint perfect matchings)
    q3 = [
        [(0, 1), (2, 3), (4, 5), (6, 7)],
        [(0, 2), (1, 3), (4, 6), (5, 7)],
        [(0, 4), (1, 5), (2, 6), (3, 7)],
    ]
    # 4. 3-regular Mobius Ladder M_8 (3 exact edge-disjoint perfect matchings)
    m8 = [
        [(0, 1), (2, 3), (4, 5), (6, 7)],
        [(1, 2), (3, 4), (5, 6), (7, 0)],
        [(0, 4), (1, 5), (2, 6), (3, 7)],
    ]

    print(f"{'Graph':>18} | {'Gap delta':>9} | {'d * delta':>9} | {'S1 - S2':>8} | {'Frac Haar':>9} | {'Deficit':>8}")
    for name, matchings in [
        ("1D Ring C_8", c8),
        ("3-Reg Dumbbell", dumbbell),
        ("3-Reg Mobius M_8", m8),
        ("3-Reg Cube Q_3", q3),
    ]:
        nm, dl, md, se = run_named_regular_graph(name, matchings, n, n_out, depth, k_t, trials, rng)
        f = md / haar_d12
        print(f"{nm:>18} | {dl:>9.4f} | {depth*dl:>9.3f} | {md:>8.4f} | {f*100:>8.1f}% | {1-f:>8.4f}")


if __name__ == "__main__":
    main()
