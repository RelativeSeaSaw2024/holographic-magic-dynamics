#!/usr/bin/env python3
"""
Scaling Past 10 Qubits: Exact Petz Entanglement-Wedge Reconstruction Across n = 10, 12, 14.

Uses the exact Gram-matrix identity:
    [R_f K_e]_{b', b} = [(A^dag A)^{1/2}]_{(f, b'), (e, b)}
where A = [K_0, ..., K_{d_E - 1}] has shape (d_R, 2 * d_E), reducing Petz
eigendecomposition from O(d_R^3) to O((2 d_E)^3) with zero approximation.

Tests two scaling questions across n in {10, 12, 14} on hyperbolic AdS/MERA graphs:
  1. Does the UV magic shockwave's Page-cut Petz fidelity lift (+Delta F_e at |R| = n/2)
     persist or grow as n scales from 10 -> 12 -> 14?
  2. How does the NISQ wormhole decoding threshold p_wormhole(n) (where F_e = 0.50
     for |R| = n - 3) scale with system size n = 10 -> 12 -> 14?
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
PAULIS_NONID = [
    np.array([[0, 1], [1, 0]], dtype=np.complex128),
    np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    np.array([[1, 0], [0, -1]], dtype=np.complex128),
]


def random_clifford_2q(rng):
    c = [CLIFFORD_1Q[int(rng.integers(24))] for _ in range(4)]
    return np.kron(c[2], c[3]) @ CNOT @ np.kron(c[0], c[1])


def apply_1q(state, gate2, q, n):
    axes = [q] + [i for i in range(n) if i != q] + [n]
    inv = np.argsort(axes)
    s = np.transpose(state, axes)
    orig = s.shape
    return np.transpose((gate2 @ s.reshape(2, -1)).reshape(orig), inv)


def apply_2q(state, gate4, q1, q2, n):
    axes = [q1, q2] + [i for i in range(n) if i not in (q1, q2)] + [n]
    inv = np.argsort(axes)
    s = np.transpose(state, axes)
    orig = s.shape
    return np.transpose((gate4 @ s.reshape(4, -1)).reshape(orig), inv)


def init_bulk_isometry(n):
    state = np.zeros((2,) * n + (2,), dtype=np.complex128)
    state[(0,) * n + (0,)] = 1.0
    state[(1,) + (0,) * (n - 1) + (1,)] = 1.0
    return state


def fast_petz_fidelity(state, r_qubits, n):
    """Exact Petz entanglement fidelity via O((2 d_E)^3) Gram-matrix square root."""
    r_list = list(r_qubits)
    e_list = [i for i in range(n) if i not in r_list]
    d_r = 2 ** len(r_list)
    d_e = 2 ** len(e_list)
    # A has shape (d_r, d_e * 2)
    A = np.transpose(state, r_list + e_list + [n]).reshape(d_r, d_e * 2)
    G = A.conj().T @ A  # (2 d_e, 2 d_e) Hermitian PSD
    ev, evec = np.linalg.eigh(G)
    sqrt_ev = np.sqrt(np.maximum(ev, 0.0))
    G_sqrt = (evec * sqrt_ev) @ evec.conj().T  # (d_e*2, d_e*2)
    # Reshape to (d_e, 2, d_e, 2) and trace over logical index b
    blk = G_sqrt.reshape(d_e, 2, d_e, 2)
    tr_fe = blk[:, 0, :, 0] + blk[:, 1, :, 1]
    return float(np.sum(np.abs(tr_fe) ** 2) / 4.0)


def fast_noisy_petz_fidelity(state_ideal, noisy_states, r_qubits, n):
    """
    Exact noisy Petz fidelity F_e(R_ideal o N_noisy) using thin SVD of A_ideal = U S V^dag:
      R_stack = V U^dag  (on S > eps)  =>  R_stack A_m = V (U^dag A_m)  in O(d_R * d_E^2)!
    """
    r_list = list(r_qubits)
    e_list = [i for i in range(n) if i not in r_list]
    d_r = 2 ** len(r_list)
    d_e = 2 ** len(e_list)
    A0 = np.transpose(state_ideal, r_list + e_list + [n]).reshape(d_r, d_e * 2)
    G0 = A0.conj().T @ A0
    ev, V = np.linalg.eigh(G0)
    mask = ev > 1e-11
    inv_s = np.where(mask, 1.0 / np.sqrt(np.maximum(ev, 1e-11)), 0.0)
    # U_eff = A0 @ V @ diag(inv_s)  (d_r, 2 d_e); R_stack = V @ U_eff^dag
    U_eff = (A0 @ V) * inv_s

    total = 0.0
    for st in noisy_states:
        Am = np.transpose(st, r_list + e_list + [n]).reshape(d_r, d_e * 2)
        M = V @ (U_eff.conj().T @ Am)  # (2 d_e, 2 d_e)
        blk = M.reshape(d_e, 2, d_e, 2)
        tr_fe = blk[:, 0, :, 0] + blk[:, 1, :, 1]
        total += float(np.sum(np.abs(tr_fe) ** 2) / 4.0)
    return total / len(noisy_states)


def hyperbolic_matchings(n):
    """3 edge-disjoint perfect matchings forming a discrete hyperbolic/expander bulk on n qubits."""
    if n == 10:
        return [
            [(0, 2), (1, 3), (4, 8), (5, 6), (7, 9)],
            [(2, 5), (3, 6), (4, 7), (0, 1), (8, 9)],
            [(2, 4), (3, 7), (5, 9), (6, 8), (0, 1)],
        ]
    if n == 12:
        return [
            [(0, 2), (1, 3), (4, 8), (5, 9), (6, 10), (7, 11)],
            [(2, 6), (3, 7), (4, 10), (5, 11), (0, 1), (8, 9)],
            [(2, 4), (3, 5), (6, 8), (7, 9), (10, 11), (0, 1)],
        ]
    # n == 14: IR {0,1}, Mid {2..5}, UV {6..13}
    return [
        [(0, 2), (1, 3), (4, 8), (5, 9), (6, 10), (7, 11), (12, 13)],
        [(2, 6), (3, 7), (4, 10), (5, 11), (8, 12), (9, 13), (0, 1)],
        [(2, 4), (3, 5), (6, 8), (7, 9), (10, 12), (11, 13), (0, 1)],
    ]


def interp_p_threshold(ps, fids, target=0.50):
    for i in range(len(ps) - 1):
        if fids[i] >= target > fids[i + 1]:
            w = (fids[i] - target) / max(fids[i] - fids[i + 1], 1e-9)
            return ps[i] + w * (ps[i + 1] - ps[i])
    return float("nan")


def main():
    rng = np.random.default_rng(20261202)

    print("=== EXP 1: PAGE-CUT MAGIC LIFT SCALING PAST 10 QUBITS (n = 10, 12, 14; d = 14) ===")
    print("Bulk qubit at Deep IR q=0 | UV Magic Shockwave k_T = n injected at UV boundary | Paired Cliffords")
    print(f"{'n':>3} | {'|R|_Page':>8} | {'F_e Clif(Page)':>14} | {'F_e Shock(Page)':>15} | {'Magic Lift':>10} | {'F_e Shock(n-3)':>14}")
    for n in [10, 12, 14]:
        matchings = hyperbolic_matchings(n)
        r_page = list(range(n // 2, n))
        r_wedge = list(range(3, n))
        uv_src = (n // 2, n // 2 + 1)
        inj_layers = n // 2  # k_T = n total T-gates (constant magic per qubit)
        d = 14
        trials = 18 if n <= 12 else 10

        fc_p, fs_p, fs_w = [], [], []
        for _ in range(trials):
            gates = [[(q1, q2, random_clifford_2q(rng)) for q1, q2 in matchings[l % 3]] for l in range(d)]
            for with_shock in (False, True):
                st = init_bulk_isometry(n)
                for layer in range(d):
                    for q1, q2, g in gates[layer]:
                        st = apply_2q(st, g, q1, q2, n)
                    if with_shock and layer < inj_layers:
                        st = apply_1q(st, T_GATE, uv_src[0], n)
                        st = apply_1q(st, T_GATE, uv_src[1], n)
                fp = fast_petz_fidelity(st, r_page, n)
                if not with_shock:
                    fc_p.append(fp)
                else:
                    fs_p.append(fp)
                    fs_w.append(fast_petz_fidelity(st, r_wedge, n))

        m_fc, m_fs, m_fw = float(np.mean(fc_p)), float(np.mean(fs_p)), float(np.mean(fs_w))
        print(f"{n:>3} | {n//2:>8} | {m_fc:>14.4f} | {m_fs:>15.4f} | {(m_fs-m_fc)*100:>+9.1f}% | {m_fw:>14.4f}")

    print("\n=== EXP 2: NISQ WORMHOLE THRESHOLD p_wormhole(n) SCALING (n = 10, 12, 14; d = 12, |R| = n - 3) ===")
    p_grid = [0.0, 0.002, 0.004, 0.006, 0.010]
    print(f"{'n':>3} | {'p=0.000':>7} | {'p=0.002':>7} | {'p=0.004':>7} | {'p=0.006':>7} | {'p=0.010':>7} | {'p_wormhole':>10} | {'n * p_w':>7}")
    for n in [10, 12, 14]:
        matchings = hyperbolic_matchings(n)
        r_wedge = list(range(3, n))
        uv_src = (n // 2, n // 2 + 1)
        inj_layers = n // 2
        d = 12
        n_circ = 8 if n <= 12 else 5
        n_traj = 12 if n <= 12 else 8

        f_by_p = []
        for p_err in p_grid:
            fids = []
            for _ in range(n_circ):
                gates = [[(q1, q2, random_clifford_2q(rng)) for q1, q2 in matchings[l % 3]] for l in range(d)]
                st0 = init_bulk_isometry(n)
                for layer in range(d):
                    for q1, q2, g in gates[layer]:
                        st0 = apply_2q(st0, g, q1, q2, n)
                    if layer < inj_layers:
                        st0 = apply_1q(st0, T_GATE, uv_src[0], n)
                        st0 = apply_1q(st0, T_GATE, uv_src[1], n)
                if p_err == 0.0:
                    fids.append(fast_petz_fidelity(st0, r_wedge, n))
                else:
                    noisy_list = []
                    for _ in range(n_traj):
                        st = init_bulk_isometry(n)
                        for layer in range(d):
                            for q1, q2, g in gates[layer]:
                                st = apply_2q(st, g, q1, q2, n)
                            if layer < inj_layers:
                                st = apply_1q(st, T_GATE, uv_src[0], n)
                                st = apply_1q(st, T_GATE, uv_src[1], n)
                            for q in range(n):
                                if rng.random() < p_err:
                                    st = apply_1q(st, PAULIS_NONID[int(rng.integers(3))], q, n)
                        noisy_list.append(st)
                    fids.append(fast_noisy_petz_fidelity(st0, noisy_list, r_wedge, n))
            f_by_p.append(float(np.mean(fids)))

        pw = interp_p_threshold(p_grid, f_by_p, 0.50)
        vals_str = " | ".join(f"{v:>7.4f}" for v in f_by_p)
        print(f"{n:>3} | {vals_str} | {pw:>10.4f} | {n*pw:>7.3f}")


if __name__ == "__main__":
    main()
