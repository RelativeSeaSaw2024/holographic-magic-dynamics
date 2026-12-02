#!/usr/bin/env python3
"""
v5 Dynamic Entanglement-Wedge Reconstruction (Earning Wormhole Co-Authorship):

On a 10-qubit discrete hyperbolic AdS/MERA graph:
  - Deep IR Core:  {0, 1}  (logical bulk qubit encoded at q = 0)
  - Mid Bulk:      {2, 3, 4}
  - UV Boundary:   {5, 6, 7, 8, 9}

Exp 1 — Dynamic Petz Reconstruction Through a Passing UV Magic Shockwave:
  Paired identical Clifford backgrounds comparing:
    (a) Pure Clifford bulk (k_T = 0, flat spectrum, zero shockwave)
    (b) UV Magic Shockwave (k_T = 12 injected on UV qubits {5, 6} in layers 0..5)
  Tracks exact Petz entanglement fidelity F_e(t) from the boundary wedge
  R = {3,4,5,6,7,8,9} (|R|=7, |E|=3) and Page-cut UV shell R_UV = {5..9} (|R|=5)
  plus post-selected decoding distortion kappa(t) and complexity 1/sigma_min(t).

Exp 2 — NISQ Hardware Wormhole Decoding Threshold (p_err in [0, 0.05]):
  Applies the noiseless-calibrated Petz decoder R_Petz to the noisy hyperbolic
  channel N_{p_err} at depth d = 12 to find the exact depolarizing error threshold
  p_wormhole where bulk reconstruction stays above the classical limit F_e > 0.50.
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


def matrix_inv_sqrt(mat, eps=1e-11):
    ev, evec = np.linalg.eigh(mat)
    inv_s = np.where(ev > eps, 1.0 / np.sqrt(np.maximum(ev, eps)), 0.0)
    return (evec * inv_s) @ evec.conj().T


def petz_metrics(state, r_qubits, n):
    """
    Given state tensor of shape (2,)*n + (2,) encoding logical qubit |0>, |1> -> V|0>, V|1>,
    compute:
      - Exact Petz recovery entanglement fidelity F_e from subsystem R (tracing out E)
      - Petz Kraus operators R_ops for noisy-channel evaluation
      - Post-selected decoding complexity 1/sigma_min and distortion kappa (post-selecting E onto |0>)
    """
    r_list = list(r_qubits)
    e_list = [i for i in range(n) if i not in r_list]
    d_r = 2 ** len(r_list)
    d_e = 2 ** len(e_list)
    d_b = 2

    # Reshape to (d_e, d_r, d_b) -> Kraus operators K_e: C^2 -> C^{d_r}
    K = np.transpose(state, e_list + r_list + [n]).reshape(d_e, d_r, d_b)

    # N(I/2) = (1/2) sum_e K_e K_e^dag
    n_sigma = np.einsum("eab,ecb->ac", K, K.conj()) / d_b
    n_sigma_inv_sqrt = matrix_inv_sqrt(n_sigma)

    # Petz Kraus operators: R_e = (1/sqrt(2)) K_e^dag N(sigma)^{-1/2}  -> shape (d_e, d_b, d_r)
    R = np.einsum("eab,bc->eac", K.conj().transpose(0, 2, 1), n_sigma_inv_sqrt) / math.sqrt(d_b)

    # Entanglement fidelity F_e = (1/4) sum_{f, e} |Tr(R_f K_e)|^2
    traces = np.einsum("fab,eba->fe", R, K)
    f_ent = float(np.sum(np.abs(traces) ** 2) / (d_b ** 2))

    # Post-selected map M = K[0] (E post-selected onto |0>^{|E|})
    sv = np.linalg.svd(K[0], compute_uv=False)
    s_min, s_max = float(sv[-1]), float(sv[0])
    valid = s_min > 1e-10
    amp = 1.0 / s_min if valid else float("nan")
    kappa = s_max / s_min if valid else float("nan")
    return f_ent, amp, kappa, valid, R


def noisy_petz_fidelity(R_ideal, noisy_K_list):
    """
    Evaluate exact entanglement fidelity F_e(R_ideal o N_noisy) where N_noisy is the
    average over M noise-trajectory isometries (each with Kraus operators K^{(m)}).
    F_e = (1 / (M * d_b^2)) sum_m sum_{f, e} |Tr(R_f K_e^{(m)})|^2.
    """
    d_b = 2
    total = 0.0
    for K_m in noisy_K_list:
        traces = np.einsum("fab,eba->fe", R_ideal, K_m)
        total += float(np.sum(np.abs(traces) ** 2) / (d_b ** 2))
    return total / len(noisy_K_list)


def init_bulk_isometry(n):
    state = np.zeros((2,) * n + (2,), dtype=np.complex128)
    state[(0,) * n + (0,)] = 1.0
    state[(1,) + (0,) * (n - 1) + (1,)] = 1.0
    return state


def main():
    rng = np.random.default_rng(20261202)
    n = 10
    # 10-qubit discrete hyperbolic AdS/MERA graph (5 disjoint pairs per layer covering all 10 qubits):
    #   IR Core:  {0, 1}
    #   Mid Bulk: {2, 3, 4}
    #   UV Shell: {5, 6, 7, 8, 9}
    matchings = [
        [(0, 2), (1, 3), (4, 8), (5, 6), (7, 9)],  # IR <-> Mid + UV pairs
        [(2, 5), (3, 6), (4, 7), (0, 1), (8, 9)],  # Mid <-> UV radial + IR core
        [(2, 3), (3, 4)]  # replace with 5 disjoint pairs below
    ]
    matchings[2] = [(2, 4), (3, 7), (5, 9), (6, 8), (0, 1)]  # Lateral MERA + cross-radial

    r_wedge = [3, 4, 5, 6, 7, 8, 9]  # |R| = 7, |E| = 3 (inside entanglement wedge)
    r_page = [5, 6, 7, 8, 9]         # |R| = 5, |E| = 5 (UV shell Page cut)

    # -----------------------------------------------------------------------
    # EXP 1: Dynamic Petz Reconstruction Through a Passing UV Magic Shockwave
    # -----------------------------------------------------------------------
    d_max = 14
    trials = 24
    f_clif_w = np.zeros(d_max)
    f_shk_w = np.zeros(d_max)
    f_clif_p = np.zeros(d_max)
    f_shk_p = np.zeros(d_max)
    k_clif = [[] for _ in range(d_max)]
    k_shk = [[] for _ in range(d_max)]
    v_clif = np.zeros(d_max)
    v_shk = np.zeros(d_max)

    for _ in range(trials):
        gates = [[(q1, q2, random_clifford_2q(rng)) for q1, q2 in matchings[l % 3]] for l in range(d_max)]
        for with_shock in (False, True):
            state = init_bulk_isometry(n)
            for layer in range(d_max):
                for q1, q2, g in gates[layer]:
                    state = apply_2q(state, g, q1, q2, n)
                if with_shock and layer < 6:
                    state = apply_1q(state, T_GATE, 5, n)
                    state = apply_1q(state, T_GATE, 6, n)

                fw, amp, kap, val, _ = petz_metrics(state, r_wedge, n)
                fp, _, _, _, _ = petz_metrics(state, r_page, n)
                if not with_shock:
                    f_clif_w[layer] += fw / trials
                    f_clif_p[layer] += fp / trials
                    if val:
                        v_clif[layer] += 1
                        k_clif[layer].append(kap)
                else:
                    f_shk_w[layer] += fw / trials
                    f_shk_p[layer] += fp / trials
                    if val:
                        v_shk[layer] += 1
                        k_shk[layer].append(kap)

    print("=== EXP 1: DYNAMIC PETZ RECONSTRUCTION THROUGH A PASSING UV MAGIC SHOCKWAVE (Hyperbolic n=10) ===")
    print("Bulk qubit encoded at Deep IR q=0 | Wedge R={3..9} (|R|=7) | UV Page Cut R_UV={5..9} (|R|=5)")
    print(f"{'t':>2} | {'F_e Clif(7)':>11} | {'F_e Shk(7)':>10} | {'Delta F(7)':>10} | {'F_e Clif(5)':>11} | {'F_e Shk(5)':>10} | {'Kappa Shk':>9} | {'Valid(C/S)':>10}")
    for t in [1, 2, 3, 4, 5, 6, 8, 10, 12, 14]:
        i = t - 1
        ks = float(np.mean(k_shk[i])) if k_shk[i] else float("nan")
        vc = f"{int(v_clif[i])}/{int(v_shk[i])}"
        print(
            f"{t:>2} | {f_clif_w[i]:>11.4f} | {f_shk_w[i]:>10.4f} | {f_shk_w[i]-f_clif_w[i]:>+10.4f} | "
            f"{f_clif_p[i]:>11.4f} | {f_shk_p[i]:>10.4f} | {ks:>9.3f} | {vc:>10}"
        )

    # -----------------------------------------------------------------------
    # EXP 2: NISQ Hardware Wormhole Decoding Threshold (p_err sweep at d=12)
    # -----------------------------------------------------------------------
    print("\n=== EXP 2: NISQ HARDWARE WORMHOLE DECODING THRESHOLD (Hyperbolic n=10, d=12, |R|=7) ===")
    print(f"{'p_err':>7} | {'Gate Fid':>8} | {'Petz F_e (Noisy)':>16} | {'Above Classical (>0.50)?':>24}")
    d_dec = 12
    n_circ = 12
    n_traj = 16
    e_list = [i for i in range(n) if i not in r_wedge]
    d_r, d_e = 2 ** len(r_wedge), 2 ** len(e_list)

    for p_err in [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]:
        fids = []
        for _ in range(n_circ):
            gates = [[(q1, q2, random_clifford_2q(rng)) for q1, q2 in matchings[l % 3]] for l in range(d_dec)]
            # Build ideal noiseless circuit & Petz decoder
            st_id = init_bulk_isometry(n)
            for layer in range(d_dec):
                for q1, q2, g in gates[layer]:
                    st_id = apply_2q(st_id, g, q1, q2, n)
                if layer < 6:
                    st_id = apply_1q(st_id, T_GATE, 5, n)
                    st_id = apply_1q(st_id, T_GATE, 6, n)
            f0, _, _, _, R_ideal = petz_metrics(st_id, r_wedge, n)

            if p_err == 0.0:
                fids.append(f0)
            else:
                noisy_Ks = []
                for _ in range(n_traj):
                    st = init_bulk_isometry(n)
                    for layer in range(d_dec):
                        for q1, q2, g in gates[layer]:
                            st = apply_2q(st, g, q1, q2, n)
                        if layer < 6:
                            st = apply_1q(st, T_GATE, 5, n)
                            st = apply_1q(st, T_GATE, 6, n)
                        for q in range(n):
                            if rng.random() < p_err:
                                st = apply_1q(st, PAULIS_NONID[int(rng.integers(3))], q, n)
                    K_m = np.transpose(st, e_list + r_wedge + [n]).reshape(d_e, d_r, 2)
                    noisy_Ks.append(K_m)
                fids.append(noisy_petz_fidelity(R_ideal, noisy_Ks))

        mean_f = float(np.mean(fids))
        status = "YES (Quantum Wormhole)" if mean_f > 0.50 else "NO (Classical Limit)"
        print(f"{p_err:>7.3f} | {(1-p_err)*100:>7.2f}% | {mean_f:>16.4f} | {status:>24}")


if __name__ == "__main__":
    main()
