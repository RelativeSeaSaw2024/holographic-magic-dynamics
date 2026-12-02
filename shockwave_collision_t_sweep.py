#!/usr/bin/env python3
"""
Controlled T-Count Shockwave Collision Sweep (Testing Grok's E_L * E_R -> Ceiling Crossover).

Fixed n = 12 1D open chain, paired Clifford brickwork background (32 trials per k_T),
Page cut x = 6. Sweeps packet magic k_T_per_pkt in {2, 4, 6, 8, 12, 16} injected at
opposite ends q in {0,1} and q in {10,11}.

Measures at each k_T_per_pkt:
  - Peak super-additive nonlinearity N_max = max_t [ A_{L+R}(t) / (A_L(t) + A_R(t)) ]
    (restricted to active collision window where A_L + A_R >= 0.015 nats so tiny-denominator noise is excluded)
  - Time of peak super-additivity t_max
  - Onset time of post-collision screening t_screen (first t > t_max where N(t) < 0.98)
  - Late-time screening ratio N(t=26) and peak collision fraction A_{L+R} / Haar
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


def renyi_d12_page(state, n):
    dim = 2 ** (n // 2)
    psi = state.reshape(dim, dim)
    rho = psi @ psi.conj().T
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-13]
    s1 = float(-np.sum(ev * np.log(ev)))
    s2 = float(-math.log(float(np.sum(ev ** 2))))
    return max(0.0, s1 - s2)


def main():
    rng = np.random.default_rng(20261202)
    n = 12
    d_max = 26
    trials = 24
    even_pairs = [(q, q + 1) for q in range(0, n - 1, 2)]
    odd_pairs = [(q, q + 1) for q in range(1, n - 1, 2)]

    # Exact Haar reference at x=6
    d_b = 2 ** n
    haar6 = float(np.mean([
        renyi_d12_page((lambda z: z / np.linalg.norm(z))(rng.normal(size=d_b) + 1j * rng.normal(size=d_b)), n)
        for _ in range(40)
    ]))

    print(f"=== CONTROLLED T-COUNT SHOCKWAVE COLLISION SWEEP (n={n}, Page Cut x=6, Haar={haar6:.4f}) ===")
    print(f"{'k_T/pkt':>7} | {'InjLayers':>9} | {'Peak N_max':>10} | {'Bump %':>8} | {'t_peak':>6} | {'t_screen':>8} | {'N(t=26)':>8} | {'Max LR/Haar':>11}")

    for k_pkt in [2, 4, 6, 8, 12, 16]:
        inj_layers = k_pkt // 2  # 2 T-gates per layer per packet
        a_L = np.zeros(d_max)
        a_R = np.zeros(d_max)
        a_LR = np.zeros(d_max)

        for _ in range(trials):
            gates = [[(q1, q2, random_clifford_2q(rng)) for q1, q2 in (even_pairs if l % 2 == 0 else odd_pairs)] for l in range(d_max)]
            for mode, out_arr in [("L", a_L), ("R", a_R), ("LR", a_LR)]:
                state = np.zeros((2,) * n, dtype=np.complex128)
                state[(0,) * n] = 1.0
                for layer in range(d_max):
                    for q1, q2, g in gates[layer]:
                        state = apply_2q(state, g, q1, q2, n)
                    if layer < inj_layers:
                        if mode in ("L", "LR"):
                            state = apply_1q(state, T_GATE, 0, n)
                            state = apply_1q(state, T_GATE, 1, n)
                        if mode in ("R", "LR"):
                            state = apply_1q(state, T_GATE, n - 2, n)
                            state = apply_1q(state, T_GATE, n - 1, n)
                    out_arr[layer] += renyi_d12_page(state, n) / trials

        s_lin = a_L + a_R
        ratios = np.where(s_lin >= 0.015, a_LR / np.maximum(s_lin, 1e-9), 1.0)
        # Find max super-additivity in t >= 10
        sub_ratios = ratios[9:]
        idx_rel = int(np.argmax(sub_ratios))
        t_pk = 10 + idx_rel
        n_max = float(sub_ratios[idx_rel])
        bump = (n_max - 1.0) * 100.0

        # First screening time after peak where N(t) < 0.98
        t_scr = None
        for t in range(t_pk, d_max):
            if s_lin[t] >= 0.015 and ratios[t] < 0.98:
                t_scr = t + 1
                break
        t_scr_str = f"{t_scr}" if t_scr is not None else ">26"
        n_end = float(a_LR[-1] / max(s_lin[-1], 1e-9))
        max_frac = float(np.max(a_LR) / haar6 * 100.0)

        print(
            f"{k_pkt:>7} | {inj_layers:>9} | {n_max:>10.3f} | {bump:>+7.1f}% | {t_pk:>6d} | "
            f"{t_scr_str:>8} | {n_end:>8.3f} | {max_frac:>10.1f}%"
        )


if __name__ == "__main__":
    main()
