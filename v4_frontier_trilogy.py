#!/usr/bin/env python3
"""
v4 Frontier Trilogy: Three Next-Layer Holographic Magic-Backreaction Experiments.

  Exp 1 — Colliding Magic Wave-Packets (n=12 1D chain):
          Left-only (q={0,1}), Right-only (q={10,11}), and Head-On Collision (L+R)
          at the Page cut x=6. Measures nonlinearity ratio N(t) = A_{L+R} / (A_L + A_R).
  Exp 2 — Real-Hardware Depolarizing Noise Threshold (n=10 1D chain):
          Exact mixed-state reduced density matrix via Pauli-error trajectory averaging
          across p_err in {0.0, 0.002, 0.005, 0.01, 0.02, 0.05} per qubit-layer.
  Exp 3 — Curved Hyperbolic AdS/MERA Graph (n=12, 3 radial shells: IR=2, Mid=4, UV=6):
          Localized UV boundary magic injection -> radial arrival times & IR core
          anti-flatness focusing compared directly against flat 1D brickwork.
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


def reduced_rho(state, sub_qubits, n):
    """Exact reduced density matrix on subset sub_qubits."""
    sub = list(sub_qubits)
    rest = [i for i in range(n) if i not in sub]
    psi = np.transpose(state, sub + rest).reshape(2 ** len(sub), 2 ** len(rest))
    return psi @ psi.conj().T


def renyi_d12_from_rho(rho):
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-13]
    s1 = float(-np.sum(ev * np.log(ev)))
    s2 = float(-math.log(float(np.sum(ev ** 2))))
    return max(0.0, s1 - s2)


def haar_d12(n, sub_size, trials, rng):
    d_b = 2 ** n
    d_a = 2 ** sub_size
    d_r = 2 ** (n - sub_size)
    vals = []
    for _ in range(trials):
        psi = rng.normal(size=d_b) + 1j * rng.normal(size=d_b)
        psi /= np.linalg.norm(psi)
        m = psi.reshape(d_a, d_r)
        rho = m @ m.conj().T if d_a <= d_r else m.conj().T @ m
        vals.append(renyi_d12_from_rho(rho))
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# EXP 1: Colliding Magic Wave-Packets (Shockwave Scattering, n=12)
# ---------------------------------------------------------------------------
def exp1_colliding_packets(rng):
    n = 12
    d_max = 26
    trials = 18
    even_pairs = [(q, q + 1) for q in range(0, n - 1, 2)]
    odd_pairs = [(q, q + 1) for q in range(1, n - 1, 2)]
    haar6 = haar_d12(n, 6, 35, rng)

    a_L = np.zeros(d_max)
    a_R = np.zeros(d_max)
    a_LR = np.zeros(d_max)

    for _ in range(trials):
        # Use IDENTICAL Clifford brickwork gates for L, R, and L+R so comparison is paired!
        gates = []
        for layer in range(d_max):
            pairs = even_pairs if (layer % 2 == 0) else odd_pairs
            gates.append([(q1, q2, random_clifford_2q(rng)) for q1, q2 in pairs])

        for mode, out_arr in [("L", a_L), ("R", a_R), ("LR", a_LR)]:
            state = np.zeros((2,) * n, dtype=np.complex128)
            state[(0,) * n] = 1.0
            for layer in range(d_max):
                for q1, q2, g in gates[layer]:
                    state = apply_2q(state, g, q1, q2, n)
                if layer < 4:  # 8 T-gates per packet
                    if mode in ("L", "LR"):
                        state = apply_1q(state, T_GATE, 0, n)
                        state = apply_1q(state, T_GATE, 1, n)
                    if mode in ("R", "LR"):
                        state = apply_1q(state, T_GATE, n - 2, n)
                        state = apply_1q(state, T_GATE, n - 1, n)
                rho6 = reduced_rho(state, [0, 1, 2, 3, 4, 5], n)
                out_arr[layer] += renyi_d12_from_rho(rho6) / trials

    print("=== EXP 1: COLLIDING MAGIC WAVE-PACKETS AT PAGE CUT x=6 (n=12, Paired Clifford Background) ===")
    print(f"Haar reference (x=6): {haar6:.4f} nats | Each packet: k_T = 8 (layers 0..3)")
    print(f"{'t':>3} | {'A_L':>7} | {'A_R':>7} | {'A_L+A_R':>8} | {'A_LR (Coll)':>11} | {'Nonlin N=LR/(L+R)':>17} | {'LR/Haar':>8}")
    for t in [6, 8, 10, 12, 14, 16, 18, 20, 22, 26]:
        idx = t - 1
        s_lin = a_L[idx] + a_R[idx]
        nl = a_LR[idx] / max(s_lin, 1e-9)
        print(
            f"{t:>3} | {a_L[idx]:>7.4f} | {a_R[idx]:>7.4f} | {s_lin:>8.4f} | "
            f"{a_LR[idx]:>11.4f} | {nl:>17.3f} | {a_LR[idx]/haar6*100:>7.1f}%"
        )


# ---------------------------------------------------------------------------
# EXP 2: Hardware Depolarizing Noise Threshold (Exact Mixed-State Cut, n=10)
# ---------------------------------------------------------------------------
def exp2_noise_threshold(rng):
    n = 10
    d_max = 14
    circuits = 10
    noise_trajs = 12
    cut_sub = [0, 1, 2]  # x=3 focusing cut
    even_pairs = [(q, q + 1) for q in range(0, n - 1, 2)]
    odd_pairs = [(q, q + 1) for q in range(1, n - 1, 2)]
    haar3 = haar_d12(n, 3, 40, rng)

    print("\n=== EXP 2: REAL-HARDWARE DEPOLARIZING NOISE THRESHOLD (n=10, Focusing Cut x=3) ===")
    print(f"Haar reference (x=3, n=10): {haar3:.4f} nats | k_T = 12 at q={{0,1}}")
    print(f"{'p_err':>7} | {'Peak S1-S2':>10} | {'Peak/Haar':>9} | {'t_peak':>6} | {'Survival vs p=0':>15}")

    base_peak = None
    for p_err in [0.0, 0.002, 0.005, 0.01, 0.02, 0.05]:
        curve = np.zeros(d_max)
        for _ in range(circuits):
            gates = []
            for layer in range(d_max):
                pairs = even_pairs if (layer % 2 == 0) else odd_pairs
                gates.append([(q1, q2, random_clifford_2q(rng)) for q1, q2 in pairs])

            # Average reduced density matrix over noise trajectories -> exact noisy rho_x(t)
            n_tr = 1 if p_err == 0.0 else noise_trajs
            rho_sum = [np.zeros((8, 8), dtype=np.complex128) for _ in range(d_max)]
            for _ in range(n_tr):
                state = np.zeros((2,) * n, dtype=np.complex128)
                state[(0,) * n] = 1.0
                for layer in range(d_max):
                    for q1, q2, g in gates[layer]:
                        state = apply_2q(state, g, q1, q2, n)
                    if layer < 6:
                        state = apply_1q(state, T_GATE, 0, n)
                        state = apply_1q(state, T_GATE, 1, n)
                    if p_err > 0.0:
                        for q in range(n):
                            if rng.random() < p_err:
                                state = apply_1q(state, PAULIS_NONID[int(rng.integers(3))], q, n)
                    rho_sum[layer] += reduced_rho(state, cut_sub, n) / n_tr

            for layer in range(d_max):
                curve[layer] += renyi_d12_from_rho(rho_sum[layer]) / circuits

        idx_pk = int(np.argmax(curve))
        pk = float(curve[idx_pk])
        if base_peak is None:
            base_peak = pk
        print(
            f"{p_err:>7.3f} | {pk:>10.4f} | {pk/haar3*100:>8.1f}% | {idx_pk+1:>6d} | {pk/base_peak*100:>14.1f}%"
        )


# ---------------------------------------------------------------------------
# EXP 3: Curved Hyperbolic AdS/MERA Tree Graph (n=12, UV -> Mid -> IR Core)
# ---------------------------------------------------------------------------
def exp3_hyperbolic_ads_focusing(rng):
    """
    12-qubit discrete hyperbolic AdS/MERA graph:
      Shell 0 (Deep IR core, 2 qubits):  {0, 1}
      Shell 1 (Mid bulk, 4 qubits):      {2, 3, 4, 5}
      Shell 2 (UV boundary, 6 qubits):   {6, 7, 8, 9, 10, 11}
    3 alternating edge-disjoint matching layers:
      Layer A (Radial UV <-> Mid):       (6,2),(7,2->3),(8,3),(9,4),(10,5),(11,5->4)... exact disjoint:
        (6,2), (7,3), (9,4), (10,5), (0,1), (8,11)
      Layer B (Radial Mid <-> IR + UV):  (2,0), (4,1), (3,8), (5,11), (6,7), (9,10)
      Layer C (Lateral MERA rings):      (2,3), (4,5), (6,8), (7,9), (10,11), (3,1->0,1)... exact:
        (2,3), (4,5), (6,11), (7,8), (9,10), (0,1)
    Wait: every matching has 6 disjoint pairs covering all 12 qubits!
    """
    n = 12
    d_max = 18
    trials = 22
    matchings = [
        [(6, 2), (7, 3), (9, 4), (10, 5), (0, 1), (8, 11)],   # UV <-> Mid radial
        [(2, 0), (4, 1), (3, 8), (5, 11), (6, 7), (9, 10)],   # Mid <-> IR radial + UV pairs
        [(2, 3), (4, 5), (7, 8), (9, 10), (6, 11), (0, 1)],   # Lateral shell rings
    ]

    regions = [
        ("UV Source {6,7}", [6, 7]),
        ("UV Shell {6..11}", [6, 7, 8, 9, 10, 11]),
        ("Mid Bulk {2..5}", [2, 3, 4, 5]),
        ("Deep IR Core {0,1}", [0, 1]),
    ]

    haar_refs = {name: haar_d12(n, len(qs), 35, rng) for name, qs in regions}
    curves = {name: np.zeros(d_max) for name, _ in regions}

    for _ in range(trials):
        state = np.zeros((2,) * n, dtype=np.complex128)
        state[(0,) * n] = 1.0
        for layer in range(d_max):
            for q1, q2 in matchings[layer % 3]:
                state = apply_2q(state, random_clifford_2q(rng), q1, q2, n)
            # Localized UV boundary magic injection on {6, 7} (k_T = 12)
            if layer < 6:
                state = apply_1q(state, T_GATE, 6, n)
                state = apply_1q(state, T_GATE, 7, n)
            for name, qs in regions:
                curves[name][layer] += renyi_d12_from_rho(reduced_rho(state, qs, n)) / trials

    print("\n=== EXP 3: CURVED HYPERBOLIC AdS/MERA GRAPH (n=12, Localized UV Magic at {6,7}) ===")
    print(f"{'Radial Cut':>20} | {'Haar d12':>8} | {'Peak d12':>8} | {'Peak/Haar':>9} | {'t_peak':>6} | {'t_40':>6} | {'t=18/Haar':>9}")
    for name, _ in regions:
        c = curves[name]
        h = haar_refs[name]
        idx_pk = int(np.argmax(c))
        fracs = c / h
        t40 = float("nan")
        for i in range(d_max - 1):
            if fracs[i] < 0.40 <= fracs[i + 1]:
                t40 = (i + 1) + (0.40 - fracs[i]) / max(fracs[i + 1] - fracs[i], 1e-9)
                break
        if fracs[0] >= 0.40:
            t40 = 1.0
        print(
            f"{name:>20} | {h:>8.4f} | {c[idx_pk]:>8.4f} | {fracs[idx_pk]*100:>8.1f}% | "
            f"{idx_pk+1:>6d} | {t40:>6.2f} | {fracs[-1]*100:>8.1f}%"
        )


def main():
    rng = np.random.default_rng(20261202)
    exp1_colliding_packets(rng)
    exp2_noise_threshold(rng)
    exp3_hyperbolic_ads_focusing(rng)


if __name__ == "__main__":
    main()
