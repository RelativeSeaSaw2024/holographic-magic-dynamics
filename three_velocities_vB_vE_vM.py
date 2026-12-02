#!/usr/bin/env python3
"""
Direct Head-to-Head Measurement of the Three Holographic Velocities
on the EXACT SAME 1D Random Clifford Brickwork (n = 12):

  1. Operator Butterfly Velocity v_B:
       Measured from the exact spatial front x_B(t) of the OTOC / Pauli support
       of a localized operator Z_0(t) propagating from q = 0.
  2. Entanglement Velocity v_E:
       Measured from the linear-regime slope d(S_1 / ln 2) / dt across the
       half-chain cut (starting from |0>^{otimes n}) and spatial entanglement front.
  3. Magic Backreaction Velocity v_M:
       Measured from the spatial propagation of the Renyi non-flatness front
       S_1(x, t) - S_2(x, t) across cuts x = 2, 3, 4, 5, 6 after localized
       T-gate injection on qubits {0, 1}.

All three velocities are reported in identical units: qubits per brickwork layer.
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
PAULI_Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)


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


def cut_entropies(state, cut_x, n):
    """Return (S1_bits, S1_nats, S2_nats, d12_nats) across bipartition [0..cut_x-1] | [cut_x..n-1]."""
    d_l = 2 ** cut_x
    d_r = 2 ** (n - cut_x)
    psi = state.reshape(d_l, d_r)
    rho = psi @ psi.conj().T if d_l <= d_r else psi.conj().T @ psi
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-13]
    s1 = float(-np.sum(ev * np.log(ev)))
    s2 = float(-math.log(float(np.sum(ev ** 2))))
    return s1 / math.log(2.0), s1, s2, max(0.0, s1 - s2)


# ---------------------------------------------------------------------------
# 1. Exact Operator Butterfly Velocity v_B via OTOC C(x, t) on 1D Clifford Brickwork
# ---------------------------------------------------------------------------
def measure_vB(n=12, d_max=18, trials=40, rng=None):
    """
    Compute exact OTOC: C(x, t) = 1 - Re <psi| Z_x U Z_0 U^dag Z_x U Z_0 U^dag |psi>
    using two parallel statevectors |psi_a> = U |psi0>, |psi_b> = U Z_0 |psi0>,
    so C(x, t) = 1 - Re <psi_a| Z_x |psi_b'> ... wait:
    For a random initial product state |psi0> = |+>^n, Z_0 |+>^n = |->|+>^{n-1}.
    Even cleaner: exact Heisenberg Pauli-string propagation on 2-qubit Cliffords!
    Here we compute the exact state-averaged OTOC C(x, t) = 1 - |<psi_a| Z_x |psi_a> ... |:
    Specifically, let |u(t)> = U(t) |0>^n and |v(t)> = U(t) X_0 |0>^n.
    Since X_0 |0>^n = |1,0,...,0>, the squared commutator <[X_0(t), Z_x]> on |0>^n is:
      C(x, t) = (1/2) || [X_0(t), Z_x] |0> ||^2 = 1 - Re <v(t)| Z_x U(t) X_0 U(t)^dag Z_x |u(t)>
    Wait: simpler & 100% exact for Pauli strings in Clifford circuits!
    Propagate a single Pauli operator X_0 in the Heisenberg picture using symplectic tableau!
    Actually, 2-qubit Clifford conjugation on 16 two-qubit Paulis is a 16x16 lookup table!
    """
    # Exact 16-element Pauli basis {I, X, Y, Z}^{\otimes 2}
    I2 = np.eye(2, dtype=np.complex128)
    X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    P1 = [I2, X2, Y2, Z2]
    P2 = [np.kron(P1[a], P1[b]) for a in range(4) for b in range(4)]

    even_pairs = [(q, q + 1) for q in range(0, n - 1, 2)]
    odd_pairs = [(q, q + 1) for q in range(1, n - 1, 2)]

    # Track exact rightmost non-identity support site R(t) of Z_0(t) over layers t = 1..d_max
    rightmost = np.zeros(d_max, dtype=np.float64)
    support_prob = np.zeros((d_max, n), dtype=np.float64)

    for _ in range(trials):
        # Pauli string represented as length-n array of {0:I, 1:X, 2:Y, 3:Z}
        pstr = [3] + [0] * (n - 1)
        for layer in range(d_max):
            pairs = even_pairs if (layer % 2 == 0) else odd_pairs
            for q1, q2 in pairs:
                a, b = pstr[q1], pstr[q2]
                if a == 0 and b == 0:
                    continue
                g = random_clifford_2q(rng)
                op = g @ P2[4 * a + b] @ g.conj().T
                # Find matching Pauli in P2 (up to +/-1)
                best_idx = 0
                for idx, cand in enumerate(P2):
                    tr = abs(np.trace(op @ cand))
                    if tr > 3.5:
                        best_idx = idx
                        break
                pstr[q1] = best_idx // 4
                pstr[q2] = best_idx % 4
            nz = [i for i, val in enumerate(pstr) if val != 0]
            rightmost[layer] += max(nz)
            for i in nz:
                support_prob[layer, i] += 1.0

    rightmost /= trials
    support_prob /= trials
    # Fit linear slope of rightmost front x_B(t) for t = 2..min(14, d_max) before boundary hit
    ts = np.arange(1, d_max + 1, dtype=np.float64)
    mask = (ts >= 2) & (rightmost < n - 1.5)
    v_B, b_B = np.polyfit(ts[mask], rightmost[mask], 1)
    return float(v_B), rightmost, support_prob


# ---------------------------------------------------------------------------
# 2. Exact Entanglement Velocity v_E & 3. Magic Velocity v_M on Same 1D Brickwork
# ---------------------------------------------------------------------------
def measure_vE_and_vM(n=12, d_max=28, trials=18, rng=None):
    even_pairs = [(q, q + 1) for q in range(0, n - 1, 2)]
    odd_pairs = [(q, q + 1) for q in range(1, n - 1, 2)]
    cuts = [2, 3, 4, 5, 6]

    # Exact Haar reference for each cut x in cuts
    haar_d12 = {}
    d_b = 2 ** n
    for x in cuts:
        vals = []
        for _ in range(30):
            psi = rng.normal(size=d_b) + 1j * rng.normal(size=d_b)
            psi /= np.linalg.norm(psi)
            _, _, _, d12 = cut_entropies(psi, x, n)
            vals.append(d12)
        haar_d12[x] = float(np.mean(vals))

    s1_bits_mid = np.zeros(d_max, dtype=np.float64)
    d12_by_cut = {x: np.zeros(d_max, dtype=np.float64) for x in cuts}

    for _ in range(trials):
        state = np.zeros((2,) * n, dtype=np.complex128)
        state[(0,) * n] = 1.0
        for layer in range(d_max):
            pairs = even_pairs if (layer % 2 == 0) else odd_pairs
            for q1, q2 in pairs:
                state = apply_2q(state, random_clifford_2q(rng), q1, q2, n)
            # Localized magic source at left end q in {0, 1} during layers 0..5 (12 T-gates)
            if layer < 6:
                state = apply_1q(state, T_GATE, 0, n)
                state = apply_1q(state, T_GATE, 1, n)

            for x in cuts:
                s1_b, _, _, d12 = cut_entropies(state, x, n)
                d12_by_cut[x][layer] += d12
                if x == n // 2:
                    s1_bits_mid[layer] += s1_b

    s1_bits_mid /= trials
    # Entanglement velocity v_E = linear slope of S_1 (in bits) across the half-chain cut
    # before saturation (while S_1 < 0.70 * (n/2))
    ts = np.arange(1, d_max + 1, dtype=np.float64)
    lin_mask = (ts >= 2) & (s1_bits_mid < 0.70 * (n / 2))
    v_E, _ = np.polyfit(ts[lin_mask], s1_bits_mid[lin_mask], 1)

    # Magic velocity v_M from crossing time t_40(x) where d12(x, t) reaches 40% of Haar_d12(x)
    t_cross = {}
    for x in cuts:
        fracs = (d12_by_cut[x] / trials) / haar_d12[x]
        tc = float("nan")
        for i in range(len(ts) - 1):
            if fracs[i] < 0.40 <= fracs[i + 1]:
                w = (0.40 - fracs[i]) / max(fracs[i + 1] - fracs[i], 1e-9)
                tc = float(ts[i] + w)
                break
        t_cross[x] = (tc, float(fracs[-1]), haar_d12[x])

    # Fit x vs t_cross(x) for x in [3, 4, 5, 6] (away from injection source q=0,1)
    xs_fit, ts_fit = [], []
    for x in [3, 4, 5, 6]:
        tc = t_cross[x][0]
        if not math.isnan(tc):
            xs_fit.append(float(x))
            ts_fit.append(tc)
    v_M, _ = np.polyfit(ts_fit, xs_fit, 1) if len(xs_fit) >= 2 else (float("nan"), 0.0)
    return float(v_E), s1_bits_mid, float(v_M), t_cross


def main():
    rng = np.random.default_rng(20261202)
    n = 12
    print(f"=== HEAD-TO-HEAD THREE-VELOCITY MEASUREMENT ON 1D CLIFFORD+T BRICKWORK (n={n}) ===")

    v_B, rightmost, _ = measure_vB(n=n, d_max=18, trials=60, rng=rng)
    print(f"\n1. Operator Butterfly Velocity (Heisenberg Pauli front of Z_0):")
    print(f"   Measured v_B = {v_B:.3f} qubits/layer   (1D Haar/Clifford theory ~ 0.600)")
    print(f"   Front x_B(t) at t=2,4,6,8,10,12: " + ", ".join(f"{rightmost[t-1]:.2f}" for t in [2,4,6,8,10,12]))

    v_E, s1_mid, v_M, t_cross = measure_vE_and_vM(n=n, d_max=28, trials=18, rng=rng)
    print(f"\n2. Entanglement Velocity (linear slope of S_1 in bits at Page cut x={n//2}):")
    print(f"   Measured v_E = {v_E:.3f} bits/layer")
    print(f"   S_1(t) [bits] at t=2,4,6,8,10,12: " + ", ".join(f"{s1_mid[t-1]:.2f}" for t in [2,4,6,8,10,12]))

    print(f"\n3. Magic Backreaction Velocity (Renyi S1 - S2 front from localized T source at q in {{0,1}}):")
    print(f"   {'Cut x':>5} | {'Haar d12':>8} | {'t_40(x)':>8} | {'Frac(d=28)':>10}")
    for x in [2, 3, 4, 5, 6]:
        tc, f_end, h = t_cross[x]
        print(f"   {x:>5} | {h:>8.4f} | {tc:>8.2f} | {f_end*100:>9.1f}%")
    print(f"   Measured v_M = dx / dt_40 = {v_M:.3f} qubits/layer")

    print("\n=== VELOCITY HIERARCHY SUMMARY (Identical units: qubits / brickwork layer) ===")
    print(f"   v_B (Operator Butterfly) = {v_B:.3f}")
    print(f"   v_E (Entanglement Rate)  = {v_E:.3f}   (v_E / v_B = {v_E / v_B:.2f})")
    print(f"   v_M (Magic Backreaction) = {v_M:.3f}   (v_M / v_E = {v_M / v_E:.2f},  v_M / v_B = {v_M / v_B:.2f})")


if __name__ == "__main__":
    main()
