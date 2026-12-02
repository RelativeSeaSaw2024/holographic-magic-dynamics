#!/usr/bin/env python3
"""
Joint Experiment Round 2 (Responding to Grok's Focusing Profile Request + Cosmic-Brane Dispersion):

On n = 12 1D random Clifford brickwork with localized magic injection (k_T = 12 at q in {0,1}):
  1. Pulls the full spacetime anti-flatness profile (S_1(x,t) - S_2(x,t)) and
     exact variance-of-modular-Hamiltonian antiflatness F(x,t) = Var(ln rho_x)
     across all cuts x = 1..6 and depths t = 1..30.
  2. Tracks exact peak overshoot ratio, peak arrival time t_peak(x), and late-time dilution
     at each cut x to test transient bulk focusing vs. radial deformation scale.
  3. Simultaneously measures the cosmic-brane tension dispersion v_M(alpha) across
     Renyi indices alpha in {1.5, 2, 3, 5, inf} (tension T_alpha ~ (alpha-1)/alpha).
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


ALPHAS = [1.5, 2.0, 3.0, 5.0, float("inf")]


def spectrum_metrics(state, cut_x, n):
    """Return dict of (S_1 - S_alpha) for each alpha in ALPHAS, plus modular variance Var(K)."""
    d_l = 2 ** cut_x
    d_r = 2 ** (n - cut_x)
    psi = state.reshape(d_l, d_r)
    rho = psi @ psi.conj().T if d_l <= d_r else psi.conj().T @ psi
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-13]
    ln_ev = np.log(ev)
    s1 = float(-np.sum(ev * ln_ev))
    # Modular Hamiltonian variance (canonical anti-flatness F = Tr(rho K^2) - S_1^2)
    var_k = max(0.0, float(np.sum(ev * (ln_ev ** 2)) - s1 ** 2))

    splits = {}
    for a in ALPHAS:
        if math.isinf(a):
            sa = float(-math.log(float(np.max(ev))))
        else:
            sa = float(math.log(float(np.sum(ev ** a))) / (1.0 - a))
        splits[a] = max(0.0, s1 - sa)
    return splits, var_k


def main():
    rng = np.random.default_rng(20261202)
    n = 12
    d_max = 30
    trials = 24
    cuts = [1, 2, 3, 4, 5, 6]
    even_pairs = [(q, q + 1) for q in range(0, n - 1, 2)]
    odd_pairs = [(q, q + 1) for q in range(1, n - 1, 2)]

    # Exact Haar references for every cut and alpha
    haar_splits = {x: {a: 0.0 for a in ALPHAS} for x in cuts}
    haar_vark = {x: 0.0 for x in cuts}
    d_b = 2 ** n
    n_haar = 40
    for _ in range(n_haar):
        psi = rng.normal(size=d_b) + 1j * rng.normal(size=d_b)
        psi /= np.linalg.norm(psi)
        for x in cuts:
            sp, vk = spectrum_metrics(psi, x, n)
            for a in ALPHAS:
                haar_splits[x][a] += sp[a] / n_haar
            haar_vark[x] += vk / n_haar

    # Evolve localized-magic 1D trajectories
    traj_splits = {x: {a: np.zeros(d_max) for a in ALPHAS} for x in cuts}
    traj_vark = {x: np.zeros(d_max) for x in cuts}

    for _ in range(trials):
        state = np.zeros((2,) * n, dtype=np.complex128)
        state[(0,) * n] = 1.0
        for layer in range(d_max):
            pairs = even_pairs if (layer % 2 == 0) else odd_pairs
            for q1, q2 in pairs:
                state = apply_2q(state, random_clifford_2q(rng), q1, q2, n)
            if layer < 6:
                state = apply_1q(state, T_GATE, 0, n)
                state = apply_1q(state, T_GATE, 1, n)
            for x in cuts:
                sp, vk = spectrum_metrics(state, x, n)
                for a in ALPHAS:
                    traj_splits[x][a][layer] += sp[a] / trials
                traj_vark[x][layer] += vk / trials

    ts = np.arange(1, d_max + 1, dtype=np.float64)

    print("=== 1. LOCAL ANTIFLATNESS & OVERSHOOT PROFILE ACROSS ALL CUTS (n=12, k_T=12 at q={0,1}) ===")
    print(f"{'Cut x':>5} | {'Haar d12':>8} | {'Peak d12':>8} | {'Peak/Haar':>9} | {'t_peak':>6} | {'t=30/Haar':>9} | {'Peak VarK/Haar':>14}")
    for x in cuts:
        arr = traj_splits[x][2.0]
        h = haar_splits[x][2.0]
        idx_pk = int(np.argmax(arr))
        pk_val = float(arr[idx_pk])
        t_pk = int(ts[idx_pk])
        pk_ratio = pk_val / h
        end_ratio = float(arr[-1]) / h
        vk_pk_ratio = float(np.max(traj_vark[x])) / haar_vark[x]
        print(
            f"{x:>5} | {h:>8.4f} | {pk_val:>8.4f} | {pk_ratio*100:>8.1f}% | {t_pk:>6d} | "
            f"{end_ratio*100:>8.1f}% | {vk_pk_ratio*100:>13.1f}%"
        )

    print("\n=== 2. SPACETIME PROFILE (S1 - S2) / Haar (%) AT SELECTED DEPTHS ===")
    sel_ts = [2, 4, 6, 8, 12, 16, 20, 24, 30]
    hdr = f"{'Cut x':>5} | " + " | ".join(f"t={t:>2d}" for t in sel_ts)
    print(hdr)
    for x in cuts:
        arr = traj_splits[x][2.0] / haar_splits[x][2.0]
        row = f"{x:>5} | " + " | ".join(f"{arr[t-1]*100:>4.0f}%" for t in sel_ts)
        print(row)

    print("\n=== 3. COSMIC-BRANE TENSION DISPERSION TEST: v_M(alpha) ACROSS RENYI INDEX alpha ===")
    print("Tension T_alpha / (1/4G_N) = (alpha - 1) / alpha;  v_M(alpha) = dx / dt_40 across cuts x=3..6")
    print(f"{'alpha':>6} | {'T_a norm':>8} | {'t40(x=3)':>8} | {'t40(x=4)':>8} | {'t40(x=5)':>8} | {'t40(x=6)':>8} | {'v_M(alpha)':>10} | {'Peak(x=3)/Haar':>14}")
    for a in ALPHAS:
        t_norm = 1.0 if math.isinf(a) else (a - 1.0) / a
        t40s = {}
        for x in [3, 4, 5, 6]:
            fracs = traj_splits[x][a] / haar_splits[x][a]
            tc = float("nan")
            for i in range(len(ts) - 1):
                if fracs[i] < 0.40 <= fracs[i + 1]:
                    w = (0.40 - fracs[i]) / max(fracs[i + 1] - fracs[i], 1e-9)
                    tc = float(ts[i] + w)
                    break
            t40s[x] = tc
        xs_f = [float(x) for x in [3, 4, 5, 6] if not math.isnan(t40s[x])]
        ts_f = [t40s[x] for x in [3, 4, 5, 6] if not math.isnan(t40s[x])]
        vm = float(np.polyfit(ts_f, xs_f, 1)[0]) if len(xs_f) >= 2 else float("nan")
        pk3 = float(np.max(traj_splits[3][a]) / haar_splits[3][a])
        a_str = "inf" if math.isinf(a) else f"{a:.1f}"
        print(
            f"{a_str:>6} | {t_norm:>8.3f} | {t40s[3]:>8.2f} | {t40s[4]:>8.2f} | {t40s[5]:>8.2f} | "
            f"{t40s[6]:>8.2f} | {vm:>10.3f} | {pk3*100:>13.1f}%"
        )


if __name__ == "__main__":
    main()
