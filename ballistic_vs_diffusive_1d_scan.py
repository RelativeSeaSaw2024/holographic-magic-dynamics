#!/usr/bin/env python3
"""
Ballistic vs. Diffusive Scaling Scan on Pure 1D Open Chains (n = 6, 8, 10, 12).

Isolates pure spatial magic-spreading depth d up to 3n:
  - Constant magic density per qubit: k_T = 2n T-gates injected in layers 0..1
    (identical total magic at every depth d >= 2, zero magic-count confound).
  - Pure 1D open-chain Clifford brickwork evolution up to d_max = 3n.
  - Exact Page equipartition cut: n_out = n/2, p = n/2.
  - Extracts d_50(n), d_80(n), and d_90(n) (depths where S1 - S2 reaches 50%, 80%, 90%
    of exact Haar (S1 - S2)_Haar) and fits the scaling exponent nu in d*(n) ~ A * n^nu:
      nu ~= 1.0  =>  Ballistic light-cone saturation
      nu ~= 2.0  =>  Diffusive L^2 spectral-gap mixing (1 / delta ~ n^2 / pi^2)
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


def renyi_split(state, n_half):
    dim = 2 ** n_half
    psi = state.reshape(dim, dim)
    rho = psi @ psi.conj().T
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-13]
    s1 = float(-np.sum(ev * np.log(ev)))
    s2 = float(-math.log(float(np.sum(ev ** 2))))
    return max(0.0, s1 - s2)


def haar_ref_d12(n, trials, rng):
    n_half = n // 2
    d_b = 2 ** n
    vals = []
    for _ in range(trials):
        psi = rng.normal(size=d_b) + 1j * rng.normal(size=d_b)
        psi /= np.linalg.norm(psi)
        vals.append(renyi_split(psi, n_half))
    return float(np.mean(vals))


def interp_crossing(depths, fracs, target):
    for i in range(len(depths) - 1):
        if fracs[i] < target <= fracs[i + 1]:
            w = (target - fracs[i]) / max(fracs[i + 1] - fracs[i], 1e-9)
            return depths[i] + w * (depths[i + 1] - depths[i])
    return float("nan") if fracs[-1] < target else float(depths[0])


def run_1d_scan(n, trials, rng):
    n_half = n // 2
    d_max = 3 * n
    even_pairs = [(q, q + 1) for q in range(0, n - 1, 2)]
    odd_pairs = [(q, q + 1) for q in range(1, n - 1, 2)]

    haar = haar_ref_d12(n, 80 if n <= 10 else 40, rng)
    depths = list(range(1, d_max + 1))
    accum = np.zeros(len(depths), dtype=np.float64)

    for _ in range(trials):
        state = np.zeros((2,) * n, dtype=np.complex128)
        state[(0,) * n] = 1.0
        for layer in range(d_max):
            pairs = even_pairs if (layer % 2 == 0) else odd_pairs
            for q1, q2 in pairs:
                state = apply_2q(state, random_clifford_2q(rng), q1, q2, n)
            # Inject fixed magic density k_T = 2n in layers 0 and 1 (1 T-gate per qubit per layer)
            if layer < 2:
                for q in range(n):
                    state = apply_1q(state, T_GATE, q, n)
            accum[layer] += renyi_split(state, n_half)

    means = accum / trials
    fracs = means / haar
    d50 = interp_crossing(depths, fracs, 0.50)
    d80 = interp_crossing(depths, fracs, 0.80)
    d90 = interp_crossing(depths, fracs, 0.90)
    return haar, depths, fracs, d50, d80, d90


def fit_power_law(ns, ds):
    valid = [(n, d) for n, d in zip(ns, ds) if not math.isnan(d) and d > 0]
    if len(valid) < 2:
        return float("nan"), float("nan"), float("nan")
    lx = np.log([v[0] for v in valid])
    ly = np.log([v[1] for v in valid])
    nu, b = np.polyfit(lx, ly, 1)
    y_pred = nu * lx + b
    r2 = 1.0 - float(np.sum((ly - y_pred) ** 2)) / max(float(np.sum((ly - np.mean(ly)) ** 2)), 1e-12)
    return float(nu), math.exp(float(b)), r2


def main():
    rng = np.random.default_rng(20261202)
    ns = [6, 8, 10, 12]
    d50s, d80s, d90s = [], [], []

    print("=== PURE 1D OPEN-CHAIN SCALING SCAN (Page Cut n/2 : n/2, k_T = 2n, d = 1..3n) ===")
    print(f"{'n':>3} | {'Gap delta':>9} | {'Haar d12':>8} | {'d_50':>6} | {'d_80':>6} | {'d_90':>6} | {'d_80/n':>6} | {'Frac(d=n)':>9} | {'Frac(d=2n)':>10} | {'Frac(d=3n)':>10}")

    for n in ns:
        trials = 40 if n <= 8 else (24 if n == 10 else 14)
        delta_1d = 0.5 * (1.0 - math.cos(math.pi / n))
        haar, depths, fracs, d50, d80, d90 = run_1d_scan(n, trials, rng)
        d50s.append(d50)
        d80s.append(d80)
        d90s.append(d90)
        print(
            f"{n:>3} | {delta_1d:>9.4f} | {haar:>8.4f} | {d50:>6.2f} | {d80:>6.2f} | {d90:>6.2f} | "
            f"{d80/n:>6.2f} | {fracs[n-1]*100:>8.1f}% | {fracs[2*n-1]*100:>9.1f}% | {fracs[3*n-1]*100:>9.1f}%"
        )

    print("\n=== POWER-LAW SCALING FIT: d*(n) = A * n^nu  (Ballistic nu=1 vs. Diffusive nu=2) ===")
    for lbl, arr in [("d_50(n)", d50s), ("d_80(n)", d80s), ("d_90(n)", d90s)]:
        nu, A, r2 = fit_power_law(ns, arr)
        print(f"  {lbl}:  d*(n) ~= {A:.3f} * n^{nu:.3f}   [R^2 = {r2:.4f}]")


if __name__ == "__main__":
    main()
