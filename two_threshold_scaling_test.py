#!/usr/bin/env python3
"""
Falsifiable Scaling Test: Decoupling Bulge Excess (p) from Total Bulge Size (n_bulge).

Tests the Two-Threshold Conjecture:
  Sweep A (Fixed p = 3, varying n_bulge in {6, 8, 10}):
      Does 4-design spectral non-flatness convergence k_50^(grav) grow with n_bulge
      while post-selection amplitude 1/sigma_min stays pinned at ~2^(p/2)?
  Sweep B (Fixed n_bulge = 9, varying p in {2, 4, 6}):
      Does 1/sigma_min scale as 2^(p/2) while k_50^(grav) stays nearly invariant
      (or depends only weakly on p) at fixed n_bulge?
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


def haar_unitary(dim, rng):
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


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


def measure_config(n_bulge, n_out, depth, k_t, mode, trials, rng):
    p = n_bulge - n_out
    d_out = 2 ** n_out
    d_p = 2 ** p
    d_app = 2

    d12s, amps, kappas = [], [], []
    valid = 0

    for _ in range(trials):
        if mode == "haar_global":
            # Exact Haar-random isometry on 2^n_bulge for fast exact reference
            d_b = 2 ** n_bulge
            z = rng.normal(size=(d_b, d_app)) + 1j * rng.normal(size=(d_b, d_app))
            q, r = np.linalg.qr(z)
            diag = np.diag(r)
            V = q * (diag / np.abs(diag))
            psi0 = V[:, 0].reshape(d_out, d_p)
            M = V.reshape(d_out, d_p, d_app)[:, 0, :]
        else:
            state = np.zeros((2,) * n_bulge + (d_app,), dtype=np.complex128)
            state[(0,) * n_bulge + (0,)] = 1.0
            state[(1,) + (0,) * (n_bulge - 1) + (1,)] = 1.0

            t_slots = set()
            if k_t > 0:
                all_slots = [(l, q) for l in range(depth) for q in range(n_bulge)]
                chosen = rng.choice(len(all_slots), size=min(k_t, len(all_slots)), replace=False)
                for idx in chosen:
                    t_slots.add(all_slots[int(idx)])

            for layer in range(depth):
                perm = rng.permutation(n_bulge)
                for i in range(n_bulge // 2):
                    q1, q2 = int(perm[2 * i]), int(perm[2 * i + 1])
                    state = apply_2q(state, random_clifford_2q(rng), q1, q2, n_bulge)
                for q in range(n_bulge):
                    if (layer, q) in t_slots:
                        state = apply_1q(state, T_GATE, q, n_bulge)

            psi0 = state[..., 0].reshape(d_out, d_p)
            slc = (slice(None),) * n_out + (0,) * p + (slice(None),)
            M = state[slc].reshape(d_out, d_app)

        # Compute exact S1 - S2 on smaller subsystem for speed
        if d_out <= d_p:
            rho = psi0 @ psi0.conj().T
        else:
            rho = psi0.conj().T @ psi0
        ev = np.linalg.eigvalsh(rho)
        ev = ev[ev > 1e-13]
        s1 = float(-np.sum(ev * np.log(ev)))
        s2 = float(-math.log(float(np.sum(ev ** 2))))
        d12s.append(max(0.0, s1 - s2))

        sv = np.linalg.svd(M, compute_uv=False)
        s_min, s_max = float(sv[-1]), float(sv[0])
        if s_min > 1e-10:
            valid += 1
            amps.append(1.0 / s_min)
            kappas.append(s_max / s_min)

    return {
        "d12": float(np.mean(d12s)),
        "amp": float(np.mean(amps)) if amps else float("inf"),
        "kappa": float(np.mean(kappas)) if kappas else float("inf"),
        "valid": valid / trials,
    }


def interpolate_k50(t_vals, ratios):
    for i in range(len(t_vals) - 1):
        if ratios[i] < 0.5 <= ratios[i + 1]:
            frac = (0.5 - ratios[i]) / max(ratios[i + 1] - ratios[i], 1e-9)
            return t_vals[i] + frac * (t_vals[i + 1] - t_vals[i])
    return float("nan") if ratios[-1] < 0.5 else float(t_vals[0])


def run_sweep(title, configs, t_vals, depth, rng):
    print(f"\n=== {title} (Expander depth d={depth}) ===")
    print(f"{'Config (n,out,p)':>16} | {'Haar d12':>8} | {'k=0 Amp':>7} | {'2^(p/2)':>7} | {'k_50(S1-S2)':>11} | {'k_T^hard=1.26p':>14} | {'Ratio d12(k=16)':>15}")
    for n_bulge, n_out, p in configs:
        trials = 24 if n_bulge <= 8 else (16 if n_bulge == 9 else 12)
        haar = measure_config(n_bulge, n_out, depth, 0, "haar_global", 25, rng)
        ratios = []
        amp_k0 = 0.0
        r16 = 0.0
        for k_t in t_vals:
            res = measure_config(n_bulge, n_out, depth, k_t, "clifford", trials, rng)
            ratio = res["d12"] / max(haar["d12"], 1e-9)
            ratios.append(ratio)
            if k_t == 0:
                amp_k0 = res["amp"]
            if k_t == 16:
                r16 = ratio
        k50 = interpolate_k50(t_vals, ratios)
        k_hard = 1.26 * p
        cfg_str = f"({n_bulge},{n_out},{p})"
        print(
            f"{cfg_str:>16} | {haar['d12']:>8.4f} | {amp_k0:>7.2f} | {2**(p/2):>7.2f} | "
            f"{k50:>11.2f} | {k_hard:>14.2f} | {r16*100:>14.1f}%"
        )


def main():
    rng = np.random.default_rng(20261201)
    t_vals = [0, 2, 4, 8, 12, 16, 24, 32]
    depth = 8

    # Sweep A: Fix p = 3, vary n_bulge = 6, 8, 10
    run_sweep(
        "SWEEP A: FIXED BULGE EXCESS p = 3, VARYING TOTAL BULGE n_bulge",
        [(6, 3, 3), (8, 5, 3), (10, 7, 3)],
        t_vals, depth, rng
    )

    # Sweep B: Fix n_bulge = 9, vary p = 2, 4, 6
    run_sweep(
        "SWEEP B: FIXED TOTAL BULGE n_bulge = 9, VARYING BULGE EXCESS p",
        [(9, 7, 2), (9, 5, 4), (9, 3, 6)],
        t_vals, depth, rng
    )


if __name__ == "__main__":
    main()
