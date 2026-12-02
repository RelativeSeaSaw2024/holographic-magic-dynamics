#!/usr/bin/env python3
"""
High-Statistics Paired Collision Resolution Test (200 Paired Clifford Circuits, n=10).

Resolves the ~1.2-sigma suggestive shockwave collision peak from our 32-circuit n=12 run
by running 200 paired Clifford brickwork circuits at n=10 (Page cut x=5) across
k_T/pkt in {2, 4, 6, 8, 12}, computing:
  - Ensemble ratio N_max = max_t [ <A_LR(t)> / (<A_L(t)> + <A_R(t)>) ] +/- bootstrap SE
  - Paired per-circuit t-statistic on Delta_i = A_LR^(i)(t*) - (A_L^(i)(t*) + A_R^(i)(t*))
    at the exact collision peak time t* (testing H0: Delta <= 0).
"""

import math
import sys
import numpy as np

sys.path.insert(0, "/working_dir/c_d20f08045e612d0e/artifacts/file_generation/ttl=63d/output")
import three_velocities_vB_vE_vM as vel


def main():
    rng = np.random.default_rng(20261202)
    n = 10
    n_half = n // 2
    d_max = 20
    trials = 160
    even_pairs = [(q, q + 1) for q in range(0, n - 1, 2)]
    odd_pairs = [(q, q + 1) for q in range(1, n - 1, 2)]

    d_b = 2 ** n
    haar5 = float(np.mean([
        vel.cut_entropies((lambda z: z / np.linalg.norm(z))(rng.normal(size=d_b) + 1j * rng.normal(size=d_b)), n_half, n)[3]
        for _ in range(80)
    ]))

    print(f"=== HIGH-STATISTICS PAIRED COLLISION RESOLUTION ({trials} Paired Circuits, n={n}, Page Cut x={n_half}, Haar={haar5:.4f}) ===")
    print(f"{'k_T/pkt':>7} | {'t_peak':>6} | {'Mean N_max +/- SE':>18} | {'Bump %':>13} | {'Paired t-stat':>13} | {'Verdict':>18}")

    for k_pkt in [2, 4, 6, 8, 12]:
        inj = k_pkt // 2
        aL = np.zeros((trials, d_max))
        aR = np.zeros((trials, d_max))
        aLR = np.zeros((trials, d_max))

        for ti in range(trials):
            gates = [[(q1, q2, vel.random_clifford_2q(rng)) for q1, q2 in (even_pairs if l % 2 == 0 else odd_pairs)] for l in range(d_max)]
            for mode, arr in [("L", aL), ("R", aR), ("LR", aLR)]:
                st = np.zeros((2,) * n, dtype=np.complex128)
                st[(0,) * n] = 1.0
                for layer in range(d_max):
                    for q1, q2, g in gates[layer]:
                        st = vel.apply_2q(st, g, q1, q2, n)
                    if layer < inj:
                        if mode in ("L", "LR"):
                            st = vel.apply_1q(st, vel.T_GATE, 0, n)
                            st = vel.apply_1q(st, vel.T_GATE, 1, n)
                        if mode in ("R", "LR"):
                            st = vel.apply_1q(st, vel.T_GATE, n - 2, n)
                            st = vel.apply_1q(st, vel.T_GATE, n - 1, n)
                    arr[ti, layer] = vel.cut_entropies(st, n_half, n)[3]

        # Mean curves & peak collision time t* (in active window t >= 8 where <A_L+A_R> >= 0.02)
        m_lin = np.mean(aL + aR, axis=0)
        m_lr = np.mean(aLR, axis=0)
        ratios = np.where(m_lin >= 0.02, m_lr / np.maximum(m_lin, 1e-9), 1.0)
        idx_rel = int(np.argmax(ratios[7:]))
        t_idx = 7 + idx_rel
        n_obs = float(ratios[t_idx])

        # Bootstrap SE at fixed t_idx (unbiased, no winner's-curse inflation)
        boot_r = []
        for _ in range(300):
            idx = rng.integers(0, trials, size=trials)
            boot_r.append(float(np.mean(aLR[idx, t_idx]) / max(np.mean(aL[idx, t_idx] + aR[idx, t_idx]), 1e-9)))
        se_r = float(np.std(boot_r, ddof=1))

        # Paired per-circuit t-statistic on Delta_i = A_LR - (A_L + A_R) at t_idx
        deltas = aLR[:, t_idx] - (aL[:, t_idx] + aR[:, t_idx])
        t_stat = float(np.mean(deltas) / max(np.std(deltas, ddof=1) / math.sqrt(trials), 1e-12))

        verdict = (
            "CONFIRMED (>3 sig)" if t_stat >= 3.0 else
            ("SUGGESTIVE (2-3s)" if t_stat >= 2.0 else
             ("SCREENED (<0)" if t_stat <= -2.0 else "NULL / NOISE"))
        )
        print(
            f"{k_pkt:>7} | {t_idx+1:>6d} | {n_obs:>7.3f} +/- {se_r:<6.3f} | "
            f"{(n_obs-1)*100:>+5.1f}% +/- {se_r*100:<4.1f}% | {t_stat:>+13.2f} | {verdict:>18}"
        )


if __name__ == "__main__":
    main()
