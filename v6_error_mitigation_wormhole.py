#!/usr/bin/env python3
"""
Track 1 (Public Physics): Beating the 0.6/(n*d) NISQ Wormhole Noise Wall.

Compares three decoders on the 12-qubit hyperbolic AdS/MERA graph (d=12, |R|=9, |E|=3):
  1. Unmitigated Petz (v5 baseline)
  2. Exponential Zero-Noise Extrapolation (ZNE via 2x noise-folding: F(p)^2 / F(2p))
  3. Lightweight Bulk Error-Detection Flag (rejecting trajectories with a detected
     Pauli error on the 2 deep-IR core qubits {0,1} via syndrome flag)
"""

import math
import numpy as np
import sys

sys.path.insert(0, "/working_dir/c_d20f08045e612d0e/artifacts/file_generation/ttl=63d/output")
import v5_scale_past_10_qubits as v5


def eval_noisy_batch(gates, matchings, st0, r_wedge, n, d, inj_layers, uv_src, p_err, n_traj, rng):
    """Run n_traj noisy evolutions, returning (F_raw, F_flag_postselected, flag_keep_rate)."""
    if p_err == 0.0:
        f0 = v5.fast_petz_fidelity(st0, r_wedge, n)
        return f0, f0, 1.0

    all_states = []
    clean_ir_states = []
    for _ in range(n_traj):
        st = v5.init_bulk_isometry(n)
        ir_fault = False
        for layer in range(d):
            for q1, q2, g in gates[layer]:
                st = v5.apply_2q(st, g, q1, q2, n)
            if layer < inj_layers:
                st = v5.apply_1q(st, v5.T_GATE, uv_src[0], n)
                st = v5.apply_1q(st, v5.T_GATE, uv_src[1], n)
            for q in range(n):
                if rng.random() < p_err:
                    st = v5.apply_1q(st, v5.PAULIS_NONID[int(rng.integers(3))], q, n)
                    if q in (0, 1, 2):  # Syndrome flag monitors the 3-qubit IR/inner-bulk throat
                        ir_fault = True
        all_states.append(st)
        if not ir_fault:
            clean_ir_states.append(st)

    f_raw = v5.fast_noisy_petz_fidelity(st0, all_states, r_wedge, n)
    keep_rate = len(clean_ir_states) / n_traj
    f_flag = (
        v5.fast_noisy_petz_fidelity(st0, clean_ir_states, r_wedge, n)
        if clean_ir_states
        else f_raw
    )
    return f_raw, f_flag, keep_rate


def main():
    rng = np.random.default_rng(20261202)
    n = 12
    d = 12
    matchings = v5.hyperbolic_matchings(n)
    r_wedge = list(range(3, n))
    uv_src = (n // 2, n // 2 + 1)
    inj_layers = n // 2

    p_grid = [0.0, 0.002, 0.004, 0.006, 0.008, 0.010, 0.015]
    n_circ = 6
    n_traj = 16

    f_raw_arr, f_zne_lin_arr, f_zne_exp_arr, f_flag_arr, keep_arr = [], [], [], [], []

    print("=== TRACK 1: BEATING THE 0.6/(n*d) NISQ WORMHOLE WALL (Hyperbolic n=12, d=12, |R|=9) ===")
    print(f"{'p_err':>7} | {'Raw Petz':>8} | {'ZNE (Lin)':>9} | {'ZNE (Exp)':>9} | {'Throat Flag':>11} | {'Flag Keep%':>10}")

    for p_err in p_grid:
        raws, z_lins, z_exps, flags, keeps = [], [], [], [], []
        for _ in range(n_circ):
            gates = [[(q1, q2, v5.random_clifford_2q(rng)) for q1, q2 in matchings[l % 3]] for l in range(d)]
            st0 = v5.init_bulk_isometry(n)
            for layer in range(d):
                for q1, q2, g in gates[layer]:
                    st0 = v5.apply_2q(st0, g, q1, q2, n)
                if layer < inj_layers:
                    st0 = v5.apply_1q(st0, v5.T_GATE, uv_src[0], n)
                    st0 = v5.apply_1q(st0, v5.T_GATE, uv_src[1], n)

            f1, f_fl, kr = eval_noisy_batch(gates, matchings, st0, r_wedge, n, d, inj_layers, uv_src, p_err, n_traj, rng)
            if p_err == 0.0:
                f_zl, f_ze = f1, f1
            else:
                # 2x noise-folded run (p_fold = 2 * p_err)
                f2, _, _ = eval_noisy_batch(gates, matchings, st0, r_wedge, n, d, inj_layers, uv_src, 2.0 * p_err, n_traj, rng)
                f_zl = float(np.clip(2.0 * f1 - f2, 0.0, 1.0))
                f_ze = float(np.clip((f1 * f1) / max(f2, 1e-4), 0.0, 1.0))

            raws.append(f1)
            z_lins.append(f_zl)
            z_exps.append(f_ze)
            flags.append(f_fl)
            keeps.append(kr)

        mr, mzl, mze, mfl, mk = map(lambda x: float(np.mean(x)), (raws, z_lins, z_exps, flags, keeps))
        f_raw_arr.append(mr)
        f_zne_lin_arr.append(mzl)
        f_zne_exp_arr.append(mze)
        f_flag_arr.append(mfl)
        keep_arr.append(mk)
        print(f"{p_err:>7.3f} | {mr:>8.4f} | {mzl:>9.4f} | {mze:>9.4f} | {mfl:>11.4f} | {mk*100:>9.1f}%")

    p_raw = v5.interp_p_threshold(p_grid, f_raw_arr, 0.50)
    p_zl = v5.interp_p_threshold(p_grid, f_zne_lin_arr, 0.50)
    p_ze = v5.interp_p_threshold(p_grid, f_zne_exp_arr, 0.50)
    p_fl = v5.interp_p_threshold(p_grid, f_flag_arr, 0.50)

    print("\n=== THRESHOLD GAIN SUMMARY (F_e = 0.50 Classical Wormhole Limit) ===")
    print(f"  Raw Petz Baseline:       p_w = {p_raw:.4f}")
    print(f"  Linear Richardson ZNE:   p_w = {p_zl:.4f}  ({p_zl/p_raw:.2f}x gain)")
    print(f"  Exponential ZNE:         p_w = {p_ze:.4f}  ({p_ze/p_raw:.2f}x gain)")
    print(f"  IR-Throat Flag Check:    p_w = {p_fl:.4f}  ({p_fl/p_raw:.2f}x gain)")


if __name__ == "__main__":
    main()
