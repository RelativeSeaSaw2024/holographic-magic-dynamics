#!/usr/bin/env python3
"""
High-Statistics arXiv Error-Bar Verification Pass (Exact Mean +/- 1-sigma SE).

Verifies four headline arXiv claims with rigorous per-circuit standard errors:
  1. Three-speed hierarchy (v_M < v_E < v_B) on n=12 1D Clifford+T brickwork.
  2. Inverted-U shockwave collision peak at k_T/pkt = 6 vs. 2 and 12 (paired Cliffords).
  3. Hyperbolic AdS/MERA wedge Petz fidelity across n = 10, 12, 14 (d = 14).
  4. NISQ wormhole threshold p_wormhole(n) and invariant n*d*p_w across n = 10, 12, 14 (d = 12).
"""

import math
import sys
import numpy as np

sys.path.insert(0, "/working_dir/c_d20f08045e612d0e/artifacts/file_generation/ttl=63d/output")
import v5_scale_past_10_qubits as v5
import three_velocities_vB_vE_vM as vel


def mean_se(arr):
    a = np.asarray(arr, dtype=np.float64)
    return float(np.mean(a)), float(np.std(a, ddof=1) / math.sqrt(len(a)))


def verify_velocities(rng):
    n = 12
    # 1. v_B via 80 independent Pauli-front runs (per-trial slope)
    I2 = np.eye(2, dtype=np.complex128)
    X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    P1 = [I2, X2, Y2, Z2]
    P2 = [np.kron(P1[a], P1[b]) for a in range(4) for b in range(4)]
    even_pairs = [(q, q + 1) for q in range(0, n - 1, 2)]
    odd_pairs = [(q, q + 1) for q in range(1, n - 1, 2)]

    vb_trials = []
    ts_b = np.arange(2, 15, dtype=np.float64)
    for _ in range(80):
        pstr = [3] + [0] * (n - 1)
        rm = []
        for layer in range(14):
            pairs = even_pairs if (layer % 2 == 0) else odd_pairs
            for q1, q2 in pairs:
                a, b = pstr[q1], pstr[q2]
                if a == 0 and b == 0:
                    continue
                g = vel.random_clifford_2q(rng)
                op = g @ P2[4 * a + b] @ g.conj().T
                for idx, cand in enumerate(P2):
                    if abs(np.trace(op @ cand)) > 3.5:
                        pstr[q1], pstr[q2] = idx // 4, idx % 4
                        break
            if layer >= 1:
                rm.append(max(i for i, v in enumerate(pstr) if v != 0))
        slope, _ = np.polyfit(ts_b, rm, 1)
        vb_trials.append(slope)

    # 2. v_E and v_M via bootstrap over 28 independent n=12 circuits
    d_max = 26
    n_c = 28
    cuts = [3, 4, 5, 6]
    d_b = 2 ** n
    haar_d12 = {}
    for x in cuts:
        haar_d12[x] = float(np.mean([
            vel.cut_entropies((lambda z: z / np.linalg.norm(z))(rng.normal(size=d_b) + 1j * rng.normal(size=d_b)), x, n)[3]
            for _ in range(30)
        ]))

    s1_all = np.zeros((n_c, d_max))
    d12_all = {x: np.zeros((n_c, d_max)) for x in cuts}
    for ci in range(n_c):
        st = np.zeros((2,) * n, dtype=np.complex128)
        st[(0,) * n] = 1.0
        for layer in range(d_max):
            pairs = even_pairs if (layer % 2 == 0) else odd_pairs
            for q1, q2 in pairs:
                st = vel.apply_2q(st, vel.random_clifford_2q(rng), q1, q2, n)
            if layer < 6:
                st = vel.apply_1q(st, vel.T_GATE, 0, n)
                st = vel.apply_1q(st, vel.T_GATE, 1, n)
            for x in cuts:
                s1_b, _, _, d12 = vel.cut_entropies(st, x, n)
                d12_all[x][ci, layer] = d12
                if x == 6:
                    s1_all[ci, layer] = s1_b

    # Bootstrap 200 resamples for v_E and v_M
    ts = np.arange(1, d_max + 1, dtype=np.float64)
    ve_boot, vm_boot = [], []
    for _ in range(200):
        idx = rng.integers(0, n_c, size=n_c)
        s1_m = np.mean(s1_all[idx], axis=0)
        lm = (ts >= 2) & (s1_m < 0.70 * 6)
        ve_boot.append(float(np.polyfit(ts[lm], s1_m[lm], 1)[0]))
        xs_f, ts_f = [], []
        for x in cuts:
            fr = np.mean(d12_all[x][idx], axis=0) / haar_d12[x]
            for i in range(d_max - 1):
                if fr[i] < 0.40 <= fr[i + 1]:
                    xs_f.append(float(x))
                    ts_f.append(float(ts[i] + (0.40 - fr[i]) / max(fr[i + 1] - fr[i], 1e-9)))
                    break
        if len(xs_f) >= 3:
            vm_boot.append(float(np.polyfit(ts_f, xs_f, 1)[0]))

    mb, seb = mean_se(vb_trials)
    me, see = float(np.mean(ve_boot)), float(np.std(ve_boot, ddof=1))
    mm, sem = float(np.mean(vm_boot)), float(np.std(vm_boot, ddof=1))
    print("=== 1. THREE-SPEED HIERARCHY (n=12, Mean +/- 1-sigma SE) ===")
    print(f"  v_B = {mb:.3f} +/- {seb:.3f} qubits/layer (80 trials)")
    print(f"  v_E = {me:.3f} +/- {see:.3f} bits/layer   (28 circuits, bootstrap SE)")
    print(f"  v_M = {mm:.3f} +/- {sem:.3f} qubits/layer (28 circuits, bootstrap SE)")


def verify_collision_peak(rng):
    n, d_max, trials = 12, 24, 32
    even_pairs = [(q, q + 1) for q in range(0, n - 1, 2)]
    odd_pairs = [(q, q + 1) for q in range(1, n - 1, 2)]

    print("\n=== 2. SHOCKWAVE COLLISION CROSSOVER PEAK (n=12, 32 paired circuits, bootstrap SE) ===")
    for k_pkt in [2, 6, 12]:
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
                    arr[ti, layer] = vel.cut_entropies(st, 6, n)[3]
        # Bootstrap peak N_max
        boot_n = []
        for _ in range(200):
            idx = rng.integers(0, trials, size=trials)
            s_lin = np.mean(aL[idx] + aR[idx], axis=0)
            lr_m = np.mean(aLR[idx], axis=0)
            ratios = np.where(s_lin >= 0.015, lr_m / np.maximum(s_lin, 1e-9), 1.0)
            boot_n.append(float(np.max(ratios[9:])))
        print(f"  k_T/pkt = {k_pkt:>2}:  N_max = {np.mean(boot_n):.3f} +/- {np.std(boot_n, ddof=1):.3f}  (Bump = {(np.mean(boot_n)-1)*100:+.1f}% +/- {np.std(boot_n, ddof=1)*100:.1f}%)")


def verify_hyperbolic_scaling(rng):
    print("\n=== 3 & 4. HYPERBOLIC WEDGE & NISQ WORMHOLE THRESHOLD (Mean +/- 1-sigma SE) ===")
    p_grid = [0.0, 0.002, 0.004, 0.006, 0.010]
    for n in [10, 12, 14]:
        matchings = v5.hyperbolic_matchings(n)
        r_wedge = list(range(3, n))
        uv_src = (n // 2, n // 2 + 1)
        inj = n // 2
        d = 12
        n_circ = 16 if n <= 12 else 10
        n_traj = 12 if n <= 12 else 10

        f_mat = np.zeros((n_circ, len(p_grid)))
        for ci in range(n_circ):
            gates = [[(q1, q2, v5.random_clifford_2q(rng)) for q1, q2 in matchings[l % 3]] for l in range(d)]
            st0 = v5.init_bulk_isometry(n)
            for layer in range(d):
                for q1, q2, g in gates[layer]:
                    st0 = v5.apply_2q(st0, g, q1, q2, n)
                if layer < inj:
                    st0 = v5.apply_1q(st0, v5.T_GATE, uv_src[0], n)
                    st0 = v5.apply_1q(st0, v5.T_GATE, uv_src[1], n)
            f_mat[ci, 0] = v5.fast_petz_fidelity(st0, r_wedge, n)
            for pi, p_err in enumerate(p_grid[1:], start=1):
                noisy_list = []
                for _ in range(n_traj):
                    st = v5.init_bulk_isometry(n)
                    for layer in range(d):
                        for q1, q2, g in gates[layer]:
                            st = v5.apply_2q(st, g, q1, q2, n)
                        if layer < inj:
                            st = v5.apply_1q(st, v5.T_GATE, uv_src[0], n)
                            st = v5.apply_1q(st, v5.T_GATE, uv_src[1], n)
                        for q in range(n):
                            if rng.random() < p_err:
                                st = v5.apply_1q(st, v5.PAULIS_NONID[int(rng.integers(3))], q, n)
                    noisy_list.append(st)
                f_mat[ci, pi] = v5.fast_noisy_petz_fidelity(st0, noisy_list, r_wedge, n)

        m0, se0 = mean_se(f_mat[:, 0])
        m2, se2 = mean_se(f_mat[:, 1])
        # Bootstrap p_wormhole
        pw_boot = []
        for _ in range(200):
            idx = rng.integers(0, n_circ, size=n_circ)
            fm = np.mean(f_mat[idx], axis=0)
            pw = v5.interp_p_threshold(p_grid, fm, 0.50)
            if not math.isnan(pw):
                pw_boot.append(pw)
        mpw, sepw = float(np.mean(pw_boot)), float(np.std(pw_boot, ddof=1))
        print(
            f"  n={n:>2} ({n_circ} circ):  Wedge F_e(0) = {m0:.4f} +/- {se0:.4f} | "
            f"F_e(0.002) = {m2:.4f} +/- {se2:.4f} | "
            f"p_w = {mpw:.4f} +/- {sepw:.4f}  (n*d*p_w = {n*d*mpw:.2f} +/- {n*d*sepw:.2f})"
        )


def main():
    rng = np.random.default_rng(20261202)
    verify_velocities(rng)
    verify_collision_peak(rng)
    verify_hyperbolic_scaling(rng)


if __name__ == "__main__":
    main()
