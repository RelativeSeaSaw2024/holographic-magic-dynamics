#!/usr/bin/env python3
"""
Frontier Experiment: Python's Lunch Decoding Complexity & Shallow-Circuit Transition
in Holographic Minimal-Cut Tensor Networks.

Combines:
  - Random-matrix singular-value scaling audit (measuring exact post-selection
    amplitude sigma_min and Grover/amplification complexity C ~ 1/sigma_min
    vs. the Brown-Gharibyan-Penington-Susskind prediction 2^{(A_bulge - A_out)/2}).
  - Structure-vs-randomness / derandomization test: comparing Haar-random bulge
    unitaries against shallow 1D brickwork circuits of depth d = 1, 2, 4, 8 to
    locate where holographic isometry (Petz fidelity -> 1) and exponential
    Python's Lunch hardness simultaneously emerge.
"""

import math
import numpy as np


def haar_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


def apply_two_qubit_gate(state: np.ndarray, gate4: np.ndarray, q1: int, q2: int, n: int) -> np.ndarray:
    """Apply a 4x4 unitary gate to qubits (q1, q2) of an n-qubit state tensor of shape (2,)*n + (batch,)."""
    # Move q1, q2 to front
    axes = [q1, q2] + [i for i in range(n) if i not in (q1, q2)] + [n]
    inv_axes = np.argsort(axes)
    s = np.transpose(state, axes)
    orig_shape = s.shape
    s = s.reshape(4, -1)
    s = gate4 @ s
    s = s.reshape(orig_shape)
    return np.transpose(s, inv_axes)


def brickwork_bulge_map(n_app: int, n_bulge: int, n_out: int, depth: int, rng: np.random.Generator) -> np.ndarray:
    """
    Build the Python's Lunch linear map M: C^{2^n_app} -> C^{2^n_out} using a
    depth-d 1D brickwork circuit of Haar-random 2-qubit gates on n_bulge qubits,
    followed by post-selection onto |0>^{\otimes (n_bulge - n_out)}.
    """
    d_app = 2 ** n_app
    # Initial basis states |i>_{app} \otimes |0>^{\otimes (n_bulge - n_app)}
    state = np.zeros((2,) * n_bulge + (d_app,), dtype=np.complex128)
    for i in range(d_app):
        bits = tuple((i >> (n_app - 1 - b)) & 1 for b in range(n_app)) + (0,) * (n_bulge - n_app)
        state[bits + (i,)] = 1.0

    for layer in range(depth):
        offset = layer % 2
        for q in range(offset, n_bulge - 1, 2):
            g = haar_unitary(4, rng)
            state = apply_two_qubit_gate(state, g, q, q + 1, n_bulge)

    # Post-select last p = n_bulge - n_out qubits onto |0>
    p = n_bulge - n_out
    slc = (slice(None),) * n_out + (0,) * p + (slice(None),)
    M = state[slc].reshape(2 ** n_out, d_app)
    return M


def haar_bulge_map(n_app: int, n_bulge: int, n_out: int, rng: np.random.Generator) -> np.ndarray:
    """Exact Haar-random bulge unitary on n_bulge qubits with post-selection onto |0>^p."""
    d_bulge = 2 ** n_bulge
    d_app = 2 ** n_app
    d_out = 2 ** n_out
    # Sample first d_app orthonormal columns of a Haar unitary (exact distribution)
    z = rng.normal(size=(d_bulge, d_app)) + 1j * rng.normal(size=(d_bulge, d_app))
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    V = q * (diag / np.abs(diag))
    # Post-select last p qubits onto |0> (stride 2^p)
    p = n_bulge - n_out
    M = V.reshape(d_out, 2 ** p, d_app)[:, 0, :]
    return M


def analyze_map(M: np.ndarray):
    """Return (sigma_min, sigma_max, cond_num, petz_isometry_fidelity, amp_complexity)."""
    s = np.linalg.svd(M, compute_uv=False)
    s_min = float(s[-1])
    s_max = float(s[0])
    if s_max < 1e-14:
        return 0.0, 0.0, float("inf"), 0.0, float("inf")
    # Normalized map fidelity to an exact isometry: (sum s_i / sqrt(d * sum s_i^2))^2
    d = len(s)
    iso_fid = float((np.sum(s) ** 2) / (d * np.sum(s ** 2)))
    cond = s_max / max(s_min, 1e-15)
    amp_comp = 1.0 / max(s_min, 1e-15)
    return s_min, s_max, cond, iso_fid, amp_comp


def main():
    rng = np.random.default_rng(2026)

    print("=== EXP 1: HAAR PYTHON'S LUNCH COMPLEXITY VS. BULGE EXCESS p = A_bulge - A_out ===")
    print("Fixed: n_app = 1 (logical bulk qubit), n_out = 4 (radiation cut > n_app)")
    print(f"{'n_bulge':>7} | {'p=bulge-out':>11} | {'sigma_min':>10} | {'Pred 2^(-p/2)':>13} | {'Amp C=1/s_min':>13} | {'IsoFidelity':>11}")
    n_app, n_out = 1, 4
    for n_bulge in [5, 6, 7, 8, 9, 10]:
        p = n_bulge - n_out
        s_mins, fids, comps = [], [], []
        for _ in range(15):
            M = haar_bulge_map(n_app, n_bulge, n_out, rng)
            s_min, _, _, fid, comp = analyze_map(M)
            s_mins.append(s_min)
            fids.append(fid)
            comps.append(comp)
        pred = 2.0 ** (-p / 2.0)
        print(f"{n_bulge:>7} | {p:>11} | {np.mean(s_mins):>10.5f} | {pred:>13.5f} | {np.mean(comps):>13.2f} | {np.mean(fids):>11.5f}")

    print("\n=== EXP 2: STRUCTURE VS. RANDOMNESS — SHALLOW BRICKWORK DEPTH TRANSITION ===")
    print("Fixed Python's Lunch: n_app = 1, n_bulge = 8, n_out = 4 (p = 4, Haar pred 2^(-p/2) = 0.2500)")
    print(f"{'Depth d':>7} | {'Mean s_min':>10} | {'Cond kappa':>10} | {'IsoFidelity':>11} | {'Success(s>0)':>12} | {'Amp C=1/s_min':>13}")
    n_bulge = 8
    for depth in [1, 2, 3, 4, 6, 8, 12]:
        s_mins, conds, fids, comps = [], [], [], []
        nonzero = 0
        trials = 25
        for _ in range(trials):
            M = brickwork_bulge_map(n_app, n_bulge, n_out, depth, rng)
            s_min, s_max, cond, fid, comp = analyze_map(M)
            if s_min > 1e-10:
                nonzero += 1
                s_mins.append(s_min)
                conds.append(cond)
                fids.append(fid)
                comps.append(comp)
        if nonzero == 0:
            print(f"{depth:>7} | {'0.00000':>10} | {'inf':>10} | {'0.00000':>11} | {'0/25':>12} | {'inf':>13}")
        else:
            print(
                f"{depth:>7} | {np.mean(s_mins):>10.5f} | {np.mean(conds):>10.3f} | "
                f"{np.mean(fids):>11.5f} | {f'{nonzero}/{trials}':>12} | {np.mean(comps):>13.2f}"
            )


if __name__ == "__main__":
    main()
