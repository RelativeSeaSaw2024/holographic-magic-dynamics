#!/usr/bin/env python3
"""
Frontier Research Suite: Three Tests on Holographic Minimal-Cut & Python's Lunch Complexity.

  Step 1: Clifford + T-Gate Magic Transition (does quantum magic drive the
          transition from flat-spectrum polynomial-time stabilizer decoding
          to non-flat Haar-random Python's Lunch behavior?).
  Step 2: Sparse Expander vs. 1D Brickwork Light-Cone Collapse (does fast-scrambling
          connectivity eliminate the shallow-depth exact-isometry shelter?).
  Step 3: Finite-Size Renyi Spectrum Splitting (S1 - S2 and S1 - S_inf) across
          the bulge for Stabilizer vs. T-doped vs. Haar geometries.
"""

import math
import numpy as np


# ---------------------------------------------------------------------------
# Quantum Primitives
# ---------------------------------------------------------------------------
def haar_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


def build_single_qubit_clifford_group():
    """Generate the 24 single-qubit Clifford unitaries (modulo global phase) from {H, S}."""
    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2)
    S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    gens = [H, S]
    group = [np.eye(2, dtype=np.complex128)]

    def same_up_to_phase(A, B):
        # Find largest entry to fix phase
        idx = np.unravel_index(np.argmax(np.abs(A)), A.shape)
        if abs(B[idx]) < 1e-8:
            return False
        phase = A[idx] / B[idx]
        return np.allclose(A, phase * B, atol=1e-7)

    queue = list(group)
    while queue:
        u = queue.pop(0)
        for g in gens:
            cand = g @ u
            if not any(same_up_to_phase(cand, existing) for existing in group):
                group.append(cand)
                queue.append(cand)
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


def random_clifford_2q(rng: np.random.Generator) -> np.ndarray:
    c1 = CLIFFORD_1Q[int(rng.integers(len(CLIFFORD_1Q)))]
    c2 = CLIFFORD_1Q[int(rng.integers(len(CLIFFORD_1Q)))]
    c3 = CLIFFORD_1Q[int(rng.integers(len(CLIFFORD_1Q)))]
    c4 = CLIFFORD_1Q[int(rng.integers(len(CLIFFORD_1Q)))]
    return np.kron(c3, c4) @ CNOT @ np.kron(c1, c2)


def apply_1q(state: np.ndarray, gate2: np.ndarray, q: int, n: int) -> np.ndarray:
    axes = [q] + [i for i in range(n) if i != q] + [n]
    inv = np.argsort(axes)
    s = np.transpose(state, axes)
    orig = s.shape
    s = (gate2 @ s.reshape(2, -1)).reshape(orig)
    return np.transpose(s, inv)


def apply_2q(state: np.ndarray, gate4: np.ndarray, q1: int, q2: int, n: int) -> np.ndarray:
    axes = [q1, q2] + [i for i in range(n) if i not in (q1, q2)] + [n]
    inv = np.argsort(axes)
    s = np.transpose(state, axes)
    orig = s.shape
    s = (gate4 @ s.reshape(4, -1)).reshape(orig)
    return np.transpose(s, inv)


def init_basis_state(n_app: int, n_bulge: int) -> np.ndarray:
    d_app = 2 ** n_app
    state = np.zeros((2,) * n_bulge + (d_app,), dtype=np.complex128)
    for i in range(d_app):
        bits = tuple((i >> (n_app - 1 - b)) & 1 for b in range(n_app)) + (0,) * (n_bulge - n_app)
        state[bits + (i,)] = 1.0
    return state


def postselect_and_metrics(state: np.ndarray, n_out: int, n_bulge: int):
    """Post-select last p qubits onto |0> and compute map metrics + radiation Renyi entropies."""
    p = n_bulge - n_out
    d_app = state.shape[-1]
    d_out = 2 ** n_out

    # Full radiation reduced density matrix (tracing out the p complement legs) for |0>_in
    psi0 = state[..., 0].reshape(d_out, 2 ** p)
    rho_r = psi0 @ psi0.conj().T
    evals = np.linalg.eigvalsh(rho_r)
    evals = evals[evals > 1e-13]
    s1 = float(-np.sum(evals * np.log(evals)))
    s2 = float(-math.log(float(np.sum(evals ** 2))))
    sinf = float(-math.log(float(np.max(evals))))

    # Post-selected Python's Lunch map M
    slc = (slice(None),) * n_out + (0,) * p + (slice(None),)
    M = state[slc].reshape(d_out, d_app)
    sv = np.linalg.svd(M, compute_uv=False)
    s_min, s_max = float(sv[-1]), float(sv[0])
    if s_min < 1e-10:
        return {
            "valid": False,
            "s_min": 0.0,
            "cond": float("inf"),
            "iso_fid": 0.0,
            "amp_c": float("inf"),
            "s1": s1,
            "s2": s2,
            "sinf": sinf,
            "d12": s1 - s2,
        }
    iso_fid = float((np.sum(sv) ** 2) / (d_app * np.sum(sv ** 2)))
    return {
        "valid": True,
        "s_min": s_min,
        "cond": s_max / s_min,
        "iso_fid": iso_fid,
        "amp_c": 1.0 / s_min,
        "s1": s1,
        "s2": s2,
        "sinf": sinf,
        "d12": s1 - s2,
    }


def run_circuit(n_app: int, n_bulge: int, n_out: int, depth: int, gate_mode: str,
                topology: str, n_t_gates: int, rng: np.random.Generator):
    state = init_basis_state(n_app, n_bulge)

    # Choose random (layer, qubit) slots for T-gate doping
    t_slots = set()
    if n_t_gates > 0:
        all_slots = [(l, q) for l in range(depth) for q in range(n_bulge)]
        chosen = rng.choice(len(all_slots), size=min(n_t_gates, len(all_slots)), replace=False)
        for idx in chosen:
            t_slots.add(all_slots[int(idx)])

    for layer in range(depth):
        if topology == "1d":
            offset = layer % 2
            pairs = [(q, q + 1) for q in range(offset, n_bulge - 1, 2)]
        else:  # sparse expander / random disjoint pairing
            perm = rng.permutation(n_bulge)
            pairs = [(int(perm[2 * i]), int(perm[2 * i + 1])) for i in range(n_bulge // 2)]

        for q1, q2 in pairs:
            g = haar_unitary(4, rng) if gate_mode == "haar" else random_clifford_2q(rng)
            state = apply_2q(state, g, q1, q2, n_bulge)

        for q in range(n_bulge):
            if (layer, q) in t_slots:
                state = apply_1q(state, T_GATE, q, n_bulge)

    return postselect_and_metrics(state, n_out, n_bulge)


def main():
    rng = np.random.default_rng(20261130)
    print(f"Verified 1-qubit Clifford group size: {len(CLIFFORD_1Q)}")

    # -----------------------------------------------------------------------
    # STEP 1: Clifford + T-Gate Magic Transition
    # -----------------------------------------------------------------------
    print("\n=== STEP 1: CLIFFORD + T-GATE MAGIC TRANSITION (n_bulge=8, n_out=4, depth=8, 1D) ===")
    print(f"{'T-gates':>7} | {'Valid':>7} | {'Cond kappa':>10} | {'IsoFidelity':>11} | {'Amp 1/s_min':>11} | {'S1 - S2 (Rad)':>13}")
    n_app, n_bulge, n_out, depth = 1, 8, 4, 8
    trials = 40
    for k_t in [0, 1, 2, 4, 8, 16, 24]:
        res = [run_circuit(n_app, n_bulge, n_out, depth, "clifford", "1d", k_t, rng) for _ in range(trials)]
        val = [r for r in res if r["valid"]]
        d12_all = float(np.mean([r["d12"] for r in res]))
        if val:
            print(
                f"{k_t:>7} | {f'{len(val)}/{trials}':>7} | {np.mean([r['cond'] for r in val]):>10.4f} | "
                f"{np.mean([r['iso_fid'] for r in val]):>11.5f} | {np.mean([r['amp_c'] for r in val]):>11.2f} | "
                f"{d12_all:>13.5f}"
            )
        else:
            print(f"{k_t:>7} | {'0/40':>7} | {'inf':>10} | {'0.00000':>11} | {'inf':>11} | {d12_all:>13.5f}")

    # Haar reference at same geometry
    haar_ref = [run_circuit(n_app, n_bulge, n_out, depth, "haar", "1d", 0, rng) for _ in range(trials)]
    val_h = [r for r in haar_ref if r["valid"]]
    print(
        f"{'Haar':>7} | {f'{len(val_h)}/{trials}':>7} | {np.mean([r['cond'] for r in val_h]):>10.4f} | "
        f"{np.mean([r['iso_fid'] for r in val_h]):>11.5f} | {np.mean([r['amp_c'] for r in val_h]):>11.2f} | "
        f"{float(np.mean([r['d12'] for r in haar_ref])):>13.5f}"
    )

    # -----------------------------------------------------------------------
    # STEP 2: Sparse Expander vs. 1D Brickwork Light-Cone Collapse
    # -----------------------------------------------------------------------
    print("\n=== STEP 2: SPARSE EXPANDER VS. 1D BRICKWORK LIGHT-CONE COLLAPSE (n_bulge=8, n_out=4) ===")
    print(f"{'Depth d':>7} | {'1D Cond k':>10} | {'Exp Cond k':>10} | {'1D IsoFid':>10} | {'Exp IsoFid':>10} | {'Exp 1/s_min':>11}")
    for d in [1, 2, 3, 4, 6, 8]:
        r1 = [run_circuit(1, 8, 4, d, "haar", "1d", 0, rng) for _ in range(30)]
        re = [run_circuit(1, 8, 4, d, "haar", "expander", 0, rng) for _ in range(30)]
        v1 = [r for r in r1 if r["valid"]]
        ve = [r for r in re if r["valid"]]
        print(
            f"{d:>7} | {np.mean([r['cond'] for r in v1]):>10.4f} | {np.mean([r['cond'] for r in ve]):>10.4f} | "
            f"{np.mean([r['iso_fid'] for r in v1]):>10.5f} | {np.mean([r['iso_fid'] for r in ve]):>10.5f} | "
            f"{np.mean([r['amp_c'] for r in ve]):>11.2f}"
        )

    # -----------------------------------------------------------------------
    # STEP 3: Finite-Size Renyi Spectrum Splitting (S1, S2, S_inf) Across Bulge
    # -----------------------------------------------------------------------
    print("\n=== STEP 3: RENYI SPECTRUM SPLITTING (S1 - S2) VS. BULGE SIZE (n_out=4, Expander d=6) ===")
    print(f"{'n_bulge':>7} | {'p=b-out':>7} | {'Clif d12':>9} | {'T(12) d12':>10} | {'Haar S1':>8} | {'Haar S2':>8} | {'Haar d12':>9} | {'Haar S1-Sinf':>12}")
    for nb in [6, 7, 8, 9, 10]:
        rc = [run_circuit(1, nb, 4, 6, "clifford", "expander", 0, rng) for _ in range(20)]
        rt = [run_circuit(1, nb, 4, 6, "clifford", "expander", 12, rng) for _ in range(20)]
        rh = [run_circuit(1, nb, 4, 6, "haar", "expander", 0, rng) for _ in range(20)]
        print(
            f"{nb:>7} | {nb-4:>7} | {np.mean([r['d12'] for r in rc]):>9.5f} | {np.mean([r['d12'] for r in rt]):>10.5f} | "
            f"{np.mean([r['s1'] for r in rh]):>8.4f} | {np.mean([r['s2'] for r in rh]):>8.4f} | "
            f"{np.mean([r['d12'] for r in rh]):>9.5f} | {np.mean([r['s1'] - r['sinf'] for r in rh]):>12.5f}"
        )


if __name__ == "__main__":
    main()
