#!/usr/bin/env python3
"""
Ryu-Takayanagi Minimal-Cut, Finite-Chi Entropy Correction, and Petz-Map Decoding Lab.

1. Exact Edmonds-Karp Max-Flow / Min-Cut on a discrete hyperbolic tensor network
   (verifying Strong Subadditivity and computing minimal-cut bounds).
2. Finite-bond-dimension (chi) Haar-random tensor network simulation measuring
   how exact von Neumann entropy approaches the RT minimal-cut ceiling as chi grows.
3. Explicit Petz Recovery Map decoding of a bulk qubit across the Page / entanglement-wedge
   phase transition as the radiation subsystem R grows past 50% of the boundary.
"""

from collections import deque
import math
import numpy as np


# ---------------------------------------------------------------------------
# 1. Discrete Hyperbolic Tensor Graph & Exact Edmonds-Karp Max-Flow / Min-Cut
# ---------------------------------------------------------------------------
def build_hyperbolic_tree_mesh(depth: int = 3, branching: int = 2):
    """Build a hyperbolic MERA-like layered graph (tree + intra-layer ring bonds)."""
    adj = {}
    layers = [[0]]
    adj[0] = []
    next_id = 1

    for d in range(1, depth + 1):
        layer = []
        for parent in layers[-1]:
            k = 3 if d == 1 else branching
            for _ in range(k):
                u = next_id
                next_id += 1
                adj[u] = []
                adj[parent].append(u)
                adj[u].append(parent)
                layer.append(u)
        # Add intra-layer lateral bonds (gives hyperbolic MERA-like connectivity)
        if len(layer) > 2:
            for i in range(len(layer)):
                u = layer[i]
                v = layer[(i + 1) % len(layer)]
                if v not in adj[u]:
                    adj[u].append(v)
                    adj[v].append(u)
        layers.append(layer)

    boundary = layers[-1]
    return adj, layers, boundary


def min_cut_size(adj, region_a, region_ac):
    """Exact Edmonds-Karp max-flow = min-cut capacity between boundary A and A^c."""
    src = -1
    snk = -2
    cap = {}

    def add_edge(u, v, c):
        cap.setdefault(u, {})
        cap.setdefault(v, {})
        cap[u][v] = cap[u].get(v, 0) + c
        cap[v].setdefault(u, 0)

    INF = 10**6
    for u, nbrs in adj.items():
        for v in nbrs:
            add_edge(u, v, 1)
    for a in region_a:
        add_edge(src, a, INF)
    for b in region_ac:
        add_edge(b, snk, INF)

    flow = 0
    while True:
        parent = {src: None}
        q = deque([src])
        while q and snk not in parent:
            u = q.popleft()
            for v, c in cap[u].items():
                if v not in parent and c > 0:
                    parent[v] = u
                    q.append(v)
        if snk not in parent:
            break
        # Find bottleneck
        bottleneck = INF
        v = snk
        while v != src:
            u = parent[v]
            bottleneck = min(bottleneck, cap[u][v])
            v = u
        # Augment
        v = snk
        while v != src:
            u = parent[v]
            cap[u][v] -= bottleneck
            cap[v][u] += bottleneck
            v = u
        flow += bottleneck
    return flow


# ---------------------------------------------------------------------------
# 2. Finite-Chi Random Tensor Network Entropy vs. RT Minimal-Cut Ceiling
# ---------------------------------------------------------------------------
def von_neumann_entropy(rho: np.ndarray) -> float:
    evals = np.linalg.eigvalsh(rho)
    evals = evals[evals > 1e-14]
    return float(-np.sum(evals * np.log(evals)))


def random_haar_isometry(dim_in: int, dim_out: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a Haar-random isometry V: C^{dim_in} -> C^{dim_out} (V^dag V = I)."""
    z = rng.normal(size=(dim_out, dim_in)) + 1j * rng.normal(size=(dim_out, dim_in))
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    phases = diag / np.abs(diag)
    return q * phases


def finite_chi_rt_experiment(chi_values=(2, 4, 8, 16), trials=12, seed=42):
    """
    Compare exact von Neumann entropy S(A) of a Haar-random bulk state with a
    minimal cut of |gamma| = 1 bond (between A of dim chi and A^c of dim chi^2)
    against the RT minimal-cut upper bound S_RT = ln(chi).
    """
    rng = np.random.default_rng(seed)
    results = []
    for chi in chi_values:
        d_a = chi
        d_ac = chi * chi  # 2 bonds on complement, 1 bond on A => min cut = 1 bond
        entropies = []
        for _ in range(trials):
            psi = rng.normal(size=(d_a, d_ac)) + 1j * rng.normal(size=(d_a, d_ac))
            psi /= np.linalg.norm(psi)
            rho_a = psi @ psi.conj().T
            entropies.append(von_neumann_entropy(rho_a))
        s_mean = float(np.mean(entropies))
        s_rt = math.log(chi)
        # Page's analytical finite-size correction: Delta S ~ d_A / (2 d_{A^c}) = 1 / (2 chi)
        page_pred = s_rt - d_a / (2.0 * d_ac)
        results.append((chi, s_rt, s_mean, s_rt - s_mean, page_pred))
    return results


# ---------------------------------------------------------------------------
# 3. Petz Recovery Map Decoding Across the Entanglement-Wedge Phase Transition
# ---------------------------------------------------------------------------
def matrix_inv_sqrt(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    evals, evecs = np.linalg.eigh(mat)
    inv_s = np.where(evals > eps, 1.0 / np.sqrt(np.maximum(evals, eps)), 0.0)
    return (evecs * inv_s) @ evecs.conj().T


def petz_decoding_transition(n_total_qubits: int = 8, trials: int = 8, seed: int = 7):
    """
    Encode 1 bulk logical qubit (d_B = 2) into n_total_qubits via a Haar-random
    holographic isometry V: C^2 -> C^{2^n}. Trace out complement E (leaving radiation
    R of k qubits) and apply the exact Petz recovery map R_Petz to recover the bulk
    qubit. Measures entanglement fidelity F_e as k sweeps from 1 to n_total_qubits - 1.
    """
    rng = np.random.default_rng(seed)
    d_b = 2
    d_tot = 2 ** n_total_qubits
    results = []

    for k in range(1, n_total_qubits):
        d_r = 2 ** k
        d_e = 2 ** (n_total_qubits - k)
        fidelities = []
        for _ in range(trials):
            V = random_haar_isometry(d_b, d_tot, rng)  # shape (d_r * d_e, d_b)
            # Kraus operators K_e: C^{d_b} -> C^{d_r} for channel N(rho) = Tr_E(V rho V^dag)
            K = V.reshape(d_r, d_e, d_b).transpose(1, 0, 2)  # (d_e, d_r, d_b)

            # Maximally mixed reference state sigma = I / d_b
            # N(sigma) = (1/d_b) sum_e K_e K_e^dag
            n_sigma = np.einsum("eab,ecb->ac", K, K.conj()) / d_b
            n_sigma_inv_sqrt = matrix_inv_sqrt(n_sigma)

            # Petz Kraus operators: R_e = sigma^{1/2} K_e^dag N(sigma)^{-1/2}
            # (with sigma^{1/2} = I / sqrt(d_b))
            R = np.einsum("eab,bc->eac", K.conj().transpose(0, 2, 1), n_sigma_inv_sqrt) / math.sqrt(d_b)

            # Entanglement fidelity F_e(R o N) = (1 / d_b^2) sum_{e, e'} |Tr(R_{e'} K_e)|^2
            # Compute M_{e', e} = Tr(R_{e'} K_e)
            traces = np.einsum("fab,eba->fe", R, K)
            f_ent = float(np.sum(np.abs(traces) ** 2) / (d_b ** 2))
            fidelities.append(f_ent)
        results.append((k, n_total_qubits - k, float(np.mean(fidelities))))
    return results


def main():
    print("=== 1. DISCRETE HYPERBOLIC GRAPH MIN-CUT & STRONG SUBADDITIVITY ===")
    adj, layers, boundary = build_hyperbolic_tree_mesh(depth=3, branching=2)
    n_b = len(boundary)
    print(f"Hyperbolic mesh: {len(adj)} bulk+boundary nodes, {n_b} boundary legs")

    # Partition boundary into A, B, C, D
    A = set(boundary[0:3])
    B = set(boundary[3:6])
    C = set(boundary[6:9])

    def cut(reg):
        return min_cut_size(adj, reg, set(boundary) - reg)

    s_ab = cut(A | B)
    s_bc = cut(B | C)
    s_b = cut(B)
    s_abc = cut(A | B | C)
    print(f"Min-cut |gamma|: S(AB)={s_ab}, S(BC)={s_bc}, S(B)={s_b}, S(ABC)={s_abc}")
    print(f"Strong Subadditivity: S(AB)+S(BC) = {s_ab + s_bc} >= S(B)+S(ABC) = {s_b + s_abc}  [PASS={s_ab + s_bc >= s_b + s_abc}]")

    print("\n=== 2. FINITE-CHI ENTROPY CORRECTION VS. RT MIN-CUT CEILING ===")
    print(f"{'chi':>4} | {'RT ln(chi)':>10} | {'Exact S(A)':>10} | {'Gap Delta S':>11} | {'Page Pred':>10}")
    for chi, s_rt, s_mean, gap, pred in finite_chi_rt_experiment():
        print(f"{chi:>4} | {s_rt:>10.5f} | {s_mean:>10.5f} | {gap:>11.5f} | {pred:>10.5f}")

    print("\n=== 3. PETZ-MAP BULK DECODING FIDELITY ACROSS THE PAGE TRANSITION (n=8 qubits) ===")
    print(f"{'|R|':>4} | {'|E|':>4} | {'Phase':>14} | {'Petz Fidelity F_e':>18}")
    for k_r, k_e, fid in petz_decoding_transition(n_total_qubits=8):
        phase = "Island in R" if k_r > k_e else ("Page Point" if k_r == k_e else "No Island")
        print(f"{k_r:>4} | {k_e:>4} | {phase:>14} | {fid:>18.4f}")


if __name__ == "__main__":
    main()
