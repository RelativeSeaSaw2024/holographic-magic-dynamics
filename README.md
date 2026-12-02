
# Magic-Backreaction Dynamics, Three-Speed Propagation, and NISQ Entanglement-Wedge Reconstruction (10–14 Qubits)

Public, self-contained reproducibility bundle for our `quant-ph` / `hep-th` arXiv preprint draft bridging holographic bulk reconstruction complexity (Python's Lunch, Waddell & Xu `arXiv:2611.21723`) and non-Clifford gravitational backreaction (Cao et al. `arXiv:2403.07056`).

## Key Verified Results
- **Clifford 3-Design Exactness:** Pure Clifford circuits ($k_T = 0$) already enforce $1/\sigma_{\min} = 2^{p/2}$ to two decimal places across decoupled $(p, n_{\mathrm{bulge}})$ sweeps, separating white-box stabilizer inversion ($k_T^{\mathrm{hard}} \approx 1.26\,p$) from 4-design Rényi backreaction ($S_1 - S_2$).
- **Spectral-Gap Mixing & Ballistic Cutoff:** Sub-mixing Rényi deficit decays exponentially with interaction-graph spectral gap $\delta = 1 - \lambda_2$ as $1 - f \approx 0.463\,e^{-0.522\,d\delta}$ ($R^2 = 0.952$), while localized 1D transport rules out quadratic diffusion ($d_{50}(n) \approx 1.19\,n^{1.22}$, $R^2 = 0.996$).
- **Strict Three-Speed Hierarchy ($n = 12$):** Head-to-head measurements in identical circuit units establish $v_M = 0.152 \pm 0.015 < v_E = 0.223 \pm 0.010 < v_B = 0.440 \pm 0.025$ qubits/layer ($3.9\sigma$–$9.9\sigma$ separation).
- **Transient Bulk Focusing & Cosmic-Brane Dispersion:** Localized magic launches a constant-amplitude anti-flatness pulse whose overshoot decays as $2^{n-2x}$ ($\sim 4\times$/site), while cosmic-brane tension velocity $v_M(\alpha)$ remains flat ($0.178$) for $\alpha \le 3$ before slowing by $20\%$ ($0.142$) at $\alpha \to \infty$.
- **Large-$n$ Hyperbolic Petz Reconstruction ($n = 10, 12, 14$):** Gram-accelerated exact Petz recovery achieves $97.2\%$–$99.0\%$ noiseless wedge fidelity and an invariant spacetime-volume NISQ wormhole threshold $n\cdot d\cdot p_{\mathrm{wormhole}} \approx 0.80 \pm 0.06$, lifted $2.47\times$ ($p_w = 0.0107$) by Linear Richardson ZNE.
- **Runnable Hardware Blueprint:** Native `{h, s, t, cx}` OpenQASM 3.0 circuit (`60` CX gates, `12` T-gates, $88.7\%$ no-fault survival at $99.8\%$ fidelity) plus paired Clifford-only debiasing baseline.

## Repository Contents
- `paper/arxiv_holographic_magic_wormholes.pdf` — Compiled 7-page arXiv-ready preprint
- `paper/arxiv_holographic_magic_wormholes.tex` + `paper/fig1..fig6.pdf` — Full LaTeX source & vector figures
- `qasm/hyperbolic_ads_wormhole_10q.qasm` — Runnable 10-qubit OpenQASM 3.0 shockwave circuit
- `qasm/hyperbolic_ads_clifford_baseline_10q.qasm` — Paired Clifford-only debiasing baseline
- `scripts/` — Pure-Python/NumPy verification scripts reproducing every table and figure (`arxiv_error_bar_verification.py`, `v6_error_mitigation_wormhole.py`, `v5_scale_past_10_qubits.py`, `three_velocities_vB_vE_vM.py`, `antiflatness_focusing_and_brane_dispersion.py`, `spectral_gap_magic_test.py`, `ballistic_vs_diffusive_1d_scan.py`, `collision_3sigma_resolution.py`, and more)

## Quick Reproduction
```bash
pip install numpy matplotlib
python3 scripts/arxiv_error_bar_verification.py
python3 scripts/v6_error_mitigation_wormhole.py
python3 scripts/collision_3sigma_resolution.py


# holographic-magic-dynamics
quantum-information, holography, ads-cft, quantum-gravity, clifford-circuits, openqasm3, tensor-networks, petz-recovery quantum-information, holography, ads-cft, quantum-gravity, clifford-circuits, openqasm3, tensor-networks, petz-recovery
