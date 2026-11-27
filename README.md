# T-QAE: Tensor-Train & Iterative Quantum Amplitude Estimation for Disaster Risk Pools

Prototype codebase for the ADB Quantum Innovation Challenge: Joint-Loss Modelling for Disaster Risk Financing.

## Overview

This repository implements a two-layer architecture targeting both immediate near-term deployment and fault-tolerant quantum scaling for sovereign catastrophe risk pools:

1. **Quantum-Inspired Matrix Product State (MPS) Joint-Loss Engine (`src/tqae/mps_engine.py`)**
   - Exploits the exact commuting shift-semigroup structure of capped compound-Poisson catastrophe payouts so $\exp(T G)$ factorizes across regional shared-shock clusters with zero Trotter or time-stepping error.
   - Includes explicit site-local MPS capped convolution for non-stationary multi-year models.
   - Recovers the complete discrete portfolio loss distribution $P(L = \ell)$ via rank-1 characteristic-function contraction and inverse real FFT (`portfolio_loss_pmf_dft`), giving exact portfolio exceedance probabilities, stop-loss expectations, and joint exhaustion probabilities up to $n = 20$ countries ($10^{20}$ states) in under 200 ms on a single CPU core.

2. **Gate-Based Iterative Quantum Amplitude Estimation (`src/tqae/quantum_iqae.py`, `src/tqae/resources.py`)**
   - Builds executable Qiskit circuits for the 8-qubit ADB benchmark (7 state qubits + 1 objective ancilla) and compiles $n$-country MPS models into sequential linear-depth isometric circuits, removing the $O(2^{4n})$ state-preparation bottleneck.
   - Implements Grinko et al. (2021) Iterative Quantum Amplitude Estimation (IQAE) with Clopper-Pearson confidence intervals and benchmarks query complexity directly against all four official ADB classical baselines (Monte Carlo, Scrambled Sobol, Stratified Sampling, and 50/50 Importance Sampling).
   - Evaluates exact gate-level depolarizing + readout noise on transpiled superconducting (`rz, sx, x, cx`) and trapped-ion (`rx, ry, rz, rzz`) circuits with Richardson Zero-Noise Extrapolation (ZNE).

## Repository Layout

- `src/tqae/adb_model.py` — Exact 2-country ADB Kyrgyz Republic / Tajikistan CTMC + precipitation model and all 5 official benchmark scenarios.
- `src/tqae/baselines.py` — Official 4 classical sampling baselines (Monte Carlo, 8-scramble 3D Sobol, first-payout-year Stratified, and loss-tilted Importance Sampling).
- `src/tqae/mps_engine.py` — Commuting-semigroup MPS solver, non-stationary MPS capped convolution, characteristic-function DFT, and $n$-country regional pool scaling benchmark.
- `src/tqae/quantum_iqae.py` — Qiskit 8-qubit state/payoff operator, Grover iterate, MPS isometric compiler, IQAE estimator, and gate-level density-matrix depolarizing noise + ZNE simulator.
- `src/tqae/resources.py` — Transpiled Qiskit gate/depth extraction and $n$-country hardware resource projections.
- `scripts/run_benchmarks.py` — Reproduces all 25 cells of ADB Table 5, classical vs. IQAE convergence sweeps, Qiskit statevector checks, and noise/ZNE results.
- `scripts/run_scaling.py` — Runs $n = 2 \dots 20$ regional pool scaling, bond-dimension convergence, full loss exceedance curves, and quantum hardware resource tables.
- `scripts/make_figures.py` — Generates all 6 benchmark figures from saved JSON outputs.
- `tests/test_adb_exact.py` — Automated verification against published ADB Table 5 reference values and Qiskit Grover identities.

## Environment & Reproduction

Tested on macOS (Apple Silicon) with Python 3.13.12, NumPy 2.5.3, SciPy 1.17.1, Qiskit 2.5.2, and Matplotlib 3.10.8. All quantum simulations run locally via Qiskit `Statevector` and exact density-matrix evolution (no cloud QPU required for Phase 1).

```bash
pip install -r requirements.txt
export PYTHONPATH=src

# 1. Verify exact reproduction of all 25 ADB Table 5 values and Qiskit circuit identities
python3 -m unittest discover -s tests -v

# 2. Run full classical vs. MPS vs. IQAE benchmarks and ZNE noise sweep
python3 scripts/run_benchmarks.py

# 3. Run n=2..20 multi-country scaling and hardware resource extraction
python3 scripts/run_scaling.py

# 4. Regenerate all figures in results/figures/
python3 scripts/make_figures.py
```

## Notes on Tooling

Standard scientific Python libraries (NumPy, SciPy, Qiskit, Matplotlib) are used throughout. All numerical outputs in `results/` and figures in `results/figures/` are generated directly by the scripts above.
