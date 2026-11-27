import json
from pathlib import Path
import time
import numpy as np

from tqae.adb_model import (
    SCENARIOS,
    TARGET_NAMES,
    annual_state_distribution,
    capped_add_table,
    convolve_term_distribution,
    exact_scenario_targets,
    state_payoffs,
)
from tqae.baselines import (
    importance_sampling_estimate,
    monte_carlo_estimate,
    scrambled_sobol_estimate,
    stratified_first_payout_estimate,
)
from tqae.mps_engine import (
    adb_scenario_to_pool,
    evaluate_pool_targets_mps,
    solve_pool_mps,
)
from tqae.quantum_iqae import (
    build_adb_amplitude_operator,
    build_grover_iterate,
    run_iqae,
    run_noisy_zne_benchmark,
    verify_circuit_vs_grover_formula,
)


def _target_scale(cfg, target_name: str, payoffs: dict[str, np.ndarray]) -> float:
    max_v = float(np.max(payoffs[target_name]))
    return max_v if max_v > 0.0 else 1.0


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    add_tbl = capped_add_table()

    # 1. Exact vs MPS across all 5 ADB scenarios
    scenario_summary = {}
    for s_name, cfg in SCENARIOS.items():
        t0 = time.perf_counter()
        exact_vals = exact_scenario_targets(cfg)
        t_exact_ms = (time.perf_counter() - t0) * 1000.0

        pool = adb_scenario_to_pool(cfg)
        t1 = time.perf_counter()
        mps = solve_pool_mps(pool, max_bond=20)
        mps_vals = evaluate_pool_targets_mps(mps, pool)
        t_mps_ms = (time.perf_counter() - t1) * 1000.0

        rel_errs = {
            t: abs(mps_vals[t] - exact_vals[t]) / max(exact_vals[t], 1e-15)
            for t in TARGET_NAMES
        }
        scenario_summary[s_name] = {
            "exact": exact_vals,
            "mps": {t: mps_vals[t] for t in TARGET_NAMES},
            "mps_max_bond": mps_vals["max_bond_dim"],
            "mps_max_rel_err": float(max(rel_errs.values())),
            "exact_ms": round(t_exact_ms, 3),
            "mps_ms": round(t_mps_ms, 3),
        }

    # 2. Convergence benchmark on adb-base: 4 ADB classical baselines vs Quantum IQAE
    cfg_base = SCENARIOS["adb-base"]
    p_ann = annual_state_distribution(cfg_base)
    p_term = convolve_term_distribution(p_ann)
    payoffs = state_payoffs(cfg_base)
    exact_base = scenario_summary["adb-base"]["exact"]

    budgets = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    n_seeds = 30

    methods = {
        "monte_carlo": monte_carlo_estimate,
        "scrambled_sobol": scrambled_sobol_estimate,
        "stratified": stratified_first_payout_estimate,
        "importance_sampling": importance_sampling_estimate,
    }

    convergence = {m: {t: [] for t in TARGET_NAMES} for m in list(methods.keys()) + ["iqae"]}

    for budget in budgets:
        # Classical baselines
        for m_name, fn in methods.items():
            errs_by_target = {t: [] for t in TARGET_NAMES}
            for s in range(n_seeds):
                est = fn(cfg_base, n_paths=budget, seed=1000 + s, p_ann=p_ann, add_tbl=add_tbl, payoffs=payoffs)
                for t in TARGET_NAMES:
                    rel = abs(est[t] - exact_base[t]) / max(exact_base[t], 1e-15)
                    errs_by_target[t].append(rel)
            for t in TARGET_NAMES:
                arr = np.array(errs_by_target[t], dtype=np.float64)
                convergence[m_name][t].append({
                    "queries": int(budget),
                    "median_rel_err": float(np.median(arr)),
                    "q25_rel_err": float(np.percentile(arr, 25)),
                    "q75_rel_err": float(np.percentile(arr, 75)),
                    "rmse_rel": float(np.sqrt(np.mean(arr**2))),
                })

        # Quantum IQAE at matched oracle-query budget
        for t in TARGET_NAMES:
            scale = _target_scale(cfg_base, t, payoffs)
            true_amp = exact_base[t] / scale
            rel_errs = []
            used_queries = []
            max_ks = []
            for s in range(n_seeds):
                res = run_iqae(
                    true_amplitude=true_amp,
                    scale_factor=scale,
                    epsilon=1e-9,
                    alpha=0.05,
                    shots_per_round=24,
                    max_queries=budget,
                    seed=2000 + s,
                )
                rel = abs(res.scaled_estimate - exact_base[t]) / max(exact_base[t], 1e-15)
                rel_errs.append(rel)
                used_queries.append(res.oracle_queries)
                max_ks.append(res.max_grover_power)
            arr = np.array(rel_errs, dtype=np.float64)
            convergence["iqae"][t].append({
                "queries": int(round(float(np.median(used_queries)))),
                "budget_cap": int(budget),
                "median_rel_err": float(np.median(arr)),
                "q25_rel_err": float(np.percentile(arr, 25)),
                "q75_rel_err": float(np.percentile(arr, 75)),
                "rmse_rel": float(np.sqrt(np.mean(arr**2))),
                "median_max_k": int(round(float(np.median(max_ks)))),
            })

    # 3. Direct Qiskit statevector-circuit verification + shot-based IQAE on adb-base targets
    qiskit_checks = {}
    for t in TARGET_NAMES:
        scale = _target_scale(cfg_base, t, payoffs)
        norm_f = payoffs[t] / scale
        diff = verify_circuit_vs_grover_formula(p_term, norm_f, max_k=3)
        a_op, obj_q = build_adb_amplitude_operator(p_term, norm_f)
        q_op = build_grover_iterate(a_op, obj_q)
        res = run_iqae(
            true_amplitude=exact_base[t] / scale,
            scale_factor=scale,
            epsilon=max(1e-7, 0.015 * (exact_base[t] / scale)),
            alpha=0.05,
            shots_per_round=32,
            max_queries=8000,
            seed=42,
            circuit_ops=(a_op, q_op),
        )
        qiskit_checks[t] = {
            "exact": exact_base[t],
            "iqae_estimate": res.scaled_estimate,
            "iqae_ci_low": res.scaled_ci_low,
            "iqae_ci_high": res.scaled_ci_high,
            "rel_err": abs(res.scaled_estimate - exact_base[t]) / max(exact_base[t], 1e-15),
            "oracle_queries": res.oracle_queries,
            "max_grover_power": res.max_grover_power,
            "statevector_formula_max_diff": diff,
        }

    # 4. Fixed-budget (4096 queries) comparison across all 5 ADB scenarios
    all_scenario_4k = {}
    for s_name, cfg in SCENARIOS.items():
        pa = annual_state_distribution(cfg)
        pf = state_payoffs(cfg)
        ex = scenario_summary[s_name]["exact"]
        all_scenario_4k[s_name] = {}
        for m_name, fn in methods.items():
            errs = {t: [] for t in TARGET_NAMES}
            for s in range(15):
                est = fn(cfg, n_paths=4096, seed=3000 + s, p_ann=pa, add_tbl=add_tbl, payoffs=pf)
                for t in TARGET_NAMES:
                    errs[t].append(abs(est[t] - ex[t]) / max(ex[t], 1e-15))
            all_scenario_4k[s_name][m_name] = {t: float(np.median(errs[t])) for t in TARGET_NAMES}
        iqae_errs = {}
        for t in TARGET_NAMES:
            scale = _target_scale(cfg, t, pf)
            vals = []
            for s in range(15):
                res = run_iqae(ex[t] / scale, scale_factor=scale, epsilon=1e-9, alpha=0.05, shots_per_round=24, max_queries=4096, seed=4000 + s)
                vals.append(abs(res.scaled_estimate - ex[t]) / max(ex[t], 1e-15))
            iqae_errs[t] = float(np.median(vals))
        all_scenario_4k[s_name]["iqae"] = iqae_errs

    # 5. Noise + Richardson ZNE benchmark on transpiled 8-qubit L > 80m circuit
    norm_exceed = payoffs["term_portfolio_loss_exceedance_probability"]
    noise_grid = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]
    noise_results = run_noisy_zne_benchmark(p_term, norm_exceed, p2q_grid=noise_grid)

    bench_payload = {
        "scenarios_exact_vs_mps": scenario_summary,
        "convergence_adb_base": convergence,
        "qiskit_circuit_verification": qiskit_checks,
        "all_scenarios_4096_queries": all_scenario_4k,
    }
    (out_dir / "benchmark_results.json").write_text(json.dumps(bench_payload, indent=2))
    (out_dir / "noise_results.json").write_text(json.dumps(noise_results, indent=2))
    print("Saved benchmark_results.json and noise_results.json")


if __name__ == "__main__":
    main()
