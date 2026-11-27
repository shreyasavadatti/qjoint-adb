import json
from pathlib import Path
import time
import numpy as np

from tqae.adb_model import SCENARIOS
from tqae.mps_engine import (
    adb_scenario_to_pool,
    build_regional_scaling_pool,
    evaluate_pool_targets_mps,
    portfolio_loss_pmf_dft,
    solve_pool_mps,
)
from tqae.resources import (
    estimate_multicountry_quantum_resources,
    measure_adb_circuit_resources,
)


def _mc_regional_check(pool, n_paths: int = 100_000, seed: int = 123) -> dict[str, float]:
    """Direct continuous-time Poisson MC check for multi-country pools to cross-verify MPS."""
    rng = np.random.default_rng(seed)
    n = len(pool.countries)
    eq_shared = np.zeros(n)
    rn_shared = np.zeros(n)
    for cl in pool.clusters:
        for idx in cl.countries:
            eq_shared[idx] += cl.eq_rate
            rn_shared[idx] += cl.rain_rate

    eq_steps = np.zeros((n_paths, n), dtype=np.int64)
    rn_hits = np.zeros((n_paths, n), dtype=np.int64)

    # Idiosyncratic arrivals over 3-year horizon
    for i, c in enumerate(pool.countries):
        r_eq = max(0.0, c.eq_total_rate - eq_shared[i]) * pool.years
        counts = rng.poisson(r_eq, size=n_paths)
        nz = np.where(counts > 0)[0]
        for idx in nz:
            draws = rng.choice(np.arange(1, 5), size=int(counts[idx]), p=c.eq_weights)
            eq_steps[idx, i] += int(np.sum(draws))
        r_rn = max(0.0, c.rain_rate - rn_shared[i]) * pool.years
        rn_hits[:, i] += (rng.poisson(r_rn, size=n_paths) > 0).astype(np.int64)

    # Shared-shock cluster arrivals over 3-year horizon
    for cl in pool.clusters:
        if cl.eq_rate > 0:
            counts = rng.poisson(cl.eq_rate * pool.years, size=n_paths)
            nz = np.where(counts > 0)[0]
            for idx in nz:
                k_ev = int(counts[idx])
                for c_idx in cl.countries:
                    draws = rng.choice(np.arange(1, 5), size=k_ev, p=pool.countries[c_idx].eq_weights)
                    eq_steps[idx, c_idx] += int(np.sum(draws))
        if cl.rain_rate > 0:
            hits = (rng.poisson(cl.rain_rate * pool.years, size=n_paths) > 0).astype(np.int64)
            for c_idx in cl.countries:
                rn_hits[:, c_idx] += hits

    eq_steps = np.minimum(eq_steps, 4)
    rn_hits = np.minimum(rn_hits, 1)

    eq_limits = np.array([c.eq_limit_usd for c in pool.countries])
    rn_limits = np.array([c.rain_limit_usd for c in pool.countries])
    losses = eq_steps * (eq_limits / 4.0) + rn_hits * rn_limits
    total = np.sum(losses, axis=1)
    n_attach = np.sum(losses > 0.0, axis=1)

    return {
        "term_expected_principal_loss_usd": float(np.mean(total)),
        "term_joint_attachment_probability": float(np.mean(n_attach >= 2)),
        "term_portfolio_loss_exceedance_probability": float(np.mean(total > pool.threshold_usd)),
        "term_portfolio_stop_loss_usd": float(np.mean(np.maximum(total - pool.threshold_usd, 0.0))),
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Multi-country scaling (n = 2..20)
    n_list = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
    scaling_rows = []
    for n in n_list:
        pool = build_regional_scaling_pool(n)
        # Also evaluate a realistic regional reinsurance tranche at 25% of total pool principal
        t0 = time.perf_counter()
        mps = solve_pool_mps(pool, max_bond=16)
        res = evaluate_pool_targets_mps(mps, pool)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        grid, pmf = portfolio_loss_pmf_dft(mps, pool)
        tranche_25 = 0.25 * 80_000_000.0 * n
        p_tranche_25 = float(np.sum(pmf[grid > tranche_25 + 1e-6]))
        sl_tranche_25 = float(np.sum(pmf * np.maximum(grid - tranche_25, 0.0)))

        # Cross-verify MPS at n=4 and n=8 against direct continuous-time MC
        mc_check = None
        if n in (4, 8):
            mc_check = _mc_regional_check(pool, n_paths=100_000, seed=77 + n)

        scaling_rows.append({
            "n_countries": n,
            "state_space_log10": n,
            "mps_runtime_ms": round(dt_ms, 2),
            "mps_max_bond": res["max_bond_dim"],
            "total_principal_usd": 80_000_000.0 * n,
            "expected_loss_usd": res["term_expected_principal_loss_usd"],
            "joint_attachment_prob": res["term_joint_attachment_probability"],
            "p_exceed_50pct": res["term_portfolio_loss_exceedance_probability"],
            "stop_loss_50pct_usd": res["term_portfolio_stop_loss_usd"],
            "p_exceed_25pct": p_tranche_25,
            "stop_loss_25pct_usd": sl_tranche_25,
            "stop_loss_25pct_bps": 10_000.0 * sl_tranche_25 / (80_000_000.0 * n),
            "all_exhausted_prob": res["term_both_bonds_exhausted_probability"],
            "mc_100k_cross_check": mc_check,
        })

    # 2. Bond-dimension convergence study at n = 10 countries
    pool_10 = build_regional_scaling_pool(10)
    ref_mps = solve_pool_mps(pool_10, max_bond=32, tol=1e-14)
    ref_vals = evaluate_pool_targets_mps(ref_mps, pool_10)
    bond_study = []
    for chi in [2, 4, 6, 8, 12, 16]:
        t0 = time.perf_counter()
        m = solve_pool_mps(pool_10, max_bond=chi, tol=1e-14)
        v = evaluate_pool_targets_mps(m, pool_10)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        rel_el = abs(v["term_expected_principal_loss_usd"] - ref_vals["term_expected_principal_loss_usd"]) / ref_vals["term_expected_principal_loss_usd"]
        rel_ja = abs(v["term_joint_attachment_probability"] - ref_vals["term_joint_attachment_probability"]) / ref_vals["term_joint_attachment_probability"]
        rel_sl = abs(v["term_portfolio_stop_loss_usd"] - ref_vals["term_portfolio_stop_loss_usd"]) / max(ref_vals["term_portfolio_stop_loss_usd"], 1e-12)
        bond_study.append({
            "max_bond": chi,
            "actual_bond": v["max_bond_dim"],
            "runtime_ms": round(dt_ms, 2),
            "rel_err_el": rel_el,
            "rel_err_joint_attach": rel_ja,
            "rel_err_stop_loss": rel_sl,
        })

    # 3. Full portfolio loss PMFs for adb-base, adb-independent, adb-common-shock
    pmf_profiles = {}
    for s_name in ("adb-independent", "adb-base", "adb-common-shock", "adb-rain-stress"):
        pool = adb_scenario_to_pool(SCENARIOS[s_name])
        mps = solve_pool_mps(pool, max_bond=20)
        grid, pmf = portfolio_loss_pmf_dft(mps, pool)
        exceed = np.cumsum(pmf[::-1])[::-1]
        pmf_profiles[s_name] = {
            "loss_usd_m": [round(float(x / 1e6), 2) for x in grid],
            "pmf": [float(x) for x in pmf],
            "exceedance": [float(x) for x in exceed],
        }

    # 4. Real Qiskit transpiled circuit metrics + n-country hardware scaling
    adb_hw = measure_adb_circuit_resources("term_portfolio_loss_exceedance_probability")
    adb_hw_stoploss = measure_adb_circuit_resources("term_portfolio_stop_loss_usd")
    multicountry_hw = estimate_multicountry_quantum_resources([2, 4, 5, 8, 10, 15, 20], bond_dim=8, target_prob=0.01205, rel_error=0.01)

    payload = {
        "multicountry_scaling": scaling_rows,
        "bond_convergence_n10": bond_study,
        "adb_loss_pmfs": pmf_profiles,
        "adb_transpiled_hardware_exceedance": adb_hw,
        "adb_transpiled_hardware_stoploss": adb_hw_stoploss,
        "multicountry_quantum_resources": multicountry_hw,
    }
    (out_dir / "scaling_results.json").write_text(json.dumps(payload, indent=2))
    print("Saved scaling_results.json")


if __name__ == "__main__":
    main()
