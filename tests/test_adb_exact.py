import unittest
import numpy as np

from tqae.adb_model import (
    SCENARIOS,
    TARGET_NAMES,
    annual_state_distribution,
    convolve_term_distribution,
    exact_scenario_targets,
    state_payoffs,
)
from tqae.mps_engine import (
    adb_scenario_to_pool,
    evaluate_pool_targets_mps,
    solve_pool_mps,
)
from tqae.quantum_iqae import verify_circuit_vs_grover_formula


# Published Table 5 reference values from ADB Quantum Innovation Challenge Brief.pdf
ADB_TABLE_5 = {
    "adb-base": {
        "term_expected_principal_loss_usd": (10.06e6, 0.01e6),
        "term_joint_attachment_probability": (0.04414, 1e-5),
        "term_portfolio_loss_exceedance_probability": (0.01205, 1e-5),
        "term_portfolio_stop_loss_usd": (282355.0, 2.0),
        "term_both_bonds_exhausted_probability": (0.000032, 1e-6),
    },
    "adb-independent": {
        "term_expected_principal_loss_usd": (10.06e6, 0.01e6),
        "term_joint_attachment_probability": (0.02716, 1e-5),
        "term_portfolio_loss_exceedance_probability": (0.00719, 1e-5),
        "term_portfolio_stop_loss_usd": (171266.0, 2.0),
        "term_both_bonds_exhausted_probability": (0.000004, 1e-6),
    },
    "adb-common-shock": {
        "term_expected_principal_loss_usd": (10.06e6, 0.01e6),
        "term_joint_attachment_probability": (0.05053, 1e-5),
        "term_portfolio_loss_exceedance_probability": (0.01607, 1e-5),
        "term_portfolio_stop_loss_usd": (385043.0, 2.0),
        "term_both_bonds_exhausted_probability": (0.000044, 1e-6),
    },
    "adb-rain-stress": {
        "term_expected_principal_loss_usd": (11.17e6, 0.01e6),
        "term_joint_attachment_probability": (0.07046, 1e-5),
        "term_portfolio_loss_exceedance_probability": (0.01322, 1e-5),
        "term_portfolio_stop_loss_usd": (306286.0, 2.0),
        "term_both_bonds_exhausted_probability": (0.000069, 1e-6),
    },
    "adb-rain-cover": {
        "term_expected_principal_loss_usd": (9.97e6, 0.01e6),
        "term_joint_attachment_probability": (0.04414, 1e-5),
        "term_portfolio_loss_exceedance_probability": (0.00700, 1e-5),
        "term_portfolio_stop_loss_usd": (170927.0, 2.0),
        "term_both_bonds_exhausted_probability": (0.000032, 1e-6),
    },
}


class TestADBBenchmark(unittest.TestCase):
    def test_exact_matches_table5(self):
        for scen_name, cfg in SCENARIOS.items():
            got = exact_scenario_targets(cfg)
            for target, (expected, tol) in ADB_TABLE_5[scen_name].items():
                self.assertAlmostEqual(
                    got[target],
                    expected,
                    delta=tol,
                    msg=f"Mismatch on {scen_name}/{target}: got {got[target]}, expected {expected}",
                )

    def test_mps_matches_exact_all_scenarios(self):
        for scen_name, cfg in SCENARIOS.items():
            ex = exact_scenario_targets(cfg)
            pool = adb_scenario_to_pool(cfg)
            mps = solve_pool_mps(pool, max_bond=20)
            got = evaluate_pool_targets_mps(mps, pool)
            for target in TARGET_NAMES:
                rel = abs(got[target] - ex[target]) / max(ex[target], 1e-15)
                self.assertLess(rel, 1e-9, msg=f"MPS relative error too large on {scen_name}/{target}: {rel}")

    def test_mps_year_convolution_matches_exact(self):
        cfg = SCENARIOS["adb-base"]
        ex = exact_scenario_targets(cfg)
        pool = adb_scenario_to_pool(cfg)
        mps = solve_pool_mps(pool, max_bond=20, use_year_convolution=True)
        got = evaluate_pool_targets_mps(mps, pool)
        for target in TARGET_NAMES:
            rel = abs(got[target] - ex[target]) / max(ex[target], 1e-15)
            self.assertLess(rel, 1e-9)

    def test_qiskit_grover_circuit_identity(self):
        cfg = SCENARIOS["adb-base"]
        p_term = convolve_term_distribution(annual_state_distribution(cfg))
        norm_f = state_payoffs(cfg)["term_portfolio_loss_exceedance_probability"]
        diff = verify_circuit_vs_grover_formula(p_term, norm_f, max_k=3)
        self.assertLess(diff, 1e-11)


if __name__ == "__main__":
    unittest.main()
