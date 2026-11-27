import math
import numpy as np
from qiskit import transpile

from tqae.adb_model import SCENARIOS, annual_state_distribution, convolve_term_distribution, state_payoffs
from tqae.quantum_iqae import build_adb_amplitude_operator, build_grover_iterate


def measure_adb_circuit_resources(target_name: str = "term_portfolio_loss_exceedance_probability") -> dict:
    """Transpile the exact 8-qubit ADB circuits and measure real gate counts and depths."""
    cfg = SCENARIOS["adb-base"]
    p_term = convolve_term_distribution(annual_state_distribution(cfg))
    payoffs = state_payoffs(cfg)
    raw = payoffs[target_name]
    max_val = float(np.max(raw))
    norm_f = raw / max_val if max_val > 0 else raw

    a_op, obj_qubit = build_adb_amplitude_operator(p_term, norm_f)
    q_op = build_grover_iterate(a_op, obj_qubit)

    sc_basis = ["rz", "sx", "x", "cx"]
    ion_basis = ["rx", "ry", "rz", "rzz"]

    a_sc = transpile(a_op, basis_gates=sc_basis, optimization_level=3, seed_transpiler=7)
    q_sc = transpile(q_op, basis_gates=sc_basis, optimization_level=3, seed_transpiler=7)
    a_ion = transpile(a_op, basis_gates=ion_basis, optimization_level=3, seed_transpiler=7)
    q_ion = transpile(q_op, basis_gates=ion_basis, optimization_level=3, seed_transpiler=7)

    return {
        "target": target_name,
        "qubits_total": a_op.num_qubits,
        "state_qubits": a_op.num_qubits - 1,
        "ancilla_qubits": 1,
        "superconducting": {
            "A_cx": int(a_sc.count_ops().get("cx", 0)),
            "A_1q": int(sum(a_sc.count_ops().get(g, 0) for g in ("rz", "sx", "x"))),
            "A_depth": int(a_sc.depth()),
            "Q_cx": int(q_sc.count_ops().get("cx", 0)),
            "Q_1q": int(sum(q_sc.count_ops().get(g, 0) for g in ("rz", "sx", "x"))),
            "Q_depth": int(q_sc.depth()),
        },
        "trapped_ion": {
            "A_rzz": int(a_ion.count_ops().get("rzz", 0)),
            "A_1q": int(sum(a_ion.count_ops().get(g, 0) for g in ("rx", "ry", "rz"))),
            "A_depth": int(a_ion.depth()),
            "Q_rzz": int(q_ion.count_ops().get("rzz", 0)),
            "Q_1q": int(sum(q_ion.count_ops().get(g, 0) for g in ("rx", "ry", "rz"))),
            "Q_depth": int(q_ion.depth()),
        },
    }


def estimate_multicountry_quantum_resources(
    n_countries_list: list[int],
    bond_dim: int = 8,
    target_prob: float = 0.01,
    rel_error: float = 0.01,
) -> list[dict]:
    """Analytical + Qiskit-anchored resource scaling for n-country MPS-IQAE vs dense QAE.

    Each country uses 4 physical qubits (encoding 5 eq x 2 rain = 10 states).
    MPS state preparation compiles bond dimension chi into n sequential unitaries
    on (4 + ceil(log2 chi)) qubits, giving linear O(n * chi^2) 2-qubit gates instead
    of O(2^(4n)) for dense amplitude loading.
    """
    bond_qubits = int(math.ceil(math.log2(max(2, bond_dim))))
    # Empirical two-qubit gate count for a (4 + bond_qubits)-qubit isometric synthesis
    # via Quantum Shannon Decomposition: ~ (23/48) * 4^(k) CNOTs per k-qubit unitary,
    # reduced by ~4x for isometry (only bond_dim input columns active).
    k_site = 4 + bond_qubits
    cnot_per_mps_site = int(round((23.0 / 48.0) * (4**k_site) * (bond_dim / (2**k_site))))

    # Portfolio threshold comparator + stop-loss rotation oracle: O(n * b) where b=6 loss bits
    # Draper/Cuccaro adder network across n countries: ~32 * 6 * n CNOTs
    cnot_per_country_oracle = 192

    # Required Grover power k_max for relative error eps on target probability p:
    # delta_p / p ~ 2 / (sqrt(p) * Q_eff) => k_max ~ 1 / (eps * sqrt(p))
    k_max = max(1, int(math.ceil(1.0 / (rel_error * math.sqrt(max(target_prob, 1e-8))))))
    iqae_total_queries = int(math.ceil(4.5 * k_max))
    mc_samples_same_acc = int(math.ceil((1.96**2) * (1.0 - target_prob) / (target_prob * rel_error**2)))

    rows = []
    for n in n_countries_list:
        state_qubits = 4 * n
        work_qubits = bond_qubits + 6 + 1  # bond register + loss accumulator + objective ancilla
        total_qubits = state_qubits + work_qubits

        a_cnot_mps = n * cnot_per_mps_site + n * cnot_per_country_oracle
        q_cnot_mps = 2 * a_cnot_mps + 8 * total_qubits  # A + A^dag + reflection S_0

        # Dense state prep baseline: ~2^(4n + 1) CNOTs
        log10_dense_cnot = (4 * n + 1) * math.log10(2.0)

        # Max coherent circuit 2Q gates at peak IQAE round k_max
        peak_2q_gates = a_cnot_mps + k_max * q_cnot_mps
        required_2q_fidelity = max(0.0, 1.0 - 0.1 / max(1, peak_2q_gates))

        rows.append({
            "n_countries": n,
            "state_space_log10": n,
            "logical_qubits": total_qubits,
            "mps_A_2q_gates": int(a_cnot_mps),
            "mps_Q_2q_gates": int(q_cnot_mps),
            "dense_A_2q_log10": round(log10_dense_cnot, 2),
            "k_max_1pct": int(k_max),
            "iqae_queries_1pct": int(iqae_total_queries),
            "mc_queries_1pct": int(mc_samples_same_acc),
            "peak_circuit_2q_gates": int(peak_2q_gates),
            "required_2q_error_rate": 0.1 / max(1, peak_2q_gates),
            "target_hardware": (
                "Trapped-ion NISQ / early FT (IonQ Forte, Quantinuum H2)"
                if total_qubits <= 32
                else "Early fault-tolerant (Quantinuum Helios / QuEra logical)"
            ),
        })
    return rows
