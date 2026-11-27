from dataclasses import dataclass
import math
import numpy as np
from scipy.stats import beta as beta_dist

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation, UnitaryGate
from qiskit.quantum_info import Operator, Statevector

from tqae.mps_engine import MPS


@dataclass
class IQAEResult:
    estimate: float
    ci_low: float
    ci_high: float
    oracle_queries: int
    total_shots: int
    max_grover_power: int
    rounds: int
    scaled_estimate: float
    scaled_ci_low: float
    scaled_ci_high: float


def _clopper_pearson_ci(successes: int, trials: int, alpha: float) -> tuple[float, float]:
    """Exact Clopper-Pearson confidence interval for a binomial proportion."""
    if trials == 0:
        return 0.0, 1.0
    lo = 0.0 if successes == 0 else float(beta_dist.ppf(alpha / 2.0, successes, trials - successes + 1))
    hi = 1.0 if successes == trials else float(beta_dist.ppf(1.0 - alpha / 2.0, successes + 1, trials - successes))
    return lo, hi


def _find_next_k(k_prev: int, theta_lo: float, theta_hi: float, upper_half_only: bool) -> tuple[int, bool]:
    """Grinko et al. (2021) adaptive schedule selecting the largest safe Grover power k."""
    k_max = int(math.floor(math.pi / (4.0 * max(theta_hi - theta_lo, 1e-12))))
    if k_max <= k_prev:
        return k_prev, upper_half_only

    k_try = k_max
    while k_try >= max(1, 2 * k_prev):
        k_mult = 2 * k_try + 1
        span = k_mult * (theta_hi - theta_lo)
        if span < math.pi / 2.0:
            lo_mod = (k_mult * theta_lo) % math.pi
            hi_mod = lo_mod + span
            if hi_mod <= math.pi / 2.0:
                return k_try, True
            if lo_mod >= math.pi / 2.0 and hi_mod <= math.pi:
                return k_try, False
        k_try -= 1

    return k_prev, upper_half_only


def build_adb_amplitude_operator(probs: np.ndarray, norm_payoff: np.ndarray) -> tuple[QuantumCircuit, int]:
    """Build the 8-qubit operator A on 7 state + 1 objective ancilla qubits.

    Maps |0...0> -> sum_x sqrt(p(x)) |x> (sqrt(1 - f(x)) |0> + sqrt(f(x)) |1>),
    so measuring the objective ancilla (qubit n_state_qubits) yields P(1) = sum_x p(x) f(x).
    """
    n_states = len(probs)
    n_state_qubits = int(math.ceil(math.log2(n_states)))
    dim_state = 1 << n_state_qubits

    p_pad = np.zeros(dim_state, dtype=np.float64)
    f_pad = np.zeros(dim_state, dtype=np.float64)
    p_pad[:n_states] = np.maximum(probs, 0.0)
    p_pad /= np.sum(p_pad)
    f_pad[:n_states] = np.clip(norm_payoff, 0.0, 1.0)

    amp0 = np.sqrt(p_pad * (1.0 - f_pad))
    amp1 = np.sqrt(p_pad * f_pad)
    full_amp = np.concatenate([amp0, amp1])
    full_amp /= np.linalg.norm(full_amp)

    n_total = n_state_qubits + 1
    qc = QuantumCircuit(n_total, name="A_adb")
    qc.append(StatePreparation(full_amp), list(range(n_total)))
    return qc, n_state_qubits


def build_grover_iterate(a_op: QuantumCircuit, obj_qubit: int) -> QuantumCircuit:
    """Construct the Grover iterate Q = -A S_0 A^dag S_chi for amplitude estimation."""
    n = a_op.num_qubits
    q_circ = QuantumCircuit(n, name="Q")

    q_circ.z(obj_qubit)
    q_circ.append(a_op.inverse(), list(range(n)))

    q_circ.x(list(range(n)))
    q_circ.h(n - 1)
    q_circ.mcx(list(range(n - 1)), n - 1)
    q_circ.h(n - 1)
    q_circ.x(list(range(n)))

    q_circ.append(a_op, list(range(n)))
    return q_circ


def _pad_isometry_to_unitary(iso: np.ndarray) -> np.ndarray:
    """Extend a tall isometric matrix to a full unitary via Gram-Schmidt completion."""
    rows, cols = iso.shape
    if rows == cols:
        return iso
    q, _ = np.linalg.qr(iso, mode="complete")
    u = q.copy()
    u[:, :cols] = iso
    for j in range(cols, rows):
        v = u[:, j]
        for i in range(j):
            v = v - np.vdot(u[:, i], v) * u[:, i]
        if np.linalg.norm(v) < 1e-12:
            for e_idx in range(rows):
                cand = np.zeros(rows, dtype=np.complex128)
                cand[e_idx] = 1.0
                for i in range(j):
                    cand = cand - np.vdot(u[:, i], cand) * u[:, i]
                if np.linalg.norm(cand) > 1e-8:
                    v = cand
                    break
        u[:, j] = v / np.linalg.norm(v)
    return u


def build_mps_amplitude_circuit(prob_mps: MPS, max_bond_circuit: int = 4) -> QuantumCircuit:
    """Compile an n-country MPS into a linear-depth sequential isometric quantum circuit.

    Each country's 10 local states map to 4 physical qubits. Following Schon et al. (PRL 2005),
    a bond-dimension chi MPS compiles into n sequential (4 + ceil(log2 chi))-qubit unitaries,
    scaling linearly O(n) in depth rather than exponentially O(2^(4n)).
    """
    n = prob_mps.n_sites
    phys_qubits = 4
    phys_dim = 1 << phys_qubits
    bond_qubits = max(1, int(math.ceil(math.log2(max(2, max_bond_circuit)))))
    bond_dim = 1 << bond_qubits

    cores = [c.copy() for c in prob_mps.compress(max_bond=max_bond_circuit).cores]
    for i in range(n - 1, 0, -1):
        cl, d, cr = cores[i].shape
        u, s, vt = np.linalg.svd(cores[i].reshape(cl, d * cr), full_matrices=False)
        cores[i] = vt.reshape(len(s), d, cr)
        cores[i - 1] = np.tensordot(cores[i - 1], u * s[None, :], axes=([2], [0]))

    nrm = np.linalg.norm(cores[0])
    if nrm > 0:
        cores[0] = cores[0] / nrm

    total_qubits = n * phys_qubits + bond_qubits
    qc = QuantumCircuit(total_qubits, name=f"MPS_Prep_n{n}")
    bond_regs = list(range(n * phys_qubits, total_qubits))

    for i in range(n):
        cl, d, cr = cores[i].shape
        site_regs = list(range(i * phys_qubits, (i + 1) * phys_qubits))
        full_dim = phys_dim * bond_dim
        iso_cols = 1 if i == 0 else bond_dim
        mat = np.zeros((full_dim, iso_cols), dtype=np.complex128)
        for l_idx in range(min(cl, iso_cols)):
            for s_idx in range(d):
                if i < n - 1:
                    for r_idx in range(min(cr, bond_dim)):
                        mat[s_idx * bond_dim + r_idx, l_idx] = cores[i][l_idx, s_idx, r_idx]
                else:
                    mat[s_idx * bond_dim, l_idx] = cores[i][l_idx, s_idx, 0]

        q_iso, _ = np.linalg.qr(mat, mode="reduced")
        if i == 0 and np.linalg.norm(mat[:, 0]) > 0:
            q_iso[:, 0] = mat[:, 0] / np.linalg.norm(mat[:, 0])
        unitary = _pad_isometry_to_unitary(q_iso)
        qc.append(UnitaryGate(unitary, label=f"U_site{i}"), bond_regs + site_regs)

    return qc


def circuit_ancilla_prob(a_op: QuantumCircuit, q_op: QuantumCircuit, k: int) -> float:
    """Compute exact P(obj_qubit = 1) for Q^k A |0> from Qiskit Statevector and Operator."""
    psi0 = Statevector.from_instruction(a_op).data
    if k == 0:
        sv = psi0
    else:
        q_mat = Operator(q_op).data
        sv = np.linalg.matrix_power(q_mat, k) @ psi0
    half = len(sv) // 2
    return float(np.sum(np.abs(sv[half:]) ** 2))


def verify_circuit_vs_grover_formula(probs: np.ndarray, norm_payoff: np.ndarray, max_k: int = 4) -> float:
    """Verify Qiskit Statevector probabilities of Q^k A |0> match sin^2((2k+1)*theta)."""
    a_op, obj_qubit = build_adb_amplitude_operator(probs, norm_payoff)
    q_op = build_grover_iterate(a_op, obj_qubit)

    a_true = float(np.dot(probs, norm_payoff))
    theta = math.asin(math.sqrt(np.clip(a_true, 0.0, 1.0)))

    max_diff = 0.0
    for k in range(max_k + 1):
        p_circ = circuit_ancilla_prob(a_op, q_op, k)
        p_formula = math.sin((2 * k + 1) * theta) ** 2
        max_diff = max(max_diff, abs(p_circ - p_formula))
    return max_diff


def run_iqae(
    true_amplitude: float,
    scale_factor: float = 1.0,
    epsilon: float = 0.005,
    alpha: float = 0.05,
    shots_per_round: int = 32,
    max_queries: int = 50_000,
    seed: int = 0,
    circuit_ops: tuple[QuantumCircuit, QuantumCircuit] | None = None,
) -> IQAEResult:
    """Run Iterative Quantum Amplitude Estimation (Grinko et al. 2021).

    When `circuit_ops=(a_op, q_op)` is supplied, each round evaluates the actual Qiskit
    statevector of Q^k A |0> and draws binomial shots from the resulting Born distribution.
    """
    rng = np.random.default_rng(seed)
    a_true = float(np.clip(true_amplitude, 0.0, 1.0))
    theta_true = math.asin(math.sqrt(a_true))

    theta_lo = 0.0
    theta_hi = math.pi / 2.0
    k = 0
    upper_half = True

    total_queries = 0
    total_shots = 0
    max_k = 0
    rounds = 0
    alpha_round = alpha / 40.0

    cur_k = -1
    cur_succ = 0
    cur_trials = 0
    prob_cache: dict[int, float] = {}
    cached_psi0: np.ndarray | None = None
    cached_qmat: np.ndarray | None = None
    if circuit_ops is not None:
        cached_psi0 = Statevector.from_instruction(circuit_ops[0]).data
        cached_qmat = Operator(circuit_ops[1]).data

    while total_queries < max_queries:
        rounds += 1
        if k != cur_k:
            cur_k = k
            cur_succ = 0
            cur_trials = 0

        cost_per_shot = 2 * k + 1
        n_shots = shots_per_round
        if total_queries + n_shots * cost_per_shot > max_queries:
            n_shots = (max_queries - total_queries) // cost_per_shot
            if n_shots <= 0:
                break

        if circuit_ops is not None and cached_psi0 is not None and cached_qmat is not None:
            if k not in prob_cache:
                sv = cached_psi0 if k == 0 else np.linalg.matrix_power(cached_qmat, k) @ cached_psi0
                half = len(sv) // 2
                prob_cache[k] = float(np.sum(np.abs(sv[half:]) ** 2))
            p_one = prob_cache[k]
        else:
            p_one = math.sin((2 * k + 1) * theta_true) ** 2

        succ = int(rng.binomial(n_shots, np.clip(p_one, 0.0, 1.0)))
        cur_succ += succ
        cur_trials += n_shots
        total_shots += n_shots
        total_queries += n_shots * cost_per_shot
        max_k = max(max_k, k)

        p_lo, p_hi = _clopper_pearson_ci(cur_succ, cur_trials, alpha_round)

        if k == 0:
            new_lo = math.asin(math.sqrt(max(0.0, p_lo)))
            new_hi = math.asin(math.sqrt(min(1.0, p_hi)))
        else:
            k_mult = 2 * k + 1
            base_angle = k_mult * theta_lo
            period_idx = int(math.floor(base_angle / math.pi))
            if upper_half:
                ang_lo = period_idx * math.pi + math.asin(math.sqrt(max(0.0, p_lo)))
                ang_hi = period_idx * math.pi + math.asin(math.sqrt(min(1.0, p_hi)))
            else:
                ang_lo = (period_idx + 1) * math.pi - math.asin(math.sqrt(min(1.0, p_hi)))
                ang_hi = (period_idx + 1) * math.pi - math.asin(math.sqrt(max(0.0, p_lo)))
            new_lo = ang_lo / k_mult
            new_hi = ang_hi / k_mult

        theta_lo = max(theta_lo, new_lo)
        theta_hi = min(theta_hi, new_hi)
        if theta_lo > theta_hi:
            mid = 0.5 * (new_lo + new_hi)
            theta_lo = max(0.0, mid - 1e-7)
            theta_hi = min(math.pi / 2.0, mid + 1e-7)

        a_lo = math.sin(theta_lo) ** 2
        a_hi = math.sin(theta_hi) ** 2
        if 0.5 * (a_hi - a_lo) <= epsilon:
            break

        k, upper_half = _find_next_k(k, theta_lo, theta_hi, upper_half)

    a_lo = math.sin(theta_lo) ** 2
    a_hi = math.sin(theta_hi) ** 2
    a_est = 0.5 * (a_lo + a_hi)

    return IQAEResult(
        estimate=a_est,
        ci_low=a_lo,
        ci_high=a_hi,
        oracle_queries=total_queries,
        total_shots=total_shots,
        max_grover_power=max_k,
        rounds=rounds,
        scaled_estimate=a_est * scale_factor,
        scaled_ci_low=a_lo * scale_factor,
        scaled_ci_high=a_hi * scale_factor,
    )


def _apply_1q_unitary_dm(rho: np.ndarray, u: np.ndarray, q: int, n: int) -> np.ndarray:
    """Apply single-qubit unitary u to qubit q of an n-qubit density matrix."""
    axis_ket = n - 1 - q
    axis_bra = 2 * n - 1 - q
    shape = (2,) * (2 * n)
    t = rho.reshape(shape)
    t = np.tensordot(u, t, axes=([1], [axis_ket]))
    t = np.moveaxis(t, 0, axis_ket)
    t = np.tensordot(u.conj(), t, axes=([1], [axis_bra]))
    t = np.moveaxis(t, 0, axis_bra)
    return t.reshape(1 << n, 1 << n)


def _apply_2q_cx_dm(rho: np.ndarray, ctrl: int, tgt: int, n: int) -> np.ndarray:
    """Apply CNOT(ctrl -> tgt) to an n-qubit density matrix by index permutation."""
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int64)
    mask_ctrl = 1 << ctrl
    mask_tgt = 1 << tgt
    perm = np.where((idx & mask_ctrl) != 0, idx ^ mask_tgt, idx)
    return rho[np.ix_(perm, perm)]


def _apply_2q_depolarizing_dm(rho: np.ndarray, q0: int, q1: int, p: float, n: int) -> np.ndarray:
    """Exact 2-qubit depolarizing channel on (q0, q1) with error probability p."""
    if p <= 0.0:
        return rho
    lam = min(1.0, (16.0 / 15.0) * p)
    ax0_k, ax1_k = n - 1 - q0, n - 1 - q1
    ax0_b, ax1_b = 2 * n - 1 - q0, 2 * n - 1 - q1
    t = rho.reshape((2,) * (2 * n))
    # Trace out (q0, q1) and replace with I_4 / 4
    tr = np.trace(t, axis1=ax0_k, axis2=ax0_b)
    # Adjust remaining axes after tracing ax0_k and ax0_b
    a1_k = ax1_k - (1 if ax1_k > ax0_k else 0)
    a1_b = ax1_b - 1 - (1 if ax1_b > ax0_b else 0)
    tr = np.trace(tr, axis1=a1_k, axis2=a1_b)
    # Re-insert maximally mixed 2-qubit factor I_4 / 4
    eye2 = np.eye(2, dtype=np.complex128) * 0.5
    mixed = np.tensordot(tr, eye2, axes=0)
    mixed = np.tensordot(mixed, eye2, axes=0)
    # Move inserted axes back to (ax0_k, ax0_b, ax1_k, ax1_b)
    rem_axes = [a for a in range(2 * n) if a not in (ax0_k, ax0_b, ax1_k, ax1_b)]
    cur_order = rem_axes + [ax0_k, ax0_b, ax1_k, ax1_b]
    inv_perm = np.argsort(cur_order)
    mixed = np.transpose(mixed, inv_perm).reshape(1 << n, 1 << n)
    return (1.0 - lam) * rho + lam * mixed


def _apply_1q_depolarizing_dm(rho: np.ndarray, q: int, p: float, n: int) -> np.ndarray:
    """Exact 1-qubit depolarizing channel on qubit q with error probability p."""
    if p <= 0.0:
        return rho
    lam = min(1.0, (4.0 / 3.0) * p)
    ax_k, ax_b = n - 1 - q, 2 * n - 1 - q
    t = rho.reshape((2,) * (2 * n))
    tr = np.trace(t, axis1=ax_k, axis2=ax_b)
    eye2 = np.eye(2, dtype=np.complex128) * 0.5
    mixed = np.tensordot(tr, eye2, axes=0)
    rem_axes = [a for a in range(2 * n) if a not in (ax_k, ax_b)]
    cur_order = rem_axes + [ax_k, ax_b]
    mixed = np.transpose(mixed, np.argsort(cur_order)).reshape(1 << n, 1 << n)
    return (1.0 - lam) * rho + lam * mixed


def simulate_noisy_circuit_exact(tqc: QuantumCircuit, obj_qubit: int, p2q: float, noise_scale: float = 1.0) -> float:
    """Exact gate-by-gate density-matrix simulation of a transpiled Qiskit circuit under depolarizing + readout noise."""
    n = tqc.num_qubits
    dim = 1 << n
    rho = np.zeros((dim, dim), dtype=np.complex128)
    rho[0, 0] = 1.0

    p1 = min(0.75, 0.1 * p2q * noise_scale)
    p2 = min(0.75, p2q * noise_scale)
    p_ro = min(0.25, 2.0 * p2q)

    qubit_index = {q: i for i, q in enumerate(tqc.qubits)}
    for inst in tqc.data:
        op = inst.operation
        name = op.name
        if name in ("barrier", "measure"):
            continue
        qargs = [qubit_index[q] for q in inst.qubits]
        if name == "cx":
            rho = _apply_2q_cx_dm(rho, qargs[0], qargs[1], n)
            rho = _apply_2q_depolarizing_dm(rho, qargs[0], qargs[1], p2, n)
        elif len(qargs) == 1:
            u = Operator(op).data
            rho = _apply_1q_unitary_dm(rho, u, qargs[0], n)
            rho = _apply_1q_depolarizing_dm(rho, qargs[0], p1, n)

    diag = np.real(np.diag(rho))
    mask = (np.arange(dim) & (1 << obj_qubit)) != 0
    p1_raw = float(np.sum(diag[mask]))
    return p1_raw * (1.0 - p_ro) + (1.0 - p1_raw) * p_ro


def run_noisy_zne_benchmark(
    probs: np.ndarray,
    norm_payoff: np.ndarray,
    p2q_grid: list[float],
    seed: int = 7,
) -> list[dict]:
    """Evaluate exact noisy readout of the transpiled 8-qubit ADB circuits (k=0 and k=1) with Richardson ZNE."""
    a_op, obj_qubit = build_adb_amplitude_operator(probs, norm_payoff)
    q_op = build_grover_iterate(a_op, obj_qubit)
    true_a = float(np.dot(probs, norm_payoff))
    theta = math.asin(math.sqrt(np.clip(true_a, 0.0, 1.0)))
    true_p_k1 = math.sin(3.0 * theta) ** 2

    qc_k0 = QuantumCircuit(a_op.num_qubits)
    qc_k0.append(a_op, list(range(a_op.num_qubits)))

    qc_k1 = QuantumCircuit(a_op.num_qubits)
    qc_k1.append(a_op, list(range(a_op.num_qubits)))
    qc_k1.append(q_op, list(range(a_op.num_qubits)))

    basis = ["rz", "sx", "x", "cx"]
    t_k0 = transpile(qc_k0, basis_gates=basis, optimization_level=3, seed_transpiler=seed)
    t_k1 = transpile(qc_k1, basis_gates=basis, optimization_level=3, seed_transpiler=seed)
    cx_k0 = int(t_k0.count_ops().get("cx", 0))
    cx_k1 = int(t_k1.count_ops().get("cx", 0))

    results = []
    for p2q in p2q_grid:
        p0_s1 = simulate_noisy_circuit_exact(t_k0, obj_qubit, p2q, noise_scale=1.0)
        p0_s3 = simulate_noisy_circuit_exact(t_k0, obj_qubit, p2q, noise_scale=3.0)
        p0_zne = float(np.clip(1.5 * p0_s1 - 0.5 * p0_s3, 0.0, 1.0))

        p1_s1 = simulate_noisy_circuit_exact(t_k1, obj_qubit, p2q, noise_scale=1.0)
        p1_s3 = simulate_noisy_circuit_exact(t_k1, obj_qubit, p2q, noise_scale=3.0)
        p1_zne = float(np.clip(1.5 * p1_s1 - 0.5 * p1_s3, 0.0, 1.0))

        results.append({
            "p2q": p2q,
            "true_k0": true_a,
            "noisy_k0": p0_s1,
            "zne_k0": p0_zne,
            "err_k0_raw": abs(p0_s1 - true_a),
            "err_k0_zne": abs(p0_zne - true_a),
            "true_k1": true_p_k1,
            "noisy_k1": p1_s1,
            "zne_k1": p1_zne,
            "err_k1_raw": abs(p1_s1 - true_p_k1),
            "err_k1_zne": abs(p1_zne - true_p_k1),
            "cx_k0": cx_k0,
            "cx_k1": cx_k1,
        })
    return results
