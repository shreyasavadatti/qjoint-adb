from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm

from tqae.adb_model import (
    COND_KGZ_GIVEN_TJK,
    COND_TJK_GIVEN_KGZ,
    KGZ_EXCEEDANCE,
    RAIN_ANNUAL_PROB,
    TJK_EXCEEDANCE,
    ScenarioConfig,
    implied_compound_poisson_rates,
)


@dataclass(frozen=True)
class CountryHazard:
    name: str
    eq_weights: np.ndarray
    eq_total_rate: float
    rain_rate: float
    eq_limit_usd: float = 70_000_000.0
    rain_limit_usd: float = 10_000_000.0


@dataclass(frozen=True)
class SharedShockCluster:
    countries: tuple[int, ...]
    eq_rate: float = 0.0
    rain_rate: float = 0.0


@dataclass(frozen=True)
class RegionalPoolModel:
    countries: tuple[CountryHazard, ...]
    clusters: tuple[SharedShockCluster, ...]
    years: int = 3
    threshold_usd: float = 80_000_000.0


def _capped_shift_matrix(d: int, step: int) -> np.ndarray:
    """Column-stochastic transition matrix S where S[min(a+step, d-1), a] = 1."""
    mat = np.zeros((d, d), dtype=np.float64)
    for a in range(d):
        mat[min(a + step, d - 1), a] = 1.0
    return mat


def _weighted_eq_shift(weights: np.ndarray) -> np.ndarray:
    """Weighted shift operator W = sum_{k=1..4} w_k S_k on 5 capped quarter states."""
    W = np.zeros((5, 5), dtype=np.float64)
    for k in range(1, 5):
        W += weights[k - 1] * _capped_shift_matrix(5, k)
    return W


def _rain_trigger_shift() -> np.ndarray:
    """Shift operator mapping rain state 0->1 and 1->1."""
    return np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)


class MPS:
    """Matrix Product State with cores shaped (chi_left, phys_dim, chi_right)."""

    def __init__(self, cores: list[np.ndarray]):
        self.cores = cores

    @property
    def n_sites(self) -> int:
        return len(self.cores)

    @property
    def bond_dims(self) -> list[int]:
        return [c.shape[2] for c in self.cores[:-1]]

    @property
    def max_bond(self) -> int:
        return max(self.bond_dims, default=1)

    def copy(self) -> "MPS":
        return MPS([c.copy() for c in self.cores])

    @staticmethod
    def zero_state(dims: list[int]) -> "MPS":
        cores = []
        for d in dims:
            c = np.zeros((1, d, 1), dtype=np.float64)
            c[0, 0, 0] = 1.0
            cores.append(c)
        return MPS(cores)

    def scale(self, alpha: float) -> "MPS":
        cores = [c.copy() for c in self.cores]
        cores[0] = cores[0] * alpha
        return MPS(cores)

    def contract_product(self, vectors: list[np.ndarray]) -> complex | float:
        """Compute <v_0 x v_1 x ... x v_{n-1} | mps> in O(n * d * chi^2)."""
        acc = np.ones((1,), dtype=vectors[0].dtype)
        for c, v in zip(self.cores, vectors):
            # M[l, r] = sum_s c[l, s, r] * v[s]
            m = np.tensordot(c, v, axes=([1], [0]))
            acc = acc @ m
        return acc[0]

    def to_dense(self) -> np.ndarray:
        """Contract MPS into a full dense tensor (feasible only for small n)."""
        res = self.cores[0][0]
        for c in self.cores[1:]:
            res = np.tensordot(res, c, axes=([-1], [0]))
        return res[..., 0]

    def compress(self, max_bond: int = 32, tol: float = 1e-13) -> "MPS":
        """Canonicalize left-to-right via QR, then truncate right-to-left via SVD."""
        cores = [c.copy() for c in self.cores]
        n = len(cores)
        if n == 1:
            return MPS(cores)

        # Left-to-right QR sweep
        for i in range(n - 1):
            cl, d, cr = cores[i].shape
            q, r = np.linalg.qr(cores[i].reshape(cl * d, cr), mode="reduced")
            new_r = q.shape[1]
            cores[i] = q.reshape(cl, d, new_r)
            cores[i + 1] = np.tensordot(r, cores[i + 1], axes=([1], [0]))

        # Right-to-left SVD truncation sweep
        for i in range(n - 1, 0, -1):
            cl, d, cr = cores[i].shape
            u, s, vt = np.linalg.svd(cores[i].reshape(cl, d * cr), full_matrices=False)
            norm = np.linalg.norm(s)
            if norm == 0.0:
                keep = 1
            else:
                tail_err = np.sqrt(np.cumsum((s[::-1] ** 2)))[::-1]
                # tail_err[k] is the Frobenius error if we keep k singular values (0..k-1)
                valid = np.where(tail_err <= tol * norm)[0]
                keep = int(valid[0]) if len(valid) > 0 else len(s)
                keep = max(1, min(keep, max_bond))
            u = u[:, :keep]
            s = s[:keep]
            vt = vt[:keep, :]
            cores[i] = vt.reshape(keep, d, cr)
            cores[i - 1] = np.tensordot(cores[i - 1], u * s[None, :], axes=([2], [0]))

        return MPS(cores)


def mps_add(a: MPS, b: MPS, alpha: float = 1.0, beta: float = 1.0) -> MPS:
    """Direct sum of two MPS states (alpha * a + beta * b) prior to compression."""
    n = a.n_sites
    if n == 1:
        return MPS([alpha * a.cores[0] + beta * b.cores[0]])

    cores = []
    for i in range(n):
        ca = a.cores[i] * (alpha if i == 0 else 1.0)
        cb = b.cores[i] * (beta if i == 0 else 1.0)
        al, d, ar = ca.shape
        bl, _, br = cb.shape
        if i == 0:
            c = np.zeros((1, d, ar + br), dtype=np.float64)
            c[:, :, :ar] = ca
            c[:, :, ar:] = cb
        elif i == n - 1:
            c = np.zeros((al + bl, d, 1), dtype=np.float64)
            c[:al, :, :] = ca
            c[al:, :, :] = cb
        else:
            c = np.zeros((al + bl, d, ar + br), dtype=np.float64)
            c[:al, :, :ar] = ca
            c[al:, :, ar:] = cb
        cores.append(c)
    return MPS(cores)


def apply_rank1_operator(mps: MPS, site_ops: dict[int, np.ndarray], coeff: float = 1.0) -> MPS:
    """Apply coeff * (prod_{i in site_ops} op_i) to an MPS without increasing bond dimension."""
    cores = []
    for i, c in enumerate(mps.cores):
        if i in site_ops:
            # new[l, s_out, r] = sum_{s_in} op[s_out, s_in] * c[l, s_in, r]
            nc = np.einsum("oi,lir->lor", site_ops[i], c)
        else:
            nc = c.copy()
        if i == 0 and coeff != 1.0:
            nc = nc * coeff
        cores.append(nc)
    return MPS(cores)


def apply_generator_terms(
    mps: MPS,
    terms: list[tuple[float, dict[int, np.ndarray]]],
    max_bond: int = 32,
    tol: float = 1e-13,
) -> MPS:
    """Apply G = sum_m coeff_m * (otimes op_m) to an MPS with incremental TT-rounding."""
    acc: MPS | None = None
    for coeff, ops in terms:
        if abs(coeff) == 0.0:
            continue
        term_mps = apply_rank1_operator(mps, ops, coeff=coeff)
        if acc is None:
            acc = term_mps
        else:
            acc = mps_add(acc, term_mps)
            if acc.max_bond > max_bond * 2:
                acc = acc.compress(max_bond=max_bond, tol=tol)
    if acc is None:
        return MPS.zero_state([c.shape[1] for c in mps.cores]).scale(0.0)
    return acc.compress(max_bond=max_bond, tol=tol)


def evolve_ctmc_mps(
    dims: list[int],
    generator_terms: list[tuple[float, dict[int, np.ndarray]]],
    total_time: float,
    n_steps: int = 24,
    max_bond: int = 32,
    tol: float = 1e-13,
) -> MPS:
    """Integrate dp/dt = G p from |0...0> using 4th-order Runge-Kutta in MPS format."""
    dt = total_time / n_steps
    state = MPS.zero_state(dims)
    for _ in range(n_steps):
        k1 = apply_generator_terms(state, generator_terms, max_bond=max_bond, tol=tol)
        s2 = mps_add(state, k1, 1.0, 0.5 * dt).compress(max_bond=max_bond, tol=tol)
        k2 = apply_generator_terms(s2, generator_terms, max_bond=max_bond, tol=tol)
        s3 = mps_add(state, k2, 1.0, 0.5 * dt).compress(max_bond=max_bond, tol=tol)
        k3 = apply_generator_terms(s3, generator_terms, max_bond=max_bond, tol=tol)
        s4 = mps_add(state, k3, 1.0, dt).compress(max_bond=max_bond, tol=tol)
        k4 = apply_generator_terms(s4, generator_terms, max_bond=max_bond, tol=tol)

        acc = mps_add(state, k1, 1.0, dt / 6.0).compress(max_bond=max_bond, tol=tol)
        acc = mps_add(acc, k2, 1.0, dt / 3.0).compress(max_bond=max_bond, tol=tol)
        acc = mps_add(acc, k3, 1.0, dt / 3.0).compress(max_bond=max_bond, tol=tol)
        state = mps_add(acc, k4, 1.0, dt / 6.0).compress(max_bond=max_bond, tol=tol)
    return state


def mps_capped_convolve(a: MPS, b: MPS, max_bond: int = 32, tol: float = 1e-13) -> MPS:
    """Convolve two independent-year MPS distributions under site-wise capped addition."""
    cores = []
    for ca, cb in zip(a.cores, b.cores):
        al, d, ar = ca.shape
        bl, _, br = cb.shape
        cap = d - 1
        out = np.zeros((al * bl, d, ar * br), dtype=np.float64)
        for x in range(d):
            for y in range(d):
                z = min(x + y, cap)
                # Kronecker product over left and right bond indices
                prod = np.einsum("lr,pq->lprq", ca[:, x, :], cb[:, y, :]).reshape(al * bl, ar * br)
                out[:, z, :] += prod
        cores.append(out)
    return MPS(cores).compress(max_bond=max_bond, tol=tol)


def combine_peril_mps(eq_mps: MPS, rain_mps: MPS, max_bond: int = 32, tol: float = 1e-13) -> MPS:
    """Combine independent earthquake (d=5) and rain (d=2) MPS into a d=10 site MPS."""
    cores = []
    for ce, cr in zip(eq_mps.cores, rain_mps.cores):
        el, de, er = ce.shape
        rl, dr, rr = cr.shape
        # Local index s = 2*a + r
        merged = np.einsum("lar,pjq->lpajrq", ce, cr).reshape(el * rl, de * dr, er * rr)
        cores.append(merged)
    return MPS(cores).compress(max_bond=max_bond, tol=tol)


def build_pool_generator_terms(pool: RegionalPoolModel) -> tuple[list[tuple[float, dict[int, np.ndarray]]], list[tuple[float, dict[int, np.ndarray]]]]:
    """Construct sparse rank-1 generator terms for earthquake (d=5) and rain (d=2) CTMCs."""
    n = len(pool.countries)
    eq_shared_by_country = np.zeros(n, dtype=np.float64)
    rain_shared_by_country = np.zeros(n, dtype=np.float64)

    for cl in pool.clusters:
        for idx in cl.countries:
            eq_shared_by_country[idx] += cl.eq_rate
            rain_shared_by_country[idx] += cl.rain_rate

    eq_terms: list[tuple[float, dict[int, np.ndarray]]] = []
    rain_terms: list[tuple[float, dict[int, np.ndarray]]] = []

    eye5 = np.eye(5, dtype=np.float64)
    eye2 = np.eye(2, dtype=np.float64)
    r_shift = _rain_trigger_shift()
    w_mats = [_weighted_eq_shift(c.eq_weights) for c in pool.countries]

    # Idiosyncratic single-country Poisson arrivals
    for i, c in enumerate(pool.countries):
        r_eq = c.eq_total_rate - eq_shared_by_country[i]
        if r_eq < -1e-12:
            raise ValueError(f"Shared earthquake rates exceed marginal rate for {c.name}")
        if r_eq > 0.0:
            eq_terms.append((float(r_eq), {i: w_mats[i] - eye5}))

        r_rn = c.rain_rate - rain_shared_by_country[i]
        if r_rn < -1e-12:
            raise ValueError(f"Shared rain rates exceed marginal rate for {c.name}")
        if r_rn > 0.0:
            rain_terms.append((float(r_rn), {i: r_shift - eye2}))

    # Regional shared-shock clusters: c * (prod_{i in S} W_i - I)
    for cl in pool.clusters:
        if cl.eq_rate > 0.0:
            eq_terms.append((float(cl.eq_rate), {i: w_mats[i] for i in cl.countries}))
            eq_terms.append((-float(cl.eq_rate), {}))
        if cl.rain_rate > 0.0:
            rain_terms.append((float(cl.rain_rate), {i: r_shift for i in cl.countries}))
            rain_terms.append((-float(cl.rain_rate), {}))

    return eq_terms, rain_terms


def _poisson_truncation_order(lam: float, tol: float = 1e-15) -> int:
    """Smallest R such that Poisson tail P(N > R) < tol."""
    if lam <= 0.0:
        return 0
    term = np.exp(-lam)
    cdf = term
    r = 0
    while 1.0 - cdf > tol and r < 64:
        r += 1
        term *= lam / r
        cdf += term
    return r


def apply_commuting_cluster_expm(
    mps: MPS,
    site_w: dict[int, np.ndarray],
    rate_t: float,
    max_bond: int = 32,
    tol: float = 1e-13,
) -> MPS:
    """Apply exp(rate_t * (prod_{i in S} W_i - I)) exactly via Poisson series."""
    if rate_t <= 0.0:
        return mps
    r_max = _poisson_truncation_order(rate_t, tol=1e-15)
    weight = np.exp(-rate_t)

    # Precompute powers W_i^r for sites in the cluster
    w_powers: dict[int, list[np.ndarray]] = {}
    for idx, w in site_w.items():
        d = w.shape[0]
        pows = [np.eye(d, dtype=np.float64)]
        for _ in range(r_max):
            pows.append(pows[-1] @ w)
        w_powers[idx] = pows

    acc = mps.scale(weight)
    for r in range(1, r_max + 1):
        weight *= rate_t / r
        ops_r = {idx: w_powers[idx][r] for idx in site_w}
        term = apply_rank1_operator(mps, ops_r, coeff=weight)
        acc = mps_add(acc, term)
        if acc.max_bond > max_bond * 2:
            acc = acc.compress(max_bond=max_bond, tol=tol)
    return acc.compress(max_bond=max_bond, tol=tol)


def solve_pool_mps(
    pool: RegionalPoolModel,
    max_bond: int = 32,
    n_steps: int = 24,
    tol: float = 1e-13,
    use_year_convolution: bool = False,
) -> MPS:
    """Solve n-country term joint distribution in MPS format.

    Because capped shift operators on each country commute, every idiosyncratic and
    shared-shock generator term commutes: exp(t * G) factorizes exactly into a product
    of single-site exponentials and cluster Poisson series with zero Trotter error.
    Setting use_year_convolution=True builds 1-year MPSs and applies explicit site-local
    capped convolution across years (useful for non-stationary multi-year models).
    """
    n = len(pool.countries)
    eq_shared = np.zeros(n, dtype=np.float64)
    rn_shared = np.zeros(n, dtype=np.float64)
    for cl in pool.clusters:
        for idx in cl.countries:
            eq_shared[idx] += cl.eq_rate
            rn_shared[idx] += cl.rain_rate

    eye5 = np.eye(5, dtype=np.float64)
    eye2 = np.eye(2, dtype=np.float64)
    r_shift = _rain_trigger_shift()
    w_mats = [_weighted_eq_shift(c.eq_weights) for c in pool.countries]

    horizon = 1.0 if use_year_convolution else float(pool.years)

    # Exact rank-1 product state from idiosyncratic rates
    eq_cores = []
    rn_cores = []
    for i, c in enumerate(pool.countries):
        r_eq = c.eq_total_rate - eq_shared[i]
        r_rn = c.rain_rate - rn_shared[i]
        if r_eq < -1e-12 or r_rn < -1e-12:
            raise ValueError(f"Shared shock rates exceed marginal rate for {c.name}")
        p_eq_i = expm(horizon * max(0.0, r_eq) * (w_mats[i] - eye5))[:, 0]
        p_rn_i = expm(horizon * max(0.0, r_rn) * (r_shift - eye2))[:, 0]
        eq_cores.append(p_eq_i.reshape(1, 5, 1))
        rn_cores.append(p_rn_i.reshape(1, 2, 1))

    eq_mps = MPS(eq_cores)
    rn_mps = MPS(rn_cores)

    # Apply each shared-shock cluster exactly (zero Trotter error)
    for cl in pool.clusters:
        if cl.eq_rate > 0.0:
            eq_mps = apply_commuting_cluster_expm(
                eq_mps,
                {idx: w_mats[idx] for idx in cl.countries},
                rate_t=horizon * cl.eq_rate,
                max_bond=max_bond,
                tol=tol,
            )
        if cl.rain_rate > 0.0:
            rn_mps = apply_commuting_cluster_expm(
                rn_mps,
                {idx: r_shift for idx in cl.countries},
                rate_t=horizon * cl.rain_rate,
                max_bond=max_bond,
                tol=tol,
            )

    if use_year_convolution:
        eq_yr, rn_yr = eq_mps, rn_mps
        for _ in range(pool.years - 1):
            eq_mps = mps_capped_convolve(eq_mps, eq_yr, max_bond=max_bond, tol=tol)
            rn_mps = mps_capped_convolve(rn_mps, rn_yr, max_bond=max_bond, tol=tol)

    return combine_peril_mps(eq_mps, rn_mps, max_bond=max_bond, tol=tol)


def country_loss_vector(c: CountryHazard) -> np.ndarray:
    """Loss vector on the 10 local states ordered as s = 2*a + r."""
    vec = np.zeros(10, dtype=np.float64)
    for a in range(5):
        for r in range(2):
            vec[2 * a + r] = c.eq_limit_usd * (a / 4.0) + c.rain_limit_usd * r
    return vec


def portfolio_loss_pmf_dft(term_mps: MPS, pool: RegionalPoolModel, unit_usd: float = 2_500_000.0) -> tuple[np.ndarray, np.ndarray]:
    """Recover the exact discrete PMF of total portfolio loss L = sum_i L_i via characteristic function DFT."""
    loss_vecs = [country_loss_vector(c) for c in pool.countries]
    int_losses = [np.rint(v / unit_usd).astype(np.int64) for v in loss_vecs]
    max_units = int(sum(int(np.max(v)) for v in int_losses))
    grid_len = max_units + 1

    # Exploit Hermitian symmetry of real-valued PMF: only compute k = 0..grid_len//2
    half = grid_len // 2 + 1
    phi = np.zeros(half, dtype=np.complex128)
    two_pi_over_m = 2.0 * np.pi / grid_len
    for k in range(half):
        phase_vecs = [np.exp(-1j * two_pi_over_m * k * il) for il in int_losses]
        phi[k] = term_mps.contract_product(phase_vecs)

    pmf = np.fft.irfft(phi, n=grid_len)
    pmf = np.maximum(pmf, 0.0)
    pmf /= np.sum(pmf)
    loss_grid = np.arange(grid_len, dtype=np.float64) * unit_usd
    return loss_grid, pmf


def evaluate_pool_targets_mps(term_mps: MPS, pool: RegionalPoolModel) -> dict[str, float]:
    """Evaluate all focus risk metrics directly from the MPS without full state enumeration."""
    n = len(pool.countries)
    ones = [np.ones(10, dtype=np.float64) for _ in range(n)]
    loss_vecs = [country_loss_vector(c) for c in pool.countries]

    # 1. Expected portfolio principal loss: sum_i E[L_i]
    expected_loss = 0.0
    for i in range(n):
        vecs = list(ones)
        vecs[i] = loss_vecs[i]
        expected_loss += float(np.real(term_mps.contract_product(vecs)))

    # 2. Multi-country joint attachment: P(at least 2 countries pay)
    # For n=2 this equals P(L1 > 0 and L2 > 0).
    p_zero_vec = np.zeros(10, dtype=np.float64)
    p_zero_vec[0] = 1.0
    p_pos_vec = np.ones(10, dtype=np.float64)
    p_pos_vec[0] = 0.0

    p_none = float(np.real(term_mps.contract_product([p_zero_vec] * n)))
    p_exactly_one = 0.0
    for i in range(n):
        vecs = [p_zero_vec] * n
        vecs[i] = p_pos_vec
        p_exactly_one += float(np.real(term_mps.contract_product(vecs)))
    p_joint_attach = max(0.0, 1.0 - p_none - p_exactly_one)

    # 3 & 4. Portfolio exceedance P(L > T) and stop-loss E[max(L - T, 0)] via exact CF-DFT
    loss_grid, pmf = portfolio_loss_pmf_dft(term_mps, pool)
    exceed_mask = loss_grid > pool.threshold_usd + 1e-6
    p_exceed = float(np.sum(pmf[exceed_mask]))
    stop_loss = float(np.sum(pmf * np.maximum(loss_grid - pool.threshold_usd, 0.0)))

    # 5. All bonds exhausted: P(a_i = 4 and r_i = 1 for all i)
    exhaust_vec = np.zeros(10, dtype=np.float64)
    exhaust_vec[9] = 1.0
    p_all_exhaust = float(np.real(term_mps.contract_product([exhaust_vec] * n)))

    return {
        "term_expected_principal_loss_usd": expected_loss,
        "term_joint_attachment_probability": p_joint_attach,
        "term_portfolio_loss_exceedance_probability": p_exceed,
        "term_portfolio_stop_loss_usd": stop_loss,
        "term_both_bonds_exhausted_probability": p_all_exhaust,
        "max_bond_dim": int(term_mps.max_bond),
    }


def adb_scenario_to_pool(cfg: ScenarioConfig) -> RegionalPoolModel:
    """Convert any of the 5 official ADB scenarios into a 2-country RegionalPoolModel."""
    rates1, lam1 = implied_compound_poisson_rates(KGZ_EXCEEDANCE)
    rates2, lam2 = implied_compound_poisson_rates(TJK_EXCEEDANCE)
    c_eq = cfg.shared_eq_mult * 0.5 * (COND_TJK_GIVEN_KGZ * lam1 + COND_KGZ_GIVEN_TJK * lam2)
    mu_rain = -np.log(1.0 - RAIN_ANNUAL_PROB) * cfg.rain_rate_mult
    c_rain = cfg.rain_shared_frac * mu_rain

    c1 = CountryHazard(
        name="Kyrgyz Republic",
        eq_weights=rates1 / lam1,
        eq_total_rate=lam1,
        rain_rate=mu_rain,
        eq_limit_usd=cfg.eq_limit_usd,
        rain_limit_usd=cfg.rain_limit_usd,
    )
    c2 = CountryHazard(
        name="Tajikistan",
        eq_weights=rates2 / lam2,
        eq_total_rate=lam2,
        rain_rate=mu_rain,
        eq_limit_usd=cfg.eq_limit_usd,
        rain_limit_usd=cfg.rain_limit_usd,
    )
    clusters = (SharedShockCluster(countries=(0, 1), eq_rate=c_eq, rain_rate=c_rain),)
    return RegionalPoolModel(
        countries=(c1, c2),
        clusters=clusters,
        years=cfg.years,
        threshold_usd=cfg.threshold_usd,
    )


def build_regional_scaling_pool(n_countries: int) -> RegionalPoolModel:
    """Build an n-country Asia-Pacific regional risk pool anchored on ADB Central Asia parameters.

    Countries are ordered geographically along regional seismic and storm corridors so
    adjacent neighbors share pairwise fault-line shocks and groups of 3-4 countries share
    regional monsoon/basin shocks, matching real CAREC/ASEAN/Pacific pool topology.
    """
    rates_kgz, lam_kgz = implied_compound_poisson_rates(KGZ_EXCEEDANCE)
    rates_tjk, lam_tjk = implied_compound_poisson_rates(TJK_EXCEEDANCE)
    w_kgz = rates_kgz / lam_kgz
    w_tjk = rates_tjk / lam_tjk
    mu_rain_base = -np.log(1.0 - RAIN_ANNUAL_PROB)

    country_names = [
        "Kyrgyz Republic", "Tajikistan", "Uzbekistan", "Kazakhstan", "Armenia",
        "Georgia", "Azerbaijan", "Pakistan", "Nepal", "Bhutan",
        "Bangladesh", "Philippines", "Indonesia", "Viet Nam", "Cambodia",
        "Fiji", "Tonga", "Samoa", "Vanuatu", "Papua New Guinea",
    ]

    countries = []
    for i in range(n_countries):
        alpha = (i % 5) / 4.0
        w = (1.0 - alpha) * w_kgz + alpha * w_tjk
        w = w / np.sum(w)
        lam = (1.0 - alpha) * lam_kgz + alpha * lam_tjk
        lam *= 0.90 + 0.25 * ((i * 7) % 5) / 4.0
        rain_r = mu_rain_base * (0.85 + 0.35 * ((i * 3) % 4) / 3.0)
        name = country_names[i] if i < len(country_names) else f"Country_{i + 1}"
        countries.append(
            CountryHazard(
                name=name,
                eq_weights=w,
                eq_total_rate=float(lam),
                rain_rate=float(rain_r),
            )
        )

    clusters = []
    # Pairwise cross-border fault-line shocks between geographic neighbors
    for i in range(n_countries - 1):
        lam_pair = min(countries[i].eq_total_rate, countries[i + 1].eq_total_rate)
        rain_pair = min(countries[i].rain_rate, countries[i + 1].rain_rate)
        clusters.append(
            SharedShockCluster(
                countries=(i, i + 1),
                eq_rate=0.065 * lam_pair,
                rain_rate=0.18 * rain_pair,
            )
        )

    # Sub-regional 3-country seismic/glacier/cyclone basin corridors
    for i in range(0, n_countries - 2, 2):
        lam_tri = min(countries[j].eq_total_rate for j in (i, i + 1, i + 2))
        rain_tri = min(countries[j].rain_rate for j in (i, i + 1, i + 2))
        clusters.append(
            SharedShockCluster(
                countries=(i, i + 1, i + 2),
                eq_rate=0.025 * lam_tri,
                rain_rate=0.08 * rain_tri,
            )
        )

    # Portfolio stop-loss threshold scales at 50% of aggregate bond principal (matching 80m / 160m for n=2)
    threshold = 40_000_000.0 * n_countries
    return RegionalPoolModel(
        countries=tuple(countries),
        clusters=tuple(clusters),
        years=3,
        threshold_usd=threshold,
    )
