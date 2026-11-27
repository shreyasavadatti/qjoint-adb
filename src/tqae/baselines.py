import numpy as np
from scipy.stats import qmc

from tqae.adb_model import (
    ScenarioConfig,
    TARGET_NAMES,
    annual_state_distribution,
    capped_add_table,
    state_payoffs,
)


def _paths_to_term_states(path_states: np.ndarray, add_tbl: np.ndarray) -> np.ndarray:
    """Fold (n_paths, years) annual state indices into final capped term states."""
    cur = path_states[:, 0].copy()
    for yr in range(1, path_states.shape[1]):
        cur = add_tbl[cur, path_states[:, yr]]
    return cur


def _evaluate_targets(term_states: np.ndarray, payoffs: dict[str, np.ndarray], weights: np.ndarray | None = None) -> dict[str, float]:
    out = {}
    if weights is None:
        for name in TARGET_NAMES:
            out[name] = float(np.mean(payoffs[name][term_states]))
    else:
        for name in TARGET_NAMES:
            out[name] = float(np.mean(payoffs[name][term_states] * weights))
    return out


def monte_carlo_estimate(
    cfg: ScenarioConfig,
    n_paths: int,
    seed: int = 0,
    p_ann: np.ndarray | None = None,
    add_tbl: np.ndarray | None = None,
    payoffs: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Standard Monte Carlo sampling of 3-year paths via inverse CDF."""
    rng = np.random.default_rng(seed)
    p_ann = annual_state_distribution(cfg) if p_ann is None else p_ann
    add_tbl = capped_add_table() if add_tbl is None else add_tbl
    payoffs = state_payoffs(cfg) if payoffs is None else payoffs

    cdf = np.cumsum(p_ann)
    cdf[-1] = 1.0
    u = rng.random((n_paths, cfg.years))
    states = np.searchsorted(cdf, u, side="right")
    states = np.minimum(states, len(p_ann) - 1)
    term_states = _paths_to_term_states(states, add_tbl)
    return _evaluate_targets(term_states, payoffs)


def scrambled_sobol_estimate(
    cfg: ScenarioConfig,
    n_paths: int,
    seed: int = 0,
    n_scrambles: int = 8,
    p_ann: np.ndarray | None = None,
    add_tbl: np.ndarray | None = None,
    payoffs: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Scrambled 3D Sobol QMC baseline averaged across independent scrambles."""
    p_ann = annual_state_distribution(cfg) if p_ann is None else p_ann
    add_tbl = capped_add_table() if add_tbl is None else add_tbl
    payoffs = state_payoffs(cfg) if payoffs is None else payoffs

    cdf = np.cumsum(p_ann)
    cdf[-1] = 1.0

    # Allocate power-of-two points per scramble closest to total budget.
    per_scramble_raw = max(1, n_paths // n_scrambles)
    m = max(1, int(np.floor(np.log2(per_scramble_raw))))
    n_pts = 1 << m

    accum = {name: [] for name in TARGET_NAMES}
    for s in range(n_scrambles):
        sampler = qmc.Sobol(d=cfg.years, scramble=True, seed=seed * 31 + s)
        u = sampler.random_base2(m=m)
        states = np.searchsorted(cdf, u, side="right")
        states = np.minimum(states, len(p_ann) - 1)
        term_states = _paths_to_term_states(states, add_tbl)
        est = _evaluate_targets(term_states, payoffs)
        for name in TARGET_NAMES:
            accum[name].append(est[name])

    return {name: float(np.mean(accum[name])) for name in TARGET_NAMES}


def stratified_first_payout_estimate(
    cfg: ScenarioConfig,
    n_paths: int,
    seed: int = 0,
    p_ann: np.ndarray | None = None,
    add_tbl: np.ndarray | None = None,
    payoffs: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Stratify paths by the first year with any nonzero payout (years 1, 2, or 3)."""
    rng = np.random.default_rng(seed)
    p_ann = annual_state_distribution(cfg) if p_ann is None else p_ann
    add_tbl = capped_add_table() if add_tbl is None else add_tbl
    payoffs = state_payoffs(cfg) if payoffs is None else payoffs

    p0 = float(p_ann[0])
    p_nz = p_ann[1:] / (1.0 - p0)
    cdf_nz = np.cumsum(p_nz)
    cdf_nz[-1] = 1.0
    cdf_full = np.cumsum(p_ann)
    cdf_full[-1] = 1.0

    strata_weights = np.array([(p0**k) * (1.0 - p0) for k in range(cfg.years)], dtype=np.float64)
    w_norm = strata_weights / np.sum(strata_weights)
    counts = np.maximum(1, np.round(n_paths * w_norm).astype(int))
    diff = n_paths - int(np.sum(counts))
    counts[0] += diff

    out = {name: 0.0 for name in TARGET_NAMES}
    for k in range(cfg.years):
        nk = int(counts[k])
        if nk <= 0:
            continue
        first_states = np.searchsorted(cdf_nz, rng.random(nk), side="right") + 1
        first_states = np.minimum(first_states, len(p_ann) - 1)
        cur = first_states
        rem_years = cfg.years - 1 - k
        if rem_years > 0:
            rem_u = rng.random((nk, rem_years))
            rem_s = np.minimum(np.searchsorted(cdf_full, rem_u, side="right"), len(p_ann) - 1)
            for yr in range(rem_years):
                cur = add_tbl[cur, rem_s[:, yr]]
        est_k = _evaluate_targets(cur, payoffs)
        for name in TARGET_NAMES:
            out[name] += float(strata_weights[k]) * est_k[name]
    return out


def importance_sampling_estimate(
    cfg: ScenarioConfig,
    n_paths: int,
    seed: int = 0,
    p_ann: np.ndarray | None = None,
    add_tbl: np.ndarray | None = None,
    payoffs: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """ADB baseline IS: 50/50 mixture of true annual distribution and loss-tilted distribution."""
    rng = np.random.default_rng(seed)
    p_ann = annual_state_distribution(cfg) if p_ann is None else p_ann
    add_tbl = capped_add_table() if add_tbl is None else add_tbl
    payoffs = state_payoffs(cfg) if payoffs is None else payoffs

    annual_loss = payoffs["term_expected_principal_loss_usd"]
    tilted = p_ann * annual_loss
    tilted = tilted / np.sum(tilted)
    proposal = 0.5 * p_ann + 0.5 * tilted

    cdf_q = np.cumsum(proposal)
    cdf_q[-1] = 1.0
    ratios = np.where(proposal > 0.0, p_ann / proposal, 0.0)

    u = rng.random((n_paths, cfg.years))
    states = np.minimum(np.searchsorted(cdf_q, u, side="right"), len(p_ann) - 1)
    weights = np.prod(ratios[states], axis=1)
    term_states = _paths_to_term_states(states, add_tbl)
    return _evaluate_targets(term_states, payoffs, weights=weights)
