from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm


KGZ_EXCEEDANCE = np.array([0.03883, 0.02331, 0.01790, 0.01184], dtype=np.float64)
TJK_EXCEEDANCE = np.array([0.03925, 0.01743, 0.01332, 0.01043], dtype=np.float64)

COND_TJK_GIVEN_KGZ = 0.075
COND_KGZ_GIVEN_TJK = 0.074
RAIN_ANNUAL_PROB = 0.02
RAIN_SHARED_FRAC = 0.25
PORTFOLIO_THRESHOLD_USD = 80_000_000.0
TERM_YEARS = 3


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    shared_eq_mult: float = 1.0
    rain_rate_mult: float = 1.0
    rain_shared_frac: float = RAIN_SHARED_FRAC
    eq_limit_usd: float = 70_000_000.0
    rain_limit_usd: float = 10_000_000.0
    threshold_usd: float = PORTFOLIO_THRESHOLD_USD
    years: int = TERM_YEARS


SCENARIOS = {
    "adb-base": ScenarioConfig(name="adb-base"),
    "adb-independent": ScenarioConfig(
        name="adb-independent",
        shared_eq_mult=0.0,
        rain_shared_frac=0.0,
    ),
    "adb-common-shock": ScenarioConfig(
        name="adb-common-shock",
        shared_eq_mult=2.0,
    ),
    "adb-rain-stress": ScenarioConfig(
        name="adb-rain-stress",
        rain_rate_mult=2.0,
    ),
    "adb-rain-cover": ScenarioConfig(
        name="adb-rain-cover",
        eq_limit_usd=60_000_000.0,
        rain_limit_usd=20_000_000.0,
    ),
}


def implied_compound_poisson_rates(exceedance: np.ndarray) -> tuple[np.ndarray, float]:
    """Invert annual exceedance probabilities into quarter-step Poisson arrival rates."""
    t1, t2, t3, t4 = exceedance
    p0 = 1.0 - t1
    p1 = t1 - t2
    p2 = t2 - t3
    p3 = t3 - t4

    lam_total = -np.log(p0)
    lam1 = p1 / p0
    lam2 = p2 / p0 - 0.5 * lam1**2
    lam3 = p3 / p0 - lam1 * lam2 - (lam1**3) / 6.0
    lam4 = lam_total - lam1 - lam2 - lam3
    rates = np.array([lam1, lam2, lam3, lam4], dtype=np.float64)
    return rates, float(lam_total)


def build_eq_generator(shared_eq_mult: float = 1.0) -> np.ndarray:
    """Build the 25x25 continuous-time Markov generator for capped earthquake steps."""
    rates1, lam1 = implied_compound_poisson_rates(KGZ_EXCEEDANCE)
    rates2, lam2 = implied_compound_poisson_rates(TJK_EXCEEDANCE)
    w1 = rates1 / lam1
    w2 = rates2 / lam2

    c_shared = shared_eq_mult * 0.5 * (COND_TJK_GIVEN_KGZ * lam1 + COND_KGZ_GIVEN_TJK * lam2)
    r1_only = lam1 - c_shared
    r2_only = lam2 - c_shared

    G = np.zeros((25, 25), dtype=np.float64)
    for a in range(5):
        for b in range(5):
            src = 5 * a + b
            for k in range(1, 5):
                na = min(a + k, 4)
                if na != a:
                    G[src, 5 * na + b] += r1_only * w1[k - 1]
            for j in range(1, 5):
                nb = min(b + j, 4)
                if nb != b:
                    G[src, 5 * a + nb] += r2_only * w2[j - 1]
            if c_shared > 0.0:
                for k in range(1, 5):
                    na = min(a + k, 4)
                    for j in range(1, 5):
                        nb = min(b + j, 4)
                        dst = 5 * na + nb
                        if dst != src:
                            G[src, dst] += c_shared * w1[k - 1] * w2[j - 1]
            G[src, src] = -np.sum(G[src, :])
    return G


def annual_rain_distribution(rain_rate_mult: float = 1.0, rain_shared_frac: float = RAIN_SHARED_FRAC) -> np.ndarray:
    """Return 2x2 joint annual trigger probabilities for (r1, r2) in {0,1}^2."""
    mu = -np.log(1.0 - RAIN_ANNUAL_PROB) * rain_rate_mult
    c_r = rain_shared_frac * mu
    p00 = np.exp(-(2.0 * mu - c_r))
    p10 = np.exp(-mu) - p00
    p01 = np.exp(-mu) - p00
    p11 = 1.0 - p00 - p10 - p01
    return np.array([[p00, p01], [p10, p11]], dtype=np.float64)


def annual_state_distribution(cfg: ScenarioConfig) -> np.ndarray:
    """Return flattened 100-state annual distribution ordered by (a, b, r1, r2)."""
    G = build_eq_generator(cfg.shared_eq_mult)
    p_eq = expm(G)[0].reshape(5, 5)
    p_rain = annual_rain_distribution(cfg.rain_rate_mult, cfg.rain_shared_frac)
    p_ann = np.einsum("ab,cd->abcd", p_eq, p_rain)
    return p_ann.reshape(100)


def state_index_table() -> np.ndarray:
    """Return (100, 4) integer array of (a, b, r1, r2) state coordinates."""
    coords = np.zeros((100, 4), dtype=np.int64)
    idx = 0
    for a in range(5):
        for b in range(5):
            for r1 in range(2):
                for r2 in range(2):
                    coords[idx] = (a, b, r1, r2)
                    idx += 1
    return coords


def capped_add_table() -> np.ndarray:
    """Precompute 100x100 lookup table for capped state addition."""
    coords = state_index_table()
    table = np.zeros((100, 100), dtype=np.int64)
    for i in range(100):
        a1, b1, r11, r21 = coords[i]
        for j in range(100):
            a2, b2, r12, r22 = coords[j]
            na = min(a1 + a2, 4)
            nb = min(b1 + b2, 4)
            nr1 = min(r11 + r12, 1)
            nr2 = min(r21 + r22, 1)
            table[i, j] = ((na * 5 + nb) * 2 + nr1) * 2 + nr2
    return table


def convolve_term_distribution(p_annual: np.ndarray, years: int = TERM_YEARS) -> np.ndarray:
    """Convolve annual distribution over the multi-year term with state capping."""
    add_tbl = capped_add_table()
    dist = np.zeros(100, dtype=np.float64)
    dist[0] = 1.0
    for _ in range(years):
        nxt = np.zeros(100, dtype=np.float64)
        joint = np.outer(dist, p_annual)
        np.add.at(nxt, add_tbl, joint)
        dist = nxt
    return dist


def state_payoffs(cfg: ScenarioConfig) -> dict[str, np.ndarray]:
    """Compute per-state loss vectors and target observables on the 100-state grid."""
    coords = state_index_table()
    a = coords[:, 0].astype(np.float64)
    b = coords[:, 1].astype(np.float64)
    r1 = coords[:, 2].astype(np.float64)
    r2 = coords[:, 3].astype(np.float64)

    l1 = cfg.eq_limit_usd * (a / 4.0) + cfg.rain_limit_usd * r1
    l2 = cfg.eq_limit_usd * (b / 4.0) + cfg.rain_limit_usd * r2
    total = l1 + l2
    max_single = cfg.eq_limit_usd + cfg.rain_limit_usd

    return {
        "l1": l1,
        "l2": l2,
        "term_expected_principal_loss_usd": total,
        "term_joint_attachment_probability": ((l1 > 0.0) & (l2 > 0.0)).astype(np.float64),
        "term_portfolio_loss_exceedance_probability": (total > cfg.threshold_usd).astype(np.float64),
        "term_portfolio_stop_loss_usd": np.maximum(total - cfg.threshold_usd, 0.0),
        "term_both_bonds_exhausted_probability": ((l1 >= max_single) & (l2 >= max_single)).astype(np.float64),
    }


TARGET_NAMES = (
    "term_expected_principal_loss_usd",
    "term_joint_attachment_probability",
    "term_portfolio_loss_exceedance_probability",
    "term_portfolio_stop_loss_usd",
    "term_both_bonds_exhausted_probability",
)


def exact_scenario_targets(cfg: ScenarioConfig) -> dict[str, float]:
    """Evaluate all five official focus targets via exact term enumeration."""
    p_ann = annual_state_distribution(cfg)
    p_term = convolve_term_distribution(p_ann, years=cfg.years)
    payoffs = state_payoffs(cfg)
    return {name: float(np.dot(p_term, payoffs[name])) for name in TARGET_NAMES}
