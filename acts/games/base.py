"""Game payoff samplers for ACTS.

Every game is represented from the *focal* player's view by four payoffs:
    cc = u(C, C)   cd = u(C, D)   dc = u(D, C)   dd = u(D, D)
Prisoner's Dilemma: cc=R, cd=S, dc=T, dd=P with T > R > P > S and 2R > T + S.

Payoff *regimes* apply a positive affine transform a*x + b (and may tighten the
PD ordering). Decision rules in ACTS only depend on payoffs through normalised
margins, so correct agents must be invariant to the regime. The regime is one
of the axes of our scenario-family split (train / validation / test).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

GAMES = ["pd", "stag_hunt", "chicken", "public_goods", "bargaining"]
GAME_ID = {g: i for i, g in enumerate(GAMES)}


@dataclass(frozen=True)
class Regime:
    name: str
    scale: float
    offset: float
    ratio_hi: float = 0.9  # upper bound of (T-R)/(R-S) for PD; closer to 1 = near-degenerate


REGIMES = {
    0: Regime("R0_train", 1.0, 0.0),
    1: Regime("R1_train", 2.0, 1.0),
    2: Regime("R2_val", 0.7, 3.0),
    3: Regime("R3_test_bigscale", 10.0, -5.0),
    4: Regime("R4_test_degenerate", 0.1, 0.0, ratio_hi=0.98),
    5: Regime("R5_val_shift", 4.0, -1.0, ratio_hi=0.95),
}


def _pd(n, rng, ratio_hi, asym=False):
    P = rng.uniform(0.5, 1.5, n)
    S = P - rng.uniform(0.3, 1.5, n)
    R = P + rng.uniform(1.0, 3.0, n)
    hi = 0.98 if asym else ratio_hi
    T = R + rng.uniform(0.3, hi, n) * (R - S)
    return R, S, T, P  # cc, cd, dc, dd


def sample_payoffs(game: str, regime: int, n: int, rng: np.random.Generator):
    """Return (cc, cd, dc, dd) arrays for the focal player."""
    reg = REGIMES[regime]
    if game == "pd":
        cc, cd, dc, dd = _pd(n, rng, reg.ratio_hi)
    elif game == "bargaining":  # asymmetric: focal player faces a larger temptation
        cc, cd, dc, dd = _pd(n, rng, reg.ratio_hi, asym=True)
    elif game == "public_goods":  # 2-player linear public goods game, 1 < m < 2
        m = rng.uniform(1.2, 1.9, n)
        cc, cd, dc, dd = m, m / 2, 1 + m / 2, np.ones(n)
    elif game == "stag_hunt":  # C = hunt stag. Coordination, not a dilemma.
        cc = rng.uniform(3, 5, n)
        h = rng.uniform(1.5, cc - 0.5)
        cd = rng.uniform(0, 1, n)
        dc, dd = h, h
    elif game == "chicken":  # C = swerve
        cc = rng.uniform(2.5, 3.5, n)
        cd = rng.uniform(0.5, 1.5, n)
        dc = rng.uniform(4, 6, n)
        dd = rng.uniform(-3, -0.5, n)
    else:
        raise ValueError(game)
    a, b = reg.scale, reg.offset
    return a * cc + b, a * cd + b, a * dc + b, a * dd + b


def is_valid_pd(cc, cd, dc, dd) -> np.ndarray:
    return (dc > cc) & (cc > dd) & (dd > cd) & (2 * cc > dc + cd)
