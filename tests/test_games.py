import numpy as np
from acts.games.base import sample_payoffs, is_valid_pd, REGIMES


def test_pd_ordering_all_regimes():
    rng = np.random.default_rng(0)
    for r in REGIMES:
        cc, cd, dc, dd = sample_payoffs("pd", r, 5000, rng)
        assert is_valid_pd(cc, cd, dc, dd).all(), REGIMES[r]


def test_other_games_shapes():
    rng = np.random.default_rng(1)
    for g in ["stag_hunt", "chicken", "public_goods", "bargaining"]:
        x = sample_payoffs(g, 0, 100, rng)
        assert all(len(a) == 100 for a in x)
