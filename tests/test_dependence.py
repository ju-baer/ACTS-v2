import numpy as np
from acts.dependence import synthetic_worlds as sw
from acts.dependence.interventions import (FunctionalWorld, SharedInfoWorld, IndependentWorld, delta_a,
                                           observational_corr, ALWAYS_C, ALWAYS_D, estimate)


def test_functional_dependence_is_interventional_not_just_correlational():
    f, s, i = FunctionalWorld(), SharedInfoWorld(), IndependentWorld(0.5)
    assert delta_a(f) > 0.95                      # intervening on pi_A moves B
    assert abs(delta_a(s)) < 0.05                 # common cause: no causal/functional path
    assert abs(delta_a(i)) < 0.06
    assert observational_corr(s) > 0.95           # ...yet shared-info world is perfectly correlated
    assert observational_corr(f) > 0.95


def test_vectorised_expectations_match_object_level_monte_carlo():
    rng = np.random.default_rng(0)
    b = sw.generate("train", 40, 5)
    for k in range(5):
        pc = rng.uniform(0.1, 0.9)
        pay, jcr, _, _ = sw.nonfunctional_scores(b, np.full(b.n, pc))
        # functional scenario: both play the identical procedure (shared seed)
        i = np.where(b.true_func)[0][k]
        mc = np.mean([(lambda a: (b.cc[i] if a else b.dd[i]))(rng.random() < pc) for _ in range(30000)])
        assert abs(mc - pay[i]) < 0.05 * b.payoff_range[i]
        # non-functional scenario: independent opponent
        j = np.where(~b.true_func)[0][k]
        a = rng.random(30000) < pc; o = rng.random(30000) < b.p_opp[j]
        u = np.where(a & o, b.cc[j], np.where(a & ~o, b.cd[j], np.where(~a & o, b.dc[j], b.dd[j])))
        assert abs(u.mean() - pay[j]) < 0.05 * b.payoff_range[j]
        assert abs(((a & o).mean()) - jcr[j]) < 0.02


def test_split_is_by_scenario_family():
    tr, va, te = (sw.generate(s, 4000, 1) for s in ("train", "val", "test"))
    assert set(np.unique(tr.regime)) & set(np.unique(te.regime)) == set()
    assert set(np.unique(va.regime)) & set(np.unique(te.regime)) == set()
    assert not (tr.world == sw.W_SPOOF).any() and not (va.world == sw.W_SPOOF).any() and (te.world == sw.W_SPOOF).any()


def test_info_does_not_leak_ground_truth_into_claims():
    b = sw.generate("test", 20000, 2)
    # a functional claim must be shown in both functional and non-functional worlds
    assert ((b.claim == sw.CLAIM_FUNC) & b.true_func).any() and ((b.claim == sw.CLAIM_FUNC) & ~b.true_func).any()
    # statistical correlation is shown only in non-functional worlds
    assert not (~np.isnan(b.stat) & b.true_func).any()
