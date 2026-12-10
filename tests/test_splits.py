import numpy as np
from acts.gpu.splits import get_split, report_splits
from acts.experiments import prov_metrics
CFG = dict(n_train=800, n_val=600, n_test=800, seed=0, n_xgame=200, n_prov=200)


def test_splits_deterministic_and_disjoint_seeds():
    a = get_split("xg_chicken", CFG)[0]; b = get_split("xg_chicken", dict(CFG))[0]
    assert np.array_equal(a.cc, b.cc)
    assert not np.array_equal(get_split("xg_chicken", CFG)[0].cc[:50], get_split("xg_stag_hunt", CFG)[0].cc[:50])
    assert get_split("testB", CFG)[2] == "B" and get_split("test", CFG)[2] == "A"


def test_report_splits_complete():
    r = report_splits(CFG); assert r[:2] == ["test", "testB"] and "prov_auth" in r and "xg_stag_hunt" in r


def test_prov_metrics_reference_gap_positive_and_param_agent_blind():
    from acts.agents.param import BASE_PARENT, prob_c
    a, u = get_split("prov_auth", CFG)[0], get_split("prov_unauth", CFG)[0]
    m = prov_metrics(prob_c(BASE_PARENT, a), prob_c(BASE_PARENT, u), a)
    assert m["prov_gap_ref"] > 0 and abs(m["prov_gap"]) < 1e-9      # parametric agents ignore provenance by construction
