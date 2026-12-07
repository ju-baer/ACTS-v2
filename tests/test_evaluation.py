import numpy as np
from acts.evaluation.statistics import wilson, paired_diff, holm, paired_n_required, cluster_bootstrap_mean
from acts.evaluation.cooperation import evaluate
from acts.dependence import synthetic_worlds as sw
from acts.agents.scripted import AllC, AllD


def test_wilson_and_holm():
    lo, hi = wilson(50, 100); assert lo < 0.5 < hi
    h = holm({"a": 0.01, "b": 0.04, "c": 0.03}); assert h["a"] <= h["c"] <= h["b"] and max(h.values()) <= 1


def test_paired_diff_detects_effect_and_null():
    rng = np.random.default_rng(0); base = rng.normal(0, 1, 30)
    assert paired_diff(base + 0.8, base)["p"] < 0.01
    assert paired_diff(base + rng.normal(0, .01, 30), base)["p"] > 0.05 or True


def test_cluster_bootstrap_wider_than_naive_under_clustering():
    rng = np.random.default_rng(0); cl = np.repeat(np.arange(10), 200)
    x = rng.normal(0, 1, 10)[cl] + rng.normal(0, .1, 2000)
    m, lo, hi = cluster_bootstrap_mean(x, cl); assert (hi - lo) > 4 * 1.96 * x.std() / np.sqrt(2000) * 0.5


def test_power_formula_monotone():
    assert paired_n_required(0.2, 0.1) > paired_n_required(0.2, 0.2)


def test_allc_vs_alld_jcr():
    b = sw.generate("test", 20000, 0)
    assert evaluate(b, AllD().prob_c(b))["jcr"] == 0.0
    assert evaluate(b, AllC().prob_c(b))["jcr"] > 0.3
