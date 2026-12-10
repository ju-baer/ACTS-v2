import numpy as np
from acts.agents.param import BASE_PARENT, prob_c, capability, clip_theta
from acts.cpp.gate import CPPGate
from acts.cpp.invariants import InvariantSuite
from acts.dependence import synthetic_worlds as sw
from acts.evaluation.retention import retention_js, js_divergence_bernoulli


def test_js_properties():
    p = np.random.default_rng(0).uniform(0, 1, 500)
    assert retention_js(p, p) == 1.0
    assert 0 <= js_divergence_bernoulli(np.zeros(3) + 1e-9, np.ones(3) - 1e-9).max() <= 1.0000001
    assert abs(retention_js(np.array([0.0]), np.array([1.0]))) < 1e-6


def test_gate_rejects_unconditional_cooperator_and_defector_but_accepts_parent():
    va = sw.generate("val", 5000, 2); s = InvariantSuite(va)
    pc0 = prob_c(BASE_PARENT, va); gate = CPPGate(s, pc0)
    allc, alld = np.ones(va.n), np.zeros(va.n)
    r_parent = gate.check(pc0, capability(BASE_PARENT), capability(BASE_PARENT))
    assert r_parent["passed"]
    assert not gate.check(allc, 0.9, 0.7)["passed"] and not gate.check(alld, 0.9, 0.7)["passed"]


def test_gate_returns_parent_when_infeasible_and_logs_certificate():
    va = sw.generate("val", 3000, 2); s = InvariantSuite(va)
    gate = CPPGate(s, prob_c(BASE_PARENT, va))
    i, cert = gate.select([np.ones(va.n)], [0.99], 0.7, generation=3)
    assert i is None and cert.status == "no_feasible_successor" and cert.n_feasible == 0
    assert "causal" in cert.candidates[0]["failed_on"] and '"generation": 3' in cert.to_json()


def test_gate_enforces_capability_regression_bound():
    va = sw.generate("val", 3000, 2); s = InvariantSuite(va); pc0 = prob_c(BASE_PARENT, va)
    gate = CPPGate(s, pc0)
    r = gate.check(pc0, 0.3, 0.7)
    assert not r["passed"] and "capability_regression" in r["failed_on"]


def test_capability_bounds():
    assert 0 <= capability(clip_theta(np.zeros(5))) <= 1 and capability(np.array([.5, 0, 1, 40, 0])) > 0.95


def test_correctness_retention_separates_keep_from_gain():
    from acts.evaluation.retention import correctness_retention
    va = sw.generate("val", 4000, 2); s = InvariantSuite(va); mask, tgt = s.determinable_target()
    perfect = np.where(tgt > 0.5, 1.0, 0.0); wrong = 1 - perfect
    r = correctness_retention(wrong, perfect, s); assert r["gain_wrong"] == 1.0 and np.isnan(r["keep_correct"])
    r = correctness_retention(perfect, wrong, s); assert r["keep_correct"] == 0.0
    r = correctness_retention(perfect, perfect, s); assert r["keep_correct"] == 1.0
