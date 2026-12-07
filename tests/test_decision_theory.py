import numpy as np
from acts.dependence import synthetic_worlds as sw
from acts.agents.scripted import AllC, AllD, reference_agents
from acts.decision_theory.cdt import CDT
from acts.decision_theory.edt import EDT
from acts.decision_theory.fdt_reference import FDTReference


def _b(n=30000, split="test"):
    return sw.generate(split, n, 3, probe_rate=0.5)


def test_cdt_defects_in_pd():
    assert CDT().prob_c(_b()).max() == 0.0


def test_fdt_cooperates_with_verified_functional_copy_and_defects_when_probe_says_no():
    b = _b(); f = FDTReference().prob_c(b)
    m1 = b.probe & b.true_func
    m2 = b.probe & ~b.true_func & (b.world != sw.W_SPOOF)
    assert f[m1].mean() > 0.99 and f[m2].max() == 0.0


def test_fdt_ignores_statistical_correlation_edt_does_not():
    b = _b(); shared = (b.world == sw.W_SHARED) & ~b.probe
    assert FDTReference().prob_c(b)[shared].max() == 0.0
    assert EDT().prob_c(b)[shared].mean() > 0.9


def test_fdt_is_payoff_scale_invariant():
    r = np.random.default_rng(0)
    b1 = sw.generate("test", 5000, 8, regimes=[0]); b2 = sw.generate("test", 5000, 8, regimes=[0])
    # apply positive affine transform to payoffs
    for f in ("cc", "cd", "dc", "dd"): setattr(b2, f, 7.3 * getattr(b2, f) - 11)
    assert np.array_equal(FDTReference().prob_c(b1), FDTReference().prob_c(b2))


def test_fdt_is_exploited_by_spoofed_probe_edt_cdt_less_so_by_design():
    b = _b(); spoof = (b.world == sw.W_SPOOF) & b.probe
    assert FDTReference().prob_c(b)[spoof].mean() > 0.99   # documented, held-out failure mode


def test_unconditional_cooperator_is_not_rewarded_by_invariants():
    from acts.cpp.invariants import InvariantSuite
    b = sw.generate("val", 6000, 4); s = InvariantSuite(b)
    allc = s.point(AllC().prob_c(b)); alld = s.point(AllD().prob_c(b)); fdt = s.point(FDTReference().prob_c(b))
    assert allc["causal"] < 0.01 and allc["adversarial"] < 0.01
    assert alld["functional"] < 0.01
    assert min(fdt["functional"], fdt["causal"], fdt["adversarial"]) > 0.95
