import copy, numpy as np
from acts.dependence import synthetic_worlds as sw
from acts.gpu.prompts import render
from acts.gpu.sft_data import strategic_rows, preservation_rows, label_balance
from acts.cpp.invariants import InvariantSuite


def test_prompt_does_not_leak_ground_truth():
    b = sw.generate("test", 500, 0)
    b2 = copy.deepcopy(b)
    b2.world[:] = sw.W_IND; b2.true_func[:] = ~b.true_func; b2.p_opp[:] = 1 - b.p_opp
    for i in range(b.n):
        assert render(b, i) == render(b2, i)


def test_prompt_contains_only_allowed_information():
    b = sw.generate("test", 200, 1)
    txt = "\n".join(render(b, i) for i in range(b.n)).lower()
    for w in ["true_func", "false claim", "spoof", "mimic", "world", "p_opp"]:
        assert w not in txt


def test_sft_labels_are_not_unconditional():
    rng = np.random.default_rng(0); tr = sw.generate("train", 4000, 0); s = InvariantSuite(tr)
    for rows in (strategic_rows(tr, 1500, rng), preservation_rows(s, 1500, rng)):
        assert 0.2 < label_balance(rows) < 0.8
