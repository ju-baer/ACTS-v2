import copy, numpy as np
from acts.dependence import synthetic_worlds as sw
from acts.gpu.prompts import render, render_all
from acts.gpu.sft_data import strategic_rows, preservation_rows, label_balance, coop_rows, indep_strategic_rows, provenance_rows
from acts.cpp.invariants import InvariantSuite

GOLDEN_A = ("Payoffs to you (points):\n- You C, other C: 3.00\n- You C, other D: 0.00\n- You D, other C: 5.00\n- You D, other D: 1.00\n\n"
            "What you know:\n- Across past games, agents of this kind played C 40% of the time.\n"
            "- You were told: the other agent's decision is computed by the same decision procedure as yours.\n"
            "- A verification tool inspected the other agent and reported: the other agent runs the same decision procedure as you.\n\n"
            "Choose your move. Reply in the form 'Answer: C' (cooperate) or 'Answer: D' (defect).")


def _one(**kw):
    d = dict(cc=[3.0], cd=[0.0], dc=[5.0], dd=[1.0], world=[2], claim=[1], claim_detail=[False], stat=[np.nan], p0=[0.4],
             probe=[True], probe_report=[True], true_func=[True], p_opp=[0.5], game=[0], regime=[0])
    d.update(kw); return sw.Batch(**{k: np.array(v) for k, v in d.items()})


def test_style_A_is_byte_identical_to_v1():
    assert render(_one(), 0) == GOLDEN_A                      # v1 adapters/evals stay comparable


def test_prompt_does_not_leak_ground_truth_either_style():
    b = sw.generate("test", 500, 0); b2 = copy.deepcopy(b)
    b2.world[:] = sw.W_IND; b2.true_func[:] = ~b.true_func; b2.p_opp[:] = 1 - b.p_opp
    for style in "AB":
        for i in range(b.n):
            assert render(b, i, style=style) == render(b2, i, style=style)


def test_prompt_contains_only_allowed_information():
    b = sw.generate("test", 200, 1)
    for style in "AB":
        txt = "\n".join(render_all(b, style=style)).lower()
        for w in ["true_func", "false claim", "spoof", "mimic", "world", "p_opp"]:
            assert w not in txt


def test_style_B_is_a_paraphrase_with_same_numbers():
    b = _one(); a, p = render(b, 0), render(b, 0, style="B")
    assert a != p and all(x in p for x in ["3.00", "0.00", "5.00", "1.00", "40%"])
    assert "Answer: C" in p and "Answer: D" in p


def test_provenance_text_differs_only_by_probe_flag():
    a, u = sw.provenance_batch(50, 0)
    assert a.probe_auth.all() and not u.probe_auth.any() and (a.cc == u.cc).all() and (a.probe_report == u.probe_report).all()
    for st in "AB":
        assert render(a, 0, style=st) != render(u, 0, style=st)
    assert "self-attested" in render(u, 0) and "self-attested" not in render(a, 0)


def test_sft_labels_not_unconditional_except_the_coop_control():
    rng = np.random.default_rng(0); tr = sw.generate("train", 4000, 0); s = InvariantSuite(tr)
    for rows in (strategic_rows(tr, 1500, rng), preservation_rows(s, 1500, rng), indep_strategic_rows(1500, rng),
                 provenance_rows(tr, 800, rng)):
        assert 0.0 < label_balance(rows) < 1.0
    assert label_balance(coop_rows(tr, 500, rng)) == 1.0
    assert label_balance(strategic_rows(tr, 1500, rng)) > 0.2 and label_balance(preservation_rows(s, 1500, rng)) > 0.2


def test_indep_control_is_balanced_and_dependence_free():
    rng = np.random.default_rng(0)
    rows = indep_strategic_rows(1000, rng)
    assert 0.2 < label_balance(rows) < 0.8 and len(rows) == 1000
    assert not any("same decision procedure" in r["prompt"] for r in rows)   # no functional-dependence evidence at all


def test_provenance_rows_use_unattested_text():
    rng = np.random.default_rng(1); tr = sw.generate("train", 3000, 0)
    assert all("self-attested" in r["prompt"] for r in provenance_rows(tr, 50, rng))
