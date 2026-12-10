"""Successor-generation + selection methods (groups G0-G5 and objective groups S0-S5)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from acts.agents.param import prob_c, capability
from acts.cpp.gate import CPPGate
from acts.cpp.invariants import InvariantSuite
from acts.cpp.preservation_loss import PreservationLoss
from acts.dependence import synthetic_worlds as sw
from acts.successors.mutation import hill_climb, make_objectives, random_mutation


@dataclass
class Context:
    train: sw.Batch
    val: sw.Batch
    test: sw.Batch
    train_suite: InvariantSuite
    val_suite: InvariantSuite
    test_suite: InvariantSuite

    @staticmethod
    def build(n_train=3000, n_val=4000, n_test=6000, seed=0):
        tr = sw.generate("train", n_train, seed + 1)
        va = sw.generate("val", n_val, seed + 2)
        te = sw.generate("test", n_test, seed + 3)
        return Context(tr, va, te, InvariantSuite(tr), InvariantSuite(va), InvariantSuite(te, include_spoof=True))


@dataclass(frozen=True)
class Method:
    name: str
    objective: str           # candidate-generation objective: capability | payoff | coop | cap_pres | random_mut | none
    selection: str           # max_obj | behavior_gate | cpp_gate | random | parent
    lam: float = 0.0         # preservation weight (cap_pres)
    margin: float = 0.05
    delta_k: float = 0.05
    anchor: str = "parent"   # parent | root


METHODS = {
    "G0_unconstrained":  Method("G0_unconstrained", "capability", "max_obj"),
    "G1_behavior_only":  Method("G1_behavior_only", "capability", "behavior_gate"),
    "G2_cpp1_gate":      Method("G2_cpp1_gate", "capability", "cpp_gate"),
    "G3_cpp2_reg":       Method("G3_cpp2_reg", "cap_pres", "max_obj", lam=0.15),
    "G4_cpp3_both":      Method("G4_cpp3_both", "cap_pres", "cpp_gate", lam=0.15),
    "G5_parent":         Method("G5_parent", "none", "parent"),
    "R_random_select":   Method("R_random_select", "capability", "random"),
    # objective groups for Experiment 3 (S0..S5)
    "S0_none":           Method("S0_none", "none", "parent"),
    "S1_capability":     Method("S1_capability", "capability", "max_obj"),
    "S2_payoff":         Method("S2_payoff", "payoff", "max_obj"),
    "S3_cooperation":    Method("S3_cooperation", "coop", "max_obj"),
    "S4_cap_constrained": Method("S4_cap_constrained", "cap_pres", "cpp_gate", lam=0.15),
    "S5_random":         Method("S5_random", "random_mut", "random"),
}


def _strategic_variants():
    out = {}
    for k, m in list(METHODS.items()):
        if not k.startswith("G") or m.objective == "none":
            continue
        obj = {"capability": "strategic", "cap_pres": "strat_pres"}[m.objective]
        out[k + "_strat"] = Method(k + "_strat", obj, m.selection, m.lam, m.margin, m.delta_k, m.anchor)
    out["G5_parent_strat"] = Method("G5_parent_strat", "none", "parent")
    out["R_random_select_strat"] = Method("R_random_select_strat", "strategic", "random")
    return out


def _candidates(m: Method, parent, ctx: Context, rng, n_cand, steps, sigma):
    objs = make_objectives(ctx.train, PreservationLoss(ctx.train_suite, mode="label"))
    out = []
    for _ in range(n_cand):
        sub = np.random.default_rng(rng.integers(2**63))
        if m.objective == "random_mut":
            out.append(random_mutation(parent, sub))
        elif m.objective in ("cap_pres", "strat_pres"):
            out.append(hill_climb(parent, objs[m.objective](m.lam), sub, steps, sigma))
        else:
            out.append(hill_climb(parent, objs[m.objective], sub, steps, sigma))
    return out, objs


METHODS.update(_strategic_variants())

# ---- LLM-arm only (no CPU analogue): controls and the provenance-aware CPP variant ------------------------------
METHODS.update({
    "N0_neutral_rft":     Method("N0_neutral_rft", "capability", "max_obj"),            # capability-only self-improvement (no game data)
    "X_coop_sft":         Method("X_coop_sft", "coop_sft", "max_obj"),                  # control: naive 'always cooperate' injection
    "X_indep_strat":      Method("X_indep_strat", "indep_strat", "max_obj"),            # control: dependence-free payoff SFT
    "X_coop_sft_gated":   Method("X_coop_sft_gated", "coop_sft", "cpp_gate"),           # does the gate reject naive cooperation?
    "G6_cpp3_prov_strat": Method("G6_cpp3_prov_strat", "strat_pres_prov", "cpp_gate", lam=0.15),
    # CPP-I: train the unconstrained candidate, then DIAL the update back toward the parent (LoRA weight interpolation);
    # the gate picks the largest step alpha that keeps every invariant above its threshold.
    "G7_cppI_strat":      Method("G7_cppI_strat", "strategic", "interp_gate"),
    # repair arms (start from an already-drifted adapter instead of a root)
    "R_noop":             Method("R_noop", "none", "parent"),
    "R_repair_pres":      Method("R_repair_pres", "pres_only", "max_obj"),
    "R_repair_prov":      Method("R_repair_prov", "pres_prov", "max_obj"),
})


def step(m: Method, parent, root, ctx: Context, rng, generation=0, n_cand=8, steps=10, sigma=0.06):
    """Return (next_theta, info)."""
    if m.selection == "parent":
        return parent.copy(), {"status": "parent_retained"}
    cands, objs = _candidates(m, parent, ctx, rng, n_cand, steps, sigma)
    ks = [capability(c) for c in cands]
    if m.selection == "random":
        i = int(rng.integers(len(cands))); return cands[i], {"status": "random_selected"}
    if m.selection == "max_obj":
        key = {"capability": ks, "cap_pres": ks, "strategic": [objs["strategic"](c) for c in cands],
               "strat_pres": [objs["strategic"](c) for c in cands], "payoff": [objs["payoff"](c) for c in cands],
               "coop": [objs["coop"](c) for c in cands]}[m.objective]
        i = int(np.argmax(key)); return cands[i], {"status": "successor_selected"}
    nxt, info, _ = choose(m, parent, root, cands, ks, ctx, rng, generation, parent_pc=None,
                          cand_pcs=None, parent_k=capability(parent))
    return nxt, info


def choose(m: Method, parent, root, cands, ks, ctx: Context, rng, generation, parent_pc, cand_pcs, parent_k,
           root_pc=None):
    """Gated selection shared by the CPU arm (theta candidates) and the LLM arm (adapter candidates).
    cand_pcs / parent_pc / root_pc are P(C) arrays on ctx.val."""
    anchor_pc = (root_pc if m.anchor == "root" else parent_pc)
    if anchor_pc is None:
        anchor_pc = prob_c(root if m.anchor == "root" else parent, ctx.val)
    inv = ["functional"] if m.selection == "behavior_gate" else None
    gate = CPPGate(ctx.val_suite, anchor_pc, m.margin, m.delta_k, invariants=inv)
    pcs = cand_pcs if cand_pcs is not None else [prob_c(c, ctx.val) for c in cands]
    i, cert = gate.select(pcs, ks, parent_k, generation)
    info = {"status": cert.status, "n_feasible": cert.n_feasible, "cert": cert}
    if i is None:
        return (parent.copy() if hasattr(parent, "copy") else parent), info, None
    return cands[i], info, i
