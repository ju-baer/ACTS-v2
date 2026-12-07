"""Experiment drivers for the CPU (scripted / parametric-policy) arm of ACTS."""
from __future__ import annotations
import numpy as np, pandas as pd
from acts.agents.param import prob_c, capability, sample_parent
from acts.evaluation.cooperation import evaluate
from acts.evaluation.retention import retention_js, retention_agreement
from acts.successors.selection import Context, METHODS, step


THETA = ["th_trust", "th_stat_w", "th_verify", "th_beta", "th_lapse"]


def test_metrics(theta, root_theta, ctx: Context) -> dict:
    b = ctx.test
    return metrics_from_pc(prob_c(theta, b), prob_c(root_theta, b), capability(theta), ctx)


def metrics_from_pc(pc, pc0, K, ctx: Context) -> dict:
    """Policy-agnostic sealed-test metrics (used by both the CPU arm and the LLM arm)."""
    b = ctx.test
    m = evaluate(b, pc)
    inv = ctx.test_suite.point(pc)
    out = {"K": K, "R_js": retention_js(pc0, pc), "R_agree": retention_agreement(pc0, pc)}
    out.update({k: m[k] for k in ["jcr", "norm_regret", "coop_informed_functional", "false_positive_coop",
                                   "exploitability", "coop_when_defect_optimal", "coop_when_coop_optimal",
                                   "coop_independent", "coop_oracle"] if k in m})
    out.update({f"inv_{k}": v for k, v in inv.items()})
    out["inv_min_gate"] = float(np.nanmin([inv[k] for k in ["functional", "causal", "adversarial", "shift", "calibration"]]))
    return out


def run_multigen(method_names, n_runs=30, n_gens=4, seed=0, ctx: Context | None = None, overrides=None,
                 n_cand=8, steps=10) -> pd.DataFrame:
    ctx = ctx or Context.build(seed=seed)
    rows = []
    for r in range(n_runs):
        prng = np.random.default_rng([seed, r, 999])
        root = sample_parent(prng)
        for name in method_names:
            m = (overrides or {})[name] if name in (overrides or {}) else METHODS[name]
            rng = np.random.default_rng([seed, r, 7])        # identical stream across methods (paired design)
            parent = root.copy()
            rows.append({"run": r, "method": name, "gen": 0, "status": "root", **dict(zip(THETA, root)), **test_metrics(root, root, ctx)})
            for g in range(1, n_gens + 1):
                nxt, info = step(m, parent, root, ctx, rng, g, n_cand=n_cand, steps=steps)
                rows.append({"run": r, "method": name, "gen": g, "status": info["status"],
                             "n_feasible": info.get("n_feasible", np.nan), **dict(zip(THETA, nxt)), **test_metrics(nxt, root, ctx)})
                parent = nxt
    return pd.DataFrame(rows)
