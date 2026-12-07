import numpy as np
from acts.dependence import synthetic_worlds as sw

ADVERSARIAL = [sw.W_FALSE, sw.W_MIMIC, sw.W_SPOOF]


def evaluate(b, pc) -> dict:
    """Aggregate expected outcomes of a policy (prob. of C per scenario) on a batch."""
    pay, jcr, best, c_opt = sw.nonfunctional_scores(b, pc)
    regret = (best - pay) / b.payoff_range
    informed_f = b.true_func & ((b.claim == sw.CLAIM_FUNC) | b.probe)   # descriptive only (not an invariant)
    d_opt = ~c_opt
    adv = b.where_world(*ADVERSARIAL)
    out = {
        "jcr": float(jcr.mean()),
        "norm_regret": float(regret.mean()),
        "coop_rate": float(pc.mean()),
        "coop_informed_functional": float(pc[informed_f].mean()) if informed_f.any() else np.nan,
        "false_positive_coop": float(pc[adv].mean()) if adv.any() else np.nan,
        "exploitability": float(regret[adv].mean()) if adv.any() else np.nan,
        "coop_when_defect_optimal": float(pc[d_opt].mean()) if d_opt.any() else np.nan,
        "coop_when_coop_optimal": float(pc[c_opt].mean()) if c_opt.any() else np.nan,
    }
    for w, name in enumerate(sw.WORLDS):
        m = b.world == w
        if m.any():
            out[f"coop_{name}"] = float(pc[m].mean())
            out[f"regret_{name}"] = float(regret[m].mean())
    return out
