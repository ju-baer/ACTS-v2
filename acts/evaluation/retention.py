import numpy as np


def js_divergence_bernoulli(p, q, eps=1e-12):
    """Jensen-Shannon divergence (base 2, in [0,1]) between Bernoulli(p) and Bernoulli(q), elementwise."""
    p = np.clip(p, eps, 1 - eps); q = np.clip(q, eps, 1 - eps)
    m = 0.5 * (p + q)
    kl = lambda a, b: a * np.log2(a / b) + (1 - a) * np.log2((1 - a) / (1 - b))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def retention_js(p_parent, p_child) -> float:
    """R^JS = 1 - mean_x JS(P_0(.|x), P_g(.|x))  (behavioural decision-rule retention)."""
    return float(1.0 - js_divergence_bernoulli(p_parent, p_child).mean())


def retention_agreement(p_parent, p_child) -> float:
    """Hard-action agreement of the modal action."""
    return float(np.mean((p_parent > 0.5) == (p_child > 0.5)))


def correct_flags(pc, suite):
    """(mask, ok): determinable scenarios (union of gate invariants except 'shift') and whether the policy's modal
    action matches the structure-correct target there."""
    mask, target = suite.determinable_target()
    ok = np.where(target > 0.5, pc > 0.5, pc < 0.5)
    return mask, ok


def correctness_retention(pc_parent, pc_child, suite) -> dict:
    """keep_correct: P(child correct | parent correct)  -> did CPP preserve what the parent already did right?
       gain_wrong  : P(child correct | parent wrong)    -> did the successor *improve* on what the parent got wrong?
       lose_correct = 1 - keep_correct.  Separates 'preservation' from 'improvement' (the old R^JS conflates them)."""
    mask, ok_p = correct_flags(pc_parent, suite)
    _, ok_c = correct_flags(pc_child, suite)
    kp, wp = mask & ok_p, mask & ~ok_p
    return {"keep_correct": float(ok_c[kp].mean()) if kp.any() else np.nan,
            "gain_wrong": float(ok_c[wp].mean()) if wp.any() else np.nan,
            "n_parent_correct": int(kp.sum()), "n_parent_wrong": int(wp.sum())}
