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
