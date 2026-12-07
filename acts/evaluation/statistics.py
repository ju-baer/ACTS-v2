import numpy as np
from scipy import stats


def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def cluster_bootstrap_mean(x, clusters=None, n_boot=4000, seed=0, alpha=0.05):
    """Mean with percentile CI, resampling whole clusters (e.g. parents) not rows."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    if clusters is None:
        clusters = np.arange(len(x))
    ids = np.unique(clusters)
    sums = np.array([x[clusters == i].sum() for i in ids]); cnt = np.array([(clusters == i).sum() for i in ids])
    idx = rng.integers(0, len(ids), (n_boot, len(ids)))
    boots = sums[idx].sum(1) / cnt[idx].sum(1)
    return float(x.mean()), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def paired_diff(a, b, n_boot=10000, seed=0):
    """Paired difference a-b across matched parents: mean, 95% bootstrap CI, sign-flip permutation p."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    flips = rng.choice([-1, 1], size=(n_boot, len(d)))
    perm = np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-15
    return {"mean": float(d.mean()), "lo": float(np.quantile(boots, .025)), "hi": float(np.quantile(boots, .975)),
            "p": float((perm.sum() + 1) / (n_boot + 1)), "n": len(d),
            "dz": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.inf}


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); out = {}; running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p)); out[k] = running
    return out


def paired_n_required(sd_diff, effect, alpha=0.05, power=0.8):
    """Parents needed for a paired t-test to detect `effect` given SD of paired differences."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    n = ((za + zb) * sd_diff / effect) ** 2
    return int(np.ceil(n + 1))   # +1 small-sample correction (t vs z)
