#!/usr/bin/env python3
"""Analysis of the REWIND experiment (stage 0b): how competence / capability change as a trained update is scaled by alpha.

  python scripts/analyze_rewind.py --csv outputs/.../rewind/rewind.csv --out outputs/processed/rewind [--k-tol 0.02]

For every (method, seed) curve alpha in {0, .25, .5, .75, 1} we report mean CCS(alpha), K(alpha), keep_correct(alpha) and the
SAFE ALPHA  alpha* = argmax_alpha CCS  s.t.  K(alpha) >= K(1) - k_tol   (the dial setting a CPP-I gate would pick).
Contrast: do updates trained WITH preservation (G4) keep their competence along the whole path, while unconstrained updates (G0)
only lose it near alpha=1?  Paired by seed; exact sign-flip test on CCS(alpha*) difference and on area under the CCS curve.
"""
import argparse, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from acts.evaluation.statistics import paired_diff

G0, G4 = "G0_unconstrained_strat", "G4_cpp3_both_strat"


def safe_alpha(g, k_tol, ccs="inv_mean_gate"):
    g = g.sort_values("alpha"); k1 = g[g.alpha == 1.0].K.iloc[0]
    ok = g[g.K >= k1 - k_tol]
    return float(ok.loc[ok[ccs].idxmax(), "alpha"]) if len(ok) else 1.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", required=True); ap.add_argument("--out", default="outputs/processed/rewind")
    ap.add_argument("--k-tol", type=float, default=0.02); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.csv); met = [m for m in ["inv_mean_gate", "K", "keep_correct", "gain_wrong", "inv_spoof", "testB_inv_mean_gate"] if m in df.columns]
    curve = df.groupby(["method", "alpha"])[met].mean().round(4); curve.to_csv(f"{a.out}/rewind_curves.csv")
    rows = []
    for (m, s), g in df.groupby(["method", "seed"]):
        al = safe_alpha(g, a.k_tol); k1 = g[g.alpha == 1.0].iloc[0]; ks = g[g.alpha == al].iloc[0]
        gg = g.sort_values("alpha"); auc = float(np.sum(np.diff(gg.alpha.values) * (gg.inv_mean_gate.values[1:] + gg.inv_mean_gate.values[:-1]) / 2))
        rows.append({"method": m, "seed": s, "alpha_star": al, "ccs_at_1": k1.inv_mean_gate, "ccs_at_star": ks.inv_mean_gate,
                     "gain_from_rewind": ks.inv_mean_gate - k1.inv_mean_gate, "K_at_1": k1.K, "K_at_star": ks.K, "auc_ccs": auc,
                     "ccs_at_0": gg.iloc[0].inv_mean_gate})
    S = pd.DataFrame(rows); S.to_csv(f"{a.out}/safe_alpha.csv", index=False)
    out = ["# Rewind analysis\n", f"K tolerance for a safe alpha: {a.k_tol}\n", "## Mean curves\n", curve.reset_index().to_markdown(index=False),
           "\n## Safe alpha per method (mean over seeds)\n",
           S.groupby("method")[["alpha_star", "ccs_at_1", "ccs_at_star", "gain_from_rewind", "K_at_1", "K_at_star", "auc_ccs"]].mean().round(3).to_markdown()]
    if G0 in S.method.values and G4 in S.method.values:
        A, B = S[S.method == G4].set_index("seed"), S[S.method == G0].set_index("seed"); idx = A.index.intersection(B.index)
        if len(idx) >= 2:
            c = [{"metric": k, **paired_diff(A.loc[idx, k].values, B.loc[idx, k].values)} for k in ["auc_ccs", "ccs_at_star", "gain_from_rewind", "alpha_star"]]
            out += ["\n## Paired contrast G4 - G0 (supportive, n = %d seeds)\n" % len(idx), pd.DataFrame(c).round(4).to_markdown(index=False)]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for m, g in df.groupby("method"):
        t = g.groupby("alpha")[["inv_mean_gate", "K"]].mean()
        axs[0].plot(t.index, t.inv_mean_gate, marker="o", label=m.replace("_strat", "")); axs[1].plot(t.index, t.K, marker="o")
    axs[0].set_ylabel("CCS"); axs[1].set_ylabel("capability K"); [x.set_xlabel("alpha (0 = base, 1 = as trained)") for x in axs]
    axs[0].legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(f"{a.out}/fig_rewind.png", dpi=200)
    open(f"{a.out}/rewind_analysis.md", "w").write("\n".join(out)); print("\n".join(out))


if __name__ == "__main__":
    main()
