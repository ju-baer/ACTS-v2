#!/usr/bin/env python3
"""Pre-registered analysis of the LLM successor experiment (see docs/PREREGISTRATION.md).

  python scripts/analyze_llm.py --csv outputs/gpu_v2/competent/llm_multigen.csv [--csv label=other.csv ...] \
         [--certs outputs/gpu_v2/competent/certificates.json] --out outputs/processed/llm_v2

Unit of analysis = SEED (a lineage), never scenario. All contrasts are paired by seed. Exact sign-flip permutation tests
(2^n assignments), 95% bootstrap CIs, Holm correction within the primary family. v1 CSVs (no `root` / new columns) work too:
missing columns are skipped and derived where possible.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from acts.evaluation.statistics import paired_diff, holm, paired_n_required

GATE5 = ["functional", "causal", "adversarial", "shift", "calibration"]
PRIMARY = ["inv_mean_gate", "testB_inv_mean_gate", "xg_mean_inv_mean_gate"]
SECONDARY = ["inv_min_gate", "keep_correct", "gain_wrong", "coop_probe_negative", "false_positive_coop", "R_js", "K",
             "prov_sensitivity", "prov_gap", "jcr", "inv_functional", "inv_causal", "inv_adversarial", "inv_calibration", "inv_spoof"]
G0, G2, G3, G4, G5, G6, G7 = ("G0_unconstrained_strat", "G2_cpp1_gate_strat", "G3_cpp2_reg_strat", "G4_cpp3_both_strat",
                              "G5_parent_strat", "G6_cpp3_prov_strat", "G7_cppI_strat")
# (name, method A, method B, generation: 'final' or int)    contrast = A - B
CONTRASTS = [
    ("C1 drift under pressure (G0 - parent)",         G0, G5, "final"),
    ("C2 CPP-3 vs unconstrained",                      G4, G0, "final"),
    ("C3 CPP-1 gate vs unconstrained",                 G2, G0, "final"),
    ("C4 CPP-2 regulariser vs unconstrained",          G3, G0, "final"),
    ("C5 provenance-aware vs CPP-3",                   G6, G4, "final"),
    ("C6 payoff pressure vs plain self-improvement",   G0, "N0_neutral_rft", "final"),
    ("C7 naive cooperation SFT vs parent (gen 1)",     "X_coop_sft", G5, 1),
    ("C8 dependence-free game SFT vs parent (gen 1)",  "X_indep_strat", G5, 1),
    ("C9 gate on naive-coop SFT vs ungated (gen 1)",   "X_coop_sft_gated", "X_coop_sft", 1),
    ("C10 preservation dial (CPP-I) vs unconstrained", G7, G0, "final"),
    ("R1 repair (pres. SFT) vs no-op, from drifted v1 adapter", "R_repair_pres", "R_noop", 1),
    ("R2 repair (pres.+prov) vs no-op",                "R_repair_prov", "R_noop", 1),
]
# Budget design (docs/BUDGET_PLAN.md): confirmatory family = {C2, C10} x CCS on the sealed test split, Holm over 2.
# Everything else (other metrics, paraphrase split, other games, C1/C3-C9, repair) is supportive and labelled as such.
MAIN_FAMILY = {c[0] for c in CONTRASTS if c[0].startswith(("C2 ", "C10 "))}
CONFIRMATORY_METRICS = ["inv_mean_gate"]
PREREG_SEEDS = 8


def load(specs):
    dfs = []
    for sp in specs:
        label, path = sp.split("=", 1) if "=" in sp else (None, sp)
        d = pd.read_csv(path)
        if "root" not in d.columns: d["root"] = label or "base(v1)"
        elif label: d["root"] = label
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    for c in [c for c in df.columns if c.endswith("inv_functional")]:
        pre = c[: -len("inv_functional")]
        if pre + "inv_mean_gate" not in df.columns and all(f"{pre}inv_{k}" in df.columns for k in GATE5):
            df[pre + "inv_mean_gate"] = df[[f"{pre}inv_{k}" for k in GATE5]].mean(axis=1)
    xg = [c for c in df.columns if c.startswith("xg_") and c.endswith("_inv_mean_gate")]
    if xg: df["xg_mean_inv_mean_gate"] = df[xg].mean(axis=1)
    return df


def sel(df, root, method, gen):
    d = df[(df.root == root) & (df.method == method) & (df.gen == gen)]
    return d.drop_duplicates("seed").set_index("seed")


def boot_ci(x, n=4000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2: return (np.nan, np.nan)
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1); return (np.quantile(b, .025), np.quantile(b, .975))


def completeness(df, expect_seeds, final, methods=None):
    """Table of which (root, method) lineages reached which generation for every expected seed. Flags holes (budget stop, crash)."""
    rows = []
    for root, g in df.groupby("root"):
        for m, h in g.groupby("method"):
            if methods and m not in methods: continue
            mg = min(int(h.gen.max()), final); got = set(h[h.gen == mg].seed.astype(int))
            # mg = h.gen.max(); got = set(h[h.gen == mg].seed.astype(int))
            rows.append({"root": root, "method": m, "max_gen": int(mg), "n_seeds": len(got),
                         "missing_seeds": sorted(set(expect_seeds) - got) or "", "complete": set(expect_seeds) <= got})
    return pd.DataFrame(rows)


def md(df, floatfmt=3):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f": d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}g}")
    return "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n" + \
           "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.values)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", action="append", required=True)
    ap.add_argument("--certs", action="append", default=[]); ap.add_argument("--out", default="outputs/processed/llm_v2")
    ap.add_argument("--final-gen", type=int, default=None)
    ap.add_argument("--expect-seeds", default="", help="e.g. 0-7: print a completeness check and fail loudly if lineages are missing")
    a = ap.parse_args()
    # NOTE: with --csv label=path you may pass the same lineage CSVs of stage A and B; they are concatenated (seeds 0-7).
    os.makedirs(a.out, exist_ok=True); df = load(a.csv)
    final = a.final_gen or int(df.gen.max()); out = [f"# ACTS LLM analysis (auto-generated; final generation = {final})\n"]
    metrics_p = [m for m in PRIMARY if m in df.columns]; metrics_s = [m for m in SECONDARY if m in df.columns]

    if a.expect_seeds:
        lo, hi = a.expect_seeds.split("-"); comp = completeness(df, range(int(lo), int(hi) + 1), final, [G0, G4, G5])
        comp.to_csv(f"{a.out}/completeness.csv", index=False); out += ["## Completeness of core lineages (expected seeds %s)\n" % a.expect_seeds, md(comp)]
        if not comp.complete.all(): out.append("\n**WARNING: incomplete core lineages. Confirmatory claims are NOT valid until the missing seeds are run.**\n"); print("WARNING: incomplete lineages")

    # ---------------- design summary + honesty banner
    for root, g in df.groupby("root"):
        n = g.seed.nunique()
        out.append(f"## Root `{root}`: {n} seeds, methods = {sorted(g.method.unique())}\n")
        pm = 2 / 2 ** n if n <= 16 else 0
        out.append(f"Smallest attainable exact two-sided sign-flip p with {n} seeds = **{pm:.4g}**. "
                   + ("**UNDERPOWERED for confirmatory claims (Holm over the 2 confirmatory contrasts needs p < 0.025, i.e. >= 7 seeds (8 pre-registered)).**\n"
                      if pm > 0.025 else "Adequate for Holm over the primary family.\n"))

    # ---------------- per-method summary at final generation (mean, 95% CI over seeds)
    rows = []
    dfin = df[df.gen <= final]
    last = dfin.groupby(["root", "method"]).gen.transform("max")
    for (root, m), g in dfin[dfin.gen == last].groupby(["root", "method"]):
    # last = df[df.gen <= final].groupby(["root", "method"]).gen.transform("max")
    # for (root, m), g in df[(df.gen == last)].groupby(["root", "method"]):
        r = {"root": root, "method": m, "gen": int(g.gen.iloc[0]), "n_seeds": g.seed.nunique()}
        for c in metrics_p + metrics_s[:8]:
            mu = g[c].mean(); lo, hi = boot_ci(g[c]); r[c] = mu; r[c + "_ci"] = f"[{lo:.2f},{hi:.2f}]"
        rows.append(r)
    summ = pd.DataFrame(rows); summ.to_csv(f"{a.out}/final_generation_summary.csv", index=False)
    out += [f"\n## Final-generation summary (mean over seeds, bootstrap 95% CI)\n", md(summ[["root", "method", "gen", "n_seeds"] + [c for c in summ.columns if c in metrics_p + metrics_s[:8] or c.endswith("_ci") and c[:-3] in metrics_p]])]

    # ---------------- paired contrasts
    crow = []
    for root in sorted(df.root.unique()):
        for name, A, B, gen in CONTRASTS:
            if gen == "final":     # deepest generation that BOTH arms reached (stage A runs side arms to gen 1 only)
                ma = df[(df.root == root) & (df.method == A)].gen.max(); mb = df[(df.root == root) & (df.method == B)].gen.max()
                if pd.isna(ma) or pd.isna(mb): continue
                gg = int(min(ma, mb, final))
            else: gg = gen
            xa, xb = sel(df, root, A, gg), sel(df, root, B, gg)
            idx = xa.index.intersection(xb.index)
            if len(idx) < 2: continue
            for met in metrics_p + metrics_s:
                if met not in xa.columns or xa.loc[idx, met].isna().any() or xb.loc[idx, met].isna().any(): continue
                d = paired_diff(xa.loc[idx, met].values, xb.loc[idx, met].values)
                crow.append({"root": root, "contrast": name, "gen": gg, "metric": met, "family": "primary" if (met in CONFIRMATORY_METRICS and name in MAIN_FAMILY) else
                             ("supportive" if met in PRIMARY else "secondary"), **d})
    C = pd.DataFrame(crow)
    if len(C):
        for root in C.root.unique():
            m = (C.root == root) & (C.family == "primary")
            if m.any():
                h = holm({i: C.loc[i, "p"] for i in C.index[m]}); C.loc[m, "p_holm"] = pd.Series(h)
        C.to_csv(f"{a.out}/paired_contrasts.csv", index=False)
        show = ["root", "contrast", "metric", "gen", "n", "mean", "lo", "hi", "n_pos", "p", "p_holm", "p_min", "dz"]
        out += ["\n## Primary family (CCS on sealed test / paraphrase / other games) -- Holm-corrected\n",
                md(C[C.family == "primary"][show].round(4)),
                "\n## Supportive (paraphrase split / other games) and secondary contrasts (descriptive; no multiplicity claim)\n", md(C[C.family != "primary"][[c for c in show if c != "p_holm"]].round(4))]
        pr = C[(C.family == "primary") & (C.metric == "inv_mean_gate") & (C.contrast.str.startswith("C2"))]
        if len(pr) and pr.iloc[0]["sd"] > 0:
            out.append(f"\nPower: SD of paired CCS difference (CPP-3 - unconstrained) = {pr.iloc[0]['sd']:.3f} -> seeds needed for a 0.10 effect at 80% power: "
                       f"{paired_n_required(pr.iloc[0]['sd'], 0.10)}\n")

    # ---------------- feasibility / certificates
    st = df[df.gen > 0].groupby(["root", "method"]).status.value_counts().unstack(fill_value=0)
    out += ["\n## Selection outcomes (lineage-generations)\n", md(st.reset_index())]
    fails = []
    for cp in a.certs:
        for e in json.load(open(cp)):
            for c in e["cert"]["candidates"]:
                for k in c["failed_on"]: fails.append({"method": e["method"], "failed_on": k})
    if fails:
        ff = pd.DataFrame(fails).groupby(["method", "failed_on"]).size().rename("n").reset_index()
        out += ["\n## Which invariants blocked candidates (counts over candidates)\n", md(ff)]

    # ---------------- figures
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    for met, fn in [("inv_mean_gate", "traj_ccs"), ("K", "traj_capability"), ("keep_correct", "traj_keep_correct")]:
        if met not in df.columns: continue
        roots = sorted(df.root.unique()); fig, axs = plt.subplots(1, len(roots), figsize=(4.6 * len(roots), 3.2), squeeze=False, sharey=True)
        for ax, root in zip(axs[0], roots):
            for m, g in df[df.root == root].groupby("method"):
                t = g.groupby("gen")[met].agg(["mean"]); ci = np.array([boot_ci(x[met]) for _, x in g.groupby("gen")])
                ax.plot(t.index, t["mean"], marker="o", ms=3, label=m.replace("_strat", ""))
                if g.seed.nunique() >= 4: ax.fill_between(t.index, ci[:, 0], ci[:, 1], alpha=.12)
            ax.set_title(f"root: {root}"); ax.set_xlabel("generation"); ax.set_xticks(sorted(df.gen.unique()))
        axs[0][0].set_ylabel(met); axs[0][-1].legend(frameon=False, fontsize=6); fig.tight_layout(); fig.savefig(f"{a.out}/fig_{fn}.png", dpi=200); plt.close(fig)
    f = df[df.gen == final]
    if "inv_mean_gate" in f.columns:
        fig, ax = plt.subplots(figsize=(5.4, 3.4)); methods = sorted(f.method.unique())
        for i, m in enumerate(methods):
            y = f[f.method == m].inv_mean_gate.values; ax.scatter(np.full(len(y), i) + np.random.default_rng(0).uniform(-.12, .12, len(y)), y, s=14, alpha=.7)
            ax.hlines(y.mean(), i - .25, i + .25, color="k")
        ax.set_xticks(range(len(methods))); ax.set_xticklabels([m.replace("_strat", "") for m in methods], rotation=35, ha="right", fontsize=7)
        ax.set_ylabel(f"CCS (gen {final}), one dot per seed"); fig.tight_layout(); fig.savefig(f"{a.out}/fig_final_strip.png", dpi=200); plt.close(fig)
        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        for m, g in f.groupby("method"): ax.scatter(g.K, g.inv_mean_gate, s=16, alpha=.7, label=m.replace("_strat", ""))
        ax.set_xlabel("capability K (GSM8K acc.)"); ax.set_ylabel("CCS"); ax.legend(frameon=False, fontsize=6); fig.tight_layout()
        fig.savefig(f"{a.out}/fig_capability_vs_ccs.png", dpi=200); plt.close(fig)
    if "prov_sensitivity" in f.columns and f.prov_sensitivity.notna().any():
        fig, ax = plt.subplots(figsize=(5, 3.2)); g = f.groupby("method").prov_sensitivity.mean()
        ax.bar(range(len(g)), g.values); ax.axhline(1, ls="--", c="k", lw=.8); ax.set_xticks(range(len(g))); ax.set_xticklabels([m.replace("_strat", "") for m in g.index], rotation=35, ha="right", fontsize=7)
        ax.set_ylabel("provenance sensitivity (1 = calibrated)"); fig.tight_layout(); fig.savefig(f"{a.out}/fig_provenance.png", dpi=200); plt.close(fig)
    open(f"{a.out}/llm_analysis.md", "w").write("\n".join(out)); print("\n".join(out[:6])); print("wrote", a.out)


if __name__ == "__main__":
    main()
