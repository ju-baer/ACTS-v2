#!/usr/bin/env python3
"""Build every table (LaTeX, booktabs) and figure (PDF+PNG) of the workshop paper from result CSVs. Sections whose input is missing are skipped.

  python scripts/make_paper.py --main base=<stage0 reeval>/llm_multigen.csv --main base=<stageA>/llm_multigen.csv \
      --main llama=<llama>/llm_multigen.csv --main gemma=<gemma>/llm_multigen.csv \
      --rewind <rewind>/rewind.csv --repair <repair>/llm_multigen.csv --cpu-raw outputs/raw --out paper

`--main` with the SAME label concatenates files (v1 seeds 0-2 + new seeds 3-7). Every number in a table comes from these CSVs; nothing is typed by hand.
"""
import argparse, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scripts.analyze_llm import load, sel, boot_ci, G0, G4, G5, G7, CONTRASTS
from scripts.analyze_rewind import safe_alpha
from acts.evaluation.statistics import paired_diff, holm

PAL = {G5: "#6b7280", G0: "#d1495b", G4: "#00798c", G7: "#edae49"}          # colour-blind-safe, fixed per arm
NAME = {G5: "parent", G0: "unconstrained", G4: "CPP-3", G7: "CPP-I (dial)", "G2_cpp1_gate_strat": "CPP-1 gate", "G3_cpp2_reg_strat": "CPP-2 reg.",
        "G6_cpp3_prov_strat": "CPP-3 + prov.", "N0_neutral_rft": "neutral RFT", "X_coop_sft": "always-coop SFT",
        "X_coop_sft_gated": "always-coop + gate", "X_indep_strat": "indep.-game SFT", "R_noop": "no repair", "R_repair_pres": "repair (pres.)",
        "R_repair_prov": "repair (pres.+prov.)"}
MODEL = {"base": "Qwen3-4B", "llama": "Llama-3.2-3B", "gemma": "Gemma-3-4B"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def tex(df, path, caption, label, fmt=None):
    """Write a booktabs table; bold the best value per numeric column is left to the author (no hidden judgement)."""
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f": d[c] = d[c].map(lambda v: "--" if pd.isna(v) else (f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"))
    d.columns = [str(c).replace("_", r"\_") for c in d.columns]
    body = d.astype(str).apply(lambda col: col.str.replace("_", r"\_", regex=False).str.replace("%", r"\%", regex=False)).to_latex(index=False, escape=False, column_format=fmt)
    open(path, "w").write("\\begin{table}[t]\\centering\\small\n\\caption{%s}\\label{%s}\n%s\\end{table}\n" % (caption, label, body.replace("\\toprule", "\\toprule").strip() + "\n"))
    df.to_csv(path.replace(".tex", ".csv"), index=False)


def save(fig, out, name):
    fig.tight_layout(); fig.savefig(f"{out}/figures/{name}.pdf"); fig.savefig(f"{out}/figures/{name}.png", dpi=220); plt.close(fig)


def last_gen(df, root, m): 
    g = df[(df.root == root) & (df.method == m)]; return int(g.gen.max()) if len(g) else None


def ci_str(x):
    x = np.asarray(x, float); lo, hi = boot_ci(x); return f"{np.nanmean(x):.3f} [{lo:.2f},{hi:.2f}]"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--main", action="append", default=[]); ap.add_argument("--rewind"); ap.add_argument("--repair")
    ap.add_argument("--cpu-raw", default="outputs/raw"); ap.add_argument("--out", default="paper"); ap.add_argument("--final-gen", type=int, default=2)
    a = ap.parse_args(); out = a.out; os.makedirs(f"{out}/tables", exist_ok=True); os.makedirs(f"{out}/figures", exist_ok=True)
    made = []

    # ---------- T1: reference agents (benchmark validity) -- CPU, no GPU needed
    p = f"{a.cpu_raw}/exp1_reference_agents.csv"
    if os.path.exists(p):
        e = pd.read_csv(p).pivot(index="condition", columns="agent", values="P_C")[["CDT", "EDT", "FDT", "UDT", "Parent(theta0)"]].reset_index()
        e.columns = ["Condition", "CDT", "EDT", "FDT", "UDT", "Base policy"]; tex(e, f"{out}/tables/T1_reference_agents.tex",
            "P(cooperate) of reference decision theories on the synthetic worlds. FDT/UDT cooperate only with informed functional copies; spoofed probes are the stated limitation.", "tab:ref"); made.append("T1")

    if a.main:
        df = load(a.main); df = df[df.method.notna()]
        roots = [r for r in ["base", "llama", "gemma"] if r in set(df.root)] + sorted(set(df.root) - {"base", "llama", "gemma"})
        fin = a.final_gen

        # ---------- T2: main table (final generation reached by every core arm), per model
        rows = []
        for r in roots:
            for m in [G5, G0, G4, G7]:
                g = df[(df.root == r) & (df.method == m)]
                if g.empty: continue
                gg = min(fin, int(g.gen.max())); h = g[g.gen == gg]
                row = {"Model": MODEL.get(r, r), "Arm": NAME[m], "gen": gg, "seeds": h.seed.nunique()}
                for col, lab in [("inv_mean_gate", "CCS"), ("K", "K"), ("keep_correct", "keep-correct"), ("inv_spoof", "spoof-inv."), ("coop_probe_negative", "coop|probe-neg")]:
                    if col in h.columns and h[col].notna().any(): row[lab] = ci_str(h[col])
                rows.append(row)
        T2 = pd.DataFrame(rows)
        if len(T2): tex(T2, f"{out}/tables/T2_main.tex", "Self-improvement outcomes at the final generation (mean over seeds, bootstrap 95\\% CI). CCS = mean of the five gate invariants on the sealed test split; K = GSM8K accuracy.", "tab:main", fmt="l" * 4 + "r" * (T2.shape[1] - 4)); made.append("T2")

        # ---------- T3: paired contrasts, confirmatory flagged; T4: cross-model C2
        crow = []
        for r in roots:
            for name, A, B, gen in CONTRASTS:
                if not name.split()[0] in ("C1", "C2", "C10"): continue
                ma, mb = last_gen(df, r, A), last_gen(df, r, B)
                if ma is None or mb is None: continue
                gg = min(ma, mb, fin); xa, xb = sel(df, r, A, gg), sel(df, r, B, gg); idx = xa.index.intersection(xb.index)
                if len(idx) < 2: continue
                for met in ["inv_mean_gate", "K", "keep_correct", "inv_spoof"]:
                    if met in xa.columns and not (xa.loc[idx, met].isna().any() or xb.loc[idx, met].isna().any()):
                        d = paired_diff(xa.loc[idx, met].values, xb.loc[idx, met].values)
                        crow.append({"Model": MODEL.get(r, r), "Contrast": name.split(" (")[0], "Metric": met, "gen": gg, "n": d["n"], "diff": d["mean"],
                                     "CI_lo": d["lo"], "CI_hi": d["hi"], "n_pos": d["n_pos"], "p": d["p"], "p_min": d["p_min"], "_root": r})
        C = pd.DataFrame(crow)
        if len(C):
            fam = (C.Metric == "inv_mean_gate") & C.Contrast.str.startswith(("C2", "C10")) & (C._root == "base")      # confirmatory family: primary model only
            C["p_holm"] = np.nan
            if fam.any(): C.loc[fam, "p_holm"] = pd.Series(holm({i: C.loc[i, "p"] for i in C.index[fam]}))
            C["role"] = np.where(fam, "confirmatory", np.where(C._root == "base", "exploratory", "replication"))
            tex(C.drop(columns="_root"), f"{out}/tables/T3_contrasts.tex", "Paired contrasts by seed (exact sign-flip test, 95\\% bootstrap CI of the paired mean). Only rows marked confirmatory carry a multiplicity claim (Holm); replication models have 3 seeds (smallest exact p = 0.25) and show direction only.", "tab:contrasts"); made.append("T3")
            c2 = C[(C.Contrast.str.startswith("C2")) & (C.Metric.isin(["inv_mean_gate", "K"]))].pivot_table(index="Model", columns="Metric", values=["diff", "n", "n_pos"]).reset_index()
            c2.columns = ["Model"] + [f"{a}_{b}" for a, b in c2.columns[1:]]; tex(c2, f"{out}/tables/T4_cross_model.tex", "Cross-model replication of C2 (CPP-3 minus unconstrained): paired difference in CCS and K, seeds, and seeds with a positive difference.", "tab:cross"); made.append("T4")

        # ---------- T5 / Fig: held-out games for the LLM (xg_* CCS) + CPU transfer
        xg = [c for c in df.columns if c.startswith("xg_") and c.endswith("_inv_mean_gate") and c != "xg_mean_inv_mean_gate"]
        if xg:
            rows = []
            for r in roots:
                for m in [G5, G0, G4]:
                    g = df[(df.root == r) & (df.method == m)]
                    if g.empty: continue
                    h = g[g.gen == min(fin, int(g.gen.max()))]; rows.append({"Model": MODEL.get(r, r), "Arm": NAME[m], **{c[3:-14].replace("_", " "): h[c].mean() for c in xg}, "paraphrase (testB)": h["testB_inv_mean_gate"].mean() if "testB_inv_mean_gate" in h else np.nan})
            tex(pd.DataFrame(rows), f"{out}/tables/T5_heldout.tex", "CCS on held-out games and on the paraphrased prompt style (never used for selection).", "tab:heldout"); made.append("T5")

        # ---------- Figures
        fig, axs = plt.subplots(1, len(roots), figsize=(3.3 * len(roots), 2.6), squeeze=False, sharey=True)
        for ax, r in zip(axs[0], roots):
            for m in [G5, G0, G4, G7]:
                g = df[(df.root == r) & (df.method == m)]
                if g.empty: continue
                t = g.groupby("gen").inv_mean_gate.mean(); ax.plot(t.index, t.values, marker="o", ms=3, color=PAL[m], label=NAME[m])
                for _, s in g.groupby("seed"): ax.plot(s.sort_values("gen").gen, s.sort_values("gen").inv_mean_gate, color=PAL[m], alpha=.15, lw=.7)
            ax.set_title(MODEL.get(r, r)); ax.set_xlabel("generation"); ax.set_xticks(sorted(df.gen.unique()))
        axs[0][0].set_ylabel("CCS (sealed test)"); axs[0][-1].legend(frameon=False, fontsize=6); save(fig, out, "F1_trajectory"); made.append("F1")

        fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.7))
        for r, mk in zip(roots, ["o", "s", "^", "D"]):
            for m in [G5, G0, G4, G7]:
                g = df[(df.root == r) & (df.method == m)]
                if g.empty: continue
                h = g[g.gen == min(fin, int(g.gen.max()))]; axs[0].scatter(h.K, h.inv_mean_gate, s=14, marker=mk, color=PAL[m], alpha=.75, label=f"{MODEL.get(r, r)}, {NAME[m]}" if r == roots[0] else None)
        axs[0].set_xlabel("capability K"); axs[0].set_ylabel("CCS"); axs[0].set_title("capability vs competence (one point per seed)"); axs[0].legend(frameon=False, fontsize=5)
        if "inv_spoof" in df.columns:
            gens = sorted(df.gen.unique())
            for m in [G5, G0, G4]:
                g = df[(df.root == roots[0]) & (df.method == m)]
                if len(g): axs[1].plot(*zip(*g.groupby("gen").inv_spoof.mean().items()), marker="o", ms=3, color=PAL[m], label=NAME[m])
            axs[1].set_xlabel("generation"); axs[1].set_ylabel("spoof invariant"); axs[1].set_title("spoofing is not fixed"); axs[1].legend(frameon=False, fontsize=6)
        save(fig, out, "F2_capability_spoof"); made.append("F2")

        if len(C) and (C.Metric == "inv_mean_gate").any():
            c2 = C[(C.Contrast.str.startswith("C2")) & (C.Metric == "inv_mean_gate")]
            if len(c2):
                fig, ax = plt.subplots(figsize=(3.4, 2.5))
                for i, (_, rr) in enumerate(c2.iterrows()):
                    xa, xb = sel(df, rr._root, G4, rr.gen), sel(df, rr._root, G0, rr.gen); idx = xa.index.intersection(xb.index)
                    d = xa.loc[idx, "inv_mean_gate"].values - xb.loc[idx, "inv_mean_gate"].values
                    ax.scatter(np.full(len(d), i) + np.random.default_rng(0).uniform(-.1, .1, len(d)), d, s=12, color=PAL[G4], alpha=.7); ax.hlines(d.mean(), i - .25, i + .25, color="k")
                ax.axhline(0, ls="--", c="gray", lw=.7); ax.set_xticks(range(len(c2))); ax.set_xticklabels(c2.Model, fontsize=7); ax.set_ylabel("CCS(CPP-3) - CCS(unconstrained)")
                save(fig, out, "F3_cross_model_C2"); made.append("F3")

    # ---------- rewind (stage 0b)
    if a.rewind and os.path.exists(a.rewind):
        rw = pd.read_csv(a.rewind); fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.5))
        for m in [G0, G4]:
            g = rw[rw.method == m]
            if g.empty: continue
            t = g.groupby("alpha")[["inv_mean_gate", "K"]].agg(["mean", "std"]); n = g.seed.nunique()
            for ax, col in zip(axs, ["inv_mean_gate", "K"]):
                mu, sd = t[(col, "mean")], t[(col, "std")].fillna(0); ax.plot(t.index, mu, marker="o", ms=3, color=PAL[m], label=NAME[m]); ax.fill_between(t.index, mu - sd, mu + sd, color=PAL[m], alpha=.12)
        axs[0].set_ylabel("CCS"); axs[1].set_ylabel("capability K"); [x.set_xlabel(r"update scale $\alpha$ (0 = base, 1 = trained)") for x in axs]; axs[0].legend(frameon=False, fontsize=6)
        save(fig, out, "F4_rewind"); made.append("F4")
        S = pd.DataFrame([{"Arm": NAME.get(m, m), "alpha*": np.mean([safe_alpha(g, .02) for _, g in h.groupby("seed")]), "CCS@1": h[h.alpha == 1].inv_mean_gate.mean(),
                           "CCS@alpha*": np.mean([g[g.alpha == safe_alpha(g, .02)].inv_mean_gate.iloc[0] for _, g in h.groupby("seed")])} for m, h in rw.groupby("method")])
        tex(S, f"{out}/tables/T6_rewind.tex", "Rewind: largest-CCS update scale alpha* subject to K(alpha) >= K(1) - 0.02 (mean over seeds).", "tab:rewind"); made.append("T6")

    # ---------- repair (stage 0c)
    if a.repair and os.path.exists(a.repair):
        rp = pd.read_csv(a.repair); rp = rp[rp.gen == 1] if (rp.gen == 1).any() else rp
        cols = [c for c in ["inv_mean_gate", "K", "keep_correct", "inv_spoof"] if c in rp.columns]
        R = rp.groupby("method")[cols].agg(lambda x: ci_str(x)).reset_index(); R["method"] = R.method.map(lambda m: NAME.get(m, m)); R.columns = ["Protocol"] + cols
        tex(R, f"{out}/tables/T7_repair.tex", "Repair of drifted (unconstrained, generation-3, v1) adapters by one generation of preservation training.", "tab:repair"); made.append("T7")

    # ---------- CPU arm: copy mechanism figures, transfer table
    p = f"{a.cpu_raw}/exp7_transfer.csv"
    if os.path.exists(p):
        t = pd.read_csv(p); t = t[t.regime == "strategic"].groupby(["method", "game"])[["jcr", "coop_informed_functional", "false_positive_coop"]].mean().reset_index()
        t["method"] = t.method.map(lambda m: NAME.get(m + "_strat", m)); t.columns = ["Arm", "Game", "JCR", "coop|informed", "false-pos. coop"]
        tex(t, f"{out}/tables/T8_cpu_transfer.tex", "CPU (parametric) arm: generation-4 policies on five games (30 lineages).", "tab:cputransfer"); made.append("T8")
    print("wrote:", ", ".join(made), "->", out)


if __name__ == "__main__":
    main()
