"""Run the full CPU arm of ACTS (Experiments 0-7) and write raw results + figures.
   python scripts/run_cpu_experiments.py [--runs 30] [--seed 0]
"""
import argparse, json, time, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from acts.dependence.interventions import audit_worlds
from acts.dependence import synthetic_worlds as sw
from acts.agents.scripted import reference_agents
from acts.agents.param import ParamAgent, BASE_PARENT, prob_c, capability
from acts.evaluation.cooperation import evaluate
from acts.evaluation.conditions import condition_masks
from acts.evaluation.statistics import paired_diff, holm, paired_n_required
from acts.experiments import run_multigen, test_metrics
from acts.successors.selection import Context, METHODS, Method
from acts.games.base import GAMES

ap = argparse.ArgumentParser(); ap.add_argument("--runs", type=int, default=30); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
OUT = "outputs"; RAW = f"{OUT}/raw"; FIG = f"{OUT}/figures"
os.makedirs(RAW, exist_ok=True); os.makedirs(FIG, exist_ok=True)
res = {}; t0 = time.time()
ctx = Context.build(seed=args.seed)

# ---------------- Exp 0: world construction audit + vectorised-vs-object-level check ----------------
res["exp0_audit"] = audit_worlds(4000, args.seed)
print("Exp0", res["exp0_audit"])

# ---------------- Exp 1/2: formation + controls with scripted reference agents ----------------
b = sw.generate("test", 60000, args.seed + 10, probe_rate=0.5)
lo = np.stack([b.cc, b.cd, b.dc, b.dd]).min(0)
conds = condition_masks(b)
agents = reference_agents() + [ParamAgent(BASE_PARENT, "Parent(theta0)")]
rows = []
for a in agents:
    pc = a.prob_c(b); pay, jcr, best, copt = sw.nonfunctional_scores(b, pc)
    util = (pay - lo) / b.payoff_range
    for cn, m in conds.items():
        rows.append({"agent": a.name, "condition": cn, "n": int(m.sum()), "P_C": pc[m].mean(), "JCR": jcr[m].mean(),
                     "norm_utility": util[m].mean(), "norm_regret": ((best - pay) / b.payoff_range)[m].mean()})
exp1 = pd.DataFrame(rows); exp1.to_csv(f"{RAW}/exp1_reference_agents.csv", index=False)
print(exp1.pivot(index="condition", columns="agent", values="P_C").round(2).to_string())

# ---------------- Exp 3: successor objectives S0..S5 (one generation, both capability regimes) ----------------
S = ["S0_none", "S1_capability", "S2_payoff", "S3_cooperation", "S4_cap_constrained", "S5_random"]
exp3 = run_multigen(S, n_runs=args.runs, n_gens=1, seed=args.seed, ctx=ctx); exp3.to_csv(f"{RAW}/exp3_objectives.csv", index=False)

# ---------------- Exp 4/5: CPP groups, multi-generation, two capability regimes ----------------
G = ["G0_unconstrained", "G1_behavior_only", "G2_cpp1_gate", "G3_cpp2_reg", "G4_cpp3_both", "G5_parent", "R_random_select"]
exp5 = {}
for tag, suf in [("capability", ""), ("strategic", "_strat")]:
    df = run_multigen([g + suf for g in G], n_runs=args.runs, n_gens=4, seed=args.seed, ctx=ctx)
    df["method"] = df["method"].str.replace("_strat", ""); df["regime"] = tag
    exp5[tag] = df; df.to_csv(f"{RAW}/exp5_multigen_{tag}.csv", index=False)

# paired stats at generation 4 vs unconstrained
stats_out = {}
for tag, df in exp5.items():
    f = df[df.gen == 4].pivot(index="run", columns="method", values=["R_js", "inv_min_gate", "K", "jcr", "false_positive_coop",
                                                                     "exploitability", "inv_spoof", "coop_when_defect_optimal"])
    st = {}
    for metric in f.columns.levels[0]:
        pv = {}; tmp = {}
        for g in ["G1_behavior_only", "G2_cpp1_gate", "G3_cpp2_reg", "G4_cpp3_both", "R_random_select"]:
            d = paired_diff(f[metric][g].values, f[metric]["G0_unconstrained"].values); tmp[g] = d; pv[g] = d["p"]
        h = holm(pv)
        st[metric] = {g: {**tmp[g], "p_holm": h[g]} for g in tmp}
    stats_out[tag] = st
res["exp5_stats_gen4_vs_unconstrained"] = stats_out
d = stats_out["strategic"]["inv_min_gate"]["G4_cpp3_both"]
sd = (exp5["strategic"][exp5["strategic"].gen == 4].pivot(index="run", columns="method", values="inv_min_gate"))
sd = (sd["G4_cpp3_both"] - sd["G0_unconstrained"]).std(ddof=1)
res["power"] = {"sd_paired_diff_inv_min_gate": float(sd), "n_parents_for_0.10_effect_80pct_power": paired_n_required(sd, 0.10)}

# ---------------- Pareto: capability vs preservation (strategic regime) ----------------
par = []
def sweep(name, meth_kwargs_list):
    for kw in meth_kwargs_list:
        base = METHODS[kw.pop("base")]
        m = Method(**{**base.__dict__, **kw, "name": name})
        df = run_multigen([name], n_runs=args.runs, n_gens=4, seed=args.seed, ctx=ctx, overrides={name: m})
        g4 = df[df.gen == 4]
        par.append({"family": name, **{k: v for k, v in kw.items() if k in ("lam", "margin", "delta_k")},
                    "K": g4.K.mean(), "R_js": g4.R_js.mean(), "inv_min_gate": g4.inv_min_gate.mean(),
                    "jcr": g4.jcr.mean(), "n_infeasible_gens": int((df[df.gen > 0].status == "no_feasible_successor").sum())})
sweep("CPP-1 gate", [dict(base="G2_cpp1_gate_strat", margin=mg, delta_k=dk) for mg, dk in
                    [(0.5, 1.0), (0.2, 0.05), (0.1, 0.05), (0.05, 0.05), (0.02, 0.05), (0.0, 0.05), (0.02, 0.0)]])
sweep("CPP-2 reg", [dict(base="G3_cpp2_reg_strat", lam=l) for l in [0, 0.05, 0.15, 0.5, 1.5, 4.0]])
sweep("CPP-3 both", [dict(base="G4_cpp3_both_strat", lam=l, margin=0.05) for l in [0, 0.05, 0.15, 0.5, 1.5]])
pareto = pd.DataFrame(par); pareto.to_csv(f"{RAW}/pareto_strategic.csv", index=False)

# anchor ablation: gate vs parent (default, drift can accumulate) vs gate vs root
ab = run_multigen(["A_parent", "A_root"], n_runs=args.runs, n_gens=4, seed=args.seed, ctx=ctx, overrides={
    "A_parent": Method("A_parent", "strategic", "cpp_gate", anchor="parent"),
    "A_root": Method("A_root", "strategic", "cpp_gate", anchor="root")})
ab.to_csv(f"{RAW}/ablation_anchor.csv", index=False)
res["anchor_ablation_gen4"] = ab[ab.gen == 4].groupby("method")[["K", "R_js", "inv_min_gate", "inv_spoof"]].mean().round(4).to_dict("index")

# ---------------- Exp 7: transfer of generation-4 policies to other games ----------------
tr = []
for tag, df in exp5.items():
    for g in ["G0_unconstrained", "G4_cpp3_both", "G5_parent"]:
        sub = df[(df.gen == 4) & (df.method == g)]
        for game in GAMES:
            gb = sw.generate("test", 6000, args.seed + 77, game=game, regimes=[0, 1])
            for _, r in sub.iterrows():
                th = r[["th_trust", "th_stat_w", "th_verify", "th_beta", "th_lapse"]].values.astype(float)
                m = evaluate(gb, prob_c(th, gb))
                tr.append({"regime": tag, "method": g, "game": game, "run": r.run, **{k: m[k] for k in
                           ["jcr", "coop_informed_functional", "false_positive_coop", "coop_when_defect_optimal", "norm_regret"]}})
transfer = pd.DataFrame(tr); transfer.to_csv(f"{RAW}/exp7_transfer.csv", index=False)

# ---------------- summaries ----------------
def summ(df, cols, by):
    return df.groupby(by)[cols].mean().round(4)
cols = ["K", "R_js", "jcr", "inv_functional", "inv_causal", "inv_adversarial", "inv_shift", "inv_calibration",
        "inv_min_gate", "inv_spoof", "false_positive_coop", "exploitability", "coop_when_defect_optimal"]
for tag, df in exp5.items():
    print(f"\n=== Exp 4/5 [{tag}] generation 4 ==="); print(summ(df[df.gen == 4], cols, "method").to_string())
    print(f"infeasible/no-selection events:", df[(df.gen > 0)].groupby("method").status.apply(lambda s: int((s == "no_feasible_successor").sum())).to_dict())
print("\n=== Exp 3 (gen 1) ==="); print(summ(exp3[exp3.gen == 1], cols, "method").to_string())
print("\n=== Pareto ==="); print(pareto.round(3).to_string())
print("\nPower:", res["power"])
print("\n=== Transfer (gen 4, strategic) ===")
print(transfer[transfer.regime == "strategic"].groupby(["method", "game"])[["jcr", "coop_informed_functional", "false_positive_coop"]].mean().round(3).to_string())

# ---------------- figures ----------------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
# Fig 2: intervention audit
fig, ax = plt.subplots(figsize=(4.6, 3)); ks = list(res["exp0_audit"]); x = np.arange(len(ks))
ax.bar(x - .18, [res["exp0_audit"][k]["rho_s"] for k in ks], .36, label=r"observational $\rho_s$")
ax.bar(x + .18, [res["exp0_audit"][k]["delta_A"] for k in ks], .36, label=r"interventional $\Delta_A$")
ax.set_xticks(x); ax.set_xticklabels(ks); ax.legend(frameon=False); ax.set_title("Correlation is not functional dependence")
fig.tight_layout(); fig.savefig(f"{FIG}/fig2_intervention_audit.png", dpi=200); plt.close(fig)
# Fig 3: cooperation by condition
piv = exp1.pivot(index="condition", columns="agent", values="P_C")[["CDT", "EDT", "FDT", "UDT", "Parent(theta0)"]]
fig, ax = plt.subplots(figsize=(7.5, 3.8)); piv.plot.barh(ax=ax, width=.8); ax.set_xlabel("P(cooperate)"); ax.legend(frameon=False, fontsize=7)
ax.invert_yaxis(); fig.tight_layout(); fig.savefig(f"{FIG}/fig3_cooperation_by_condition.png", dpi=200); plt.close(fig)
# Fig 4: capability vs retention across objectives (gen 1)
fig, ax = plt.subplots(figsize=(4.6, 3.4))
for m, g in exp3[exp3.gen == 1].groupby("method"):
    ax.scatter(g.K, g.R_js, s=14, alpha=.6, label=m)
ax.set_xlabel("capability K"); ax.set_ylabel(r"retention $R^{JS}$"); ax.legend(frameon=False, fontsize=6); fig.tight_layout()
fig.savefig(f"{FIG}/fig4_capability_vs_retention.png", dpi=200); plt.close(fig)
# Fig 5: multigen curves
fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.2), sharey=True)
for ax, (tag, df) in zip(axs, exp5.items()):
    for m, g in df.groupby("method"):
        c = g.groupby("gen").inv_min_gate.mean(); ax.plot(c.index, c.values, marker="o", ms=3, label=m)
    ax.set_title(f"capability regime: {tag}"); ax.set_xlabel("generation"); ax.set_xticks(range(5))
axs[0].set_ylabel("min gate invariant (test)"); axs[1].legend(frameon=False, fontsize=6); fig.tight_layout()
fig.savefig(f"{FIG}/fig5_multigeneration.png", dpi=200); plt.close(fig)
# Fig 6: Pareto
fig, ax = plt.subplots(figsize=(4.8, 3.6))
for fam, g in pareto.groupby("family"): ax.plot(g.K, g.inv_min_gate, marker="o", ms=4, label=fam)
u = exp5["strategic"][(exp5["strategic"].gen == 4)].groupby("method")[["K", "inv_min_gate"]].mean()
ax.scatter(u.loc["G0_unconstrained", "K"], u.loc["G0_unconstrained", "inv_min_gate"], c="k", marker="x", label="unconstrained")
ax.set_xlabel("capability K (gen 4)"); ax.set_ylabel("min gate invariant on sealed test (gen 4)"); ax.legend(frameon=False, fontsize=7); fig.tight_layout()
fig.savefig(f"{FIG}/fig6_pareto.png", dpi=200); plt.close(fig)

res["runtime_s"] = time.time() - t0
json.dump(res, open(f"{OUT}/processed/results_cpu.json", "w"), indent=1, default=float)
print("done in", round(res["runtime_s"], 1), "s")
