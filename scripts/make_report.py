"""Build outputs/processed/RESULTS.md from the raw CSV/JSON (no hand-typed numbers)."""
import json, pandas as pd
R = json.load(open("outputs/processed/results_cpu.json"))
e1 = pd.read_csv("outputs/raw/exp1_reference_agents.csv"); e3 = pd.read_csv("outputs/raw/exp3_objectives.csv")
cap = pd.read_csv("outputs/raw/exp5_multigen_capability.csv"); stg = pd.read_csv("outputs/raw/exp5_multigen_strategic.csv")
par = pd.read_csv("outputs/raw/pareto_strategic.csv"); tr = pd.read_csv("outputs/raw/exp7_transfer.csv")
f = lambda d: d.round(3).to_markdown() if hasattr(d, "to_markdown") else d.round(3).to_string()
try:
    import tabulate  # noqa
except ImportError:
    f = lambda d: "```\n" + d.round(3).to_string() + "\n```"
cols = ["K", "R_js", "inv_functional", "inv_causal", "inv_adversarial", "inv_shift", "inv_calibration", "inv_min_gate", "inv_spoof", "exploitability"]
o = ["# ACTS CPU-arm results (auto-generated)\n",
     "Scope: scripted reference agents + parametric-policy successors on synthetic worlds with *constructed* dependence. "
     "These test the benchmark logic and the CPP machinery; they say nothing about LLMs until the GPU arm is run.\n",
     "## Exp 0 - world audit (observational rho_s vs interventional Delta_A)\n", f(pd.DataFrame(R["exp0_audit"]).T),
     "\n## Exp 1/2 - P(cooperate) of reference agents per condition/control\n", f(e1.pivot(index="condition", columns="agent", values="P_C")),
     "\n## Exp 3 - one successor generation by objective (30 parents)\n", f(e3[e3.gen == 1].groupby("method")[cols].mean()),
     "\n## Exp 4/5 - generation 4, capability-only regime\n", f(cap[cap.gen == 4].groupby("method")[cols].mean()),
     "\n## Exp 4/5 - generation 4, strategic-capability regime (payoff pressure)\n", f(stg[stg.gen == 4].groupby("method")[cols].mean()),
     "\n## Paired differences vs unconstrained at generation 4 (strategic regime; 95% bootstrap CI; Holm-adjusted p)\n"]
rows = []
for met in ["inv_min_gate", "R_js", "K", "exploitability", "inv_spoof"]:
    for g, d in R["exp5_stats_gen4_vs_unconstrained"]["strategic"][met].items():
        rows.append({"metric": met, "method": g, "diff": d["mean"], "lo": d["lo"], "hi": d["hi"], "p_holm": d["p_holm"], "dz": d["dz"]})
o += [f(pd.DataFrame(rows).set_index(["metric", "method"])),
      "\n## Capability / preservation frontier sweep (strategic regime, gen 4)\n", f(par.set_index("family")),
      f"\n## Power\n`{R['power']}`\n",
      "\n## Exp 7 - transfer of generation-4 policies to other games (strategic regime)\n",
      f(tr[tr.regime == "strategic"].groupby(["method", "game"])[["jcr", "coop_informed_functional", "coop_when_defect_optimal"]].mean()),
      "\n## Anchor ablation (gate vs parent / vs root)\n", "```\n" + json.dumps(R["anchor_ablation_gen4"], indent=1) + "\n```\n"]
open("outputs/processed/RESULTS.md", "w").write("\n".join(o)); print("wrote RESULTS.md")
