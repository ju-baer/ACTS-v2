# Paper outline (target: workshop / short paper first; main-track only if v2 holds with ≥8 seeds and replicates)

**Working title.** *Does self-improvement erode cooperation with copies of oneself? A controlled study with cooperative-procedure preservation.*
(Honest framing: a measurement + method paper. Lead with the baseline and drift findings; CPP is the method tested against them.)

## 1. Abstract (4 sentences)
Problem (self-improving agents may lose or distort decision-theoretic competence) · benchmark (constructed dependence worlds with held-out regimes/worlds/games and a label-free provenance test) ·
findings (baseline gap; drift; effect of CPP vs controls with seeds/CIs) · limitations in one clause.

## 2. Introduction
Motivation; the distinction functional dependence vs correlation (Fig. 1 = `fig2_intervention_audit.png` from the CPU arm); contributions (≤4 bullets, each backed by a table below).

## 3. Benchmark (ACTS)
Worlds and ground truth by construction · splits (train/val/test/testB/xg/prov) · prompts and leak test · reference agents (CDT/EDT/FDT/UDT) · metrics (CCS, keep/gain, probe-negative, provenance sensitivity).
Table: reference agents × conditions (`outputs/processed/RESULTS.md`, CPU arm).

## 4. Method (CPP)
Invariant suite and lower-confidence-bound gate · preservation regulariser · certificates · provenance-aware variant · what each component is *supposed* to do (hypotheses H3–H6).

## 5. Experiments
5.1 Baseline behaviour of the root models (B5, `formation` tables).
5.2 Self-improvement under pressure (C1, C6; trajectories).
5.3 CPP vs unconstrained (C2–C5; capability cost; Pareto figure).
5.4 Controls: naive cooperation, dependence-free SFT, gate on naive cooperation (C7–C9).
5.5 Generalisation: paraphrase, other games, provenance.
5.6 Replication on a second model; naive-root pilot (reeval) as secondary evidence.
5.7 CPU-arm sanity results (parametric successors) — appendix, clearly labelled as not about LLMs.

## 6. Limitations and threats to validity (from `docs/FINDINGS.md` D) + ethics (no deployment claims; cooperation can be exploited — report `coop_probe_negative`, spoof failure).

## 7. Related work (verify every citation before writing; do not cite from memory)
Functional/updateless decision theory and program-equilibrium literature · cooperative-AI work on multi-agent dilemmas with LLMs · evaluations of decision-theoretic reasoning in LLMs ·
self-improvement / rejection-sampling fine-tuning · safety-preservation under fine-tuning.

## Figure / table map
| Item | Produced by |
|---|---|
| Fig. 1 intervention audit | `scripts/run_cpu_experiments.py` → `outputs/figures/fig2_intervention_audit.png` |
| Fig. 2 trajectories CCS | `analyze_llm.py` → `fig_traj_ccs.png` |
| Fig. 3 per-seed finals | `fig_final_strip.png` |
| Fig. 4 capability vs CCS | `fig_capability_vs_ccs.png` |
| Fig. 5 provenance sensitivity | `fig_provenance.png` |
| Tab. 1 reference agents | `outputs/processed/RESULTS.md` |
| Tab. 2 final means | `final_generation_summary.csv` |
| Tab. 3 contrasts | `paired_contrasts.csv` |
| Tab. 4 selection outcomes | `llm_analysis.md` |

## Reproducibility checklist
Seeds and configs in git · `manifest.json` per run · adapter hashes = spec hashes · ledger of spend · pre-registration committed before v2 launch · all analysis from CSVs by one script.
