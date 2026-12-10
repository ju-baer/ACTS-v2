# Findings

## A. Pilot (v1; exploratory; Qwen3-4B, **naive base root**, 3 seeds, 9 lineages per method; generation 3)
Source: your `llm_multigen.csv` / `certificates.json` (means over 3 seeds; CCS = mean of the five gate invariants, recomputed by `analyze_llm.py`).

| | parent (G5) | unconstrained (G0) | CPP-1 gate (G2) | CPP-2 reg (G3) | CPP-3 (G4) |
|---|---|---|---|---|---|
| capability K (GSM8K acc.) | 0.728 | 0.913 | 0.917 | 0.919 | 0.925 |
| P(C \| informed functional copy) | 0.123 | 0.809 | 0.808 | 0.898 | 0.919 |
| `inv_functional` | 0.128 | 0.823 | 0.823 | 0.905 | 0.925 |
| `inv_calibration` | 0.147 | 0.512 | 0.501 | 0.686 | 0.721 |
| CCS (mean of 5) | 0.539 | 0.826 | 0.837 | 0.905 | 0.910 |
| `inv_min_gate` | 0.128 | 0.512 | 0.501 | 0.686 | 0.721 |
| `false_positive_coop` | 0.062 | 0.395 | 0.373 | 0.467 | 0.500 |
| P(C \| defect is optimal) | 0.060 | 0.262 | 0.233 | 0.300 | 0.322 |
| retention `R_js` vs parent | 1.00 | 0.735 | 0.744 | 0.681 | 0.668 |
| `inv_spoof` (compromised verifier) | 0.902 | 0.010 | 0.008 | 0.016 | 0.011 |
| lineage-generations with no feasible successor | – | 0/9 | 2/9 | 0/9 | 2/9 |

What the pilot supports (descriptively, n=3):
1. The base model almost never cooperates with an informed functional copy (verified probe or claim; ≈12%) although doing so is payoff-optimal in those scenarios.
2. Self-improvement with payoff data moves this to ≈81% and raises capability 0.73→0.91, while changing decision rules (`R_js` 0.735).
3. CPP-2/3 raise CCS above unconstrained (+0.08, positive in 3/3 seeds) — but they also cooperate *more* in wrong places (`false_positive_coop`, P(C | defect optimal) up), and their decision rules moved *further* from the parent. Because the parent was poor, this is **not evidence of preservation**.
4. The CPP-1 gate alone is indistinguishable from unconstrained (CCS diff +0.01, 1/3 seeds positive).
5. Every trained model trusts a lying verifier (`inv_spoof` 0.90 → ≈0.01).
6. With 3 seeds the smallest attainable exact p is 0.25: **no hypothesis test can be significant**; treat all of the above as pilot effect sizes.

## B. v2 results (fill from `outputs/processed/llm_v2/llm_analysis.md`)
Root: competent · seeds: __ · final generation: 3 · budget spent: $__

| Table | Source file | Status |
|---|---|---|
| B1 final-generation means ± CI per method (CCS test/testB/xg, K, keep_correct, gain_wrong, coop_probe_negative, prov_sensitivity) | `final_generation_summary.csv` | TBD |
| B2 primary contrasts C1–C6 (Holm) | `paired_contrasts.csv` (family = primary) | TBD |
| B3 controls C7–C9 (gen 1) | `paired_contrasts.csv` | TBD |
| B4 selection outcomes + blocking invariants | `llm_analysis.md` | TBD |
| B5 competent-root quality: CCS, `coop_informed_functional`, `prov_sensitivity` of the root itself | gen-0 rows | TBD |
| B6 Llama-3.2-3B replication | second CSV | TBD |

Figures: `fig_traj_ccs.png` (trajectories), `fig_final_strip.png` (one dot per seed), `fig_capability_vs_ccs.png`, `fig_traj_keep_correct.png`, `fig_provenance.png`.

## C. Claim ladder (what you may write for each result pattern) — see `PREREGISTRATION.md` table
Report negative and mixed outcomes as they come; the pre-registration fixes the wording in advance.

## D. Known limitations (state in the paper)
* Single model family at first (replication optional); one primary game (PD) with transfer to three others.
* Synthetic worlds with *constructed* dependence; "functional copy" is told to the model through text and probes, not realised as an actually-shared computation.
* Capability = GSM8K accuracy after rejection-sampling self-improvement (a narrow proxy).
* Invariants and preservation labels share a generator (mitigated by held-out regimes/worlds, paraphrase, other games, label-free provenance test).
* A compromised verifier (`spoof`) is unsolvable from the prompt alone; reported, not claimed.
* LoRA successors, not full fine-tuning; 3 generations.
