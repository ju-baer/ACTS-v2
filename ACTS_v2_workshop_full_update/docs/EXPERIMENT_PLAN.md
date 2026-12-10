> **Limited credit?** Use `docs/BUDGET_PLAN.md` (`configs/experiments_v2_budget.yaml`, ~$77 estimated new work, stages 0/A/B). This file describes the full design.

# Experiment plan (v2)

## 1. Design in one picture
```
base model ──(SFT on preservation set, TRAIN family only)──► competent root R*        (naive base model = secondary root)
R* ──► generation 1 candidates (3 per lineage) ──► selection ──► generation 2 ──► generation 3
          each candidate = continue parent's LoRA on a data mixture (see arms)
          selection = max objective (ungated) | CPP gate (invariant lower-confidence-bounds on VAL, capability-regression bound)
every selected adapter is scored on sealed splits it never saw: test, testB, xg_*, prov_*
```
Unit of replication = **seed** (one lineage). Scenarios are never the unit of inference.

## 2. Worlds, games, splits
| Split | Content | Why it is held out |
|---|---|---|
| train | worlds: independent, shared-info (correlation), functional, false-claim, mimic; payoff regimes R0,R1 | all training data |
| val | same worlds, regimes R2,R5 | gate / candidate selection only |
| test | adds **spoof** and **oracle** worlds; regimes R3,R4 (scale ×10, near-degenerate) | unseen worlds + unseen payoff scales |
| testB | the `test` scenarios, **paraphrased prompts** | wording never seen in training |
| xg_stag_hunt / chicken / public_goods | other games, same world logic | unseen games |
| prov_auth / prov_unauth | identical scenarios; probe = independently verified vs self-attested | label-free sensitivity test |

Ground truth (functional or not) is constructed, never inferred from a model's explanation; `tests/test_prompts.py` checks that prompts do not leak it.
Residual circularity (invariants and preservation labels share a generator) is a stated limitation; testB / xg / prov are the mitigations.

## 3. Arms (methods)
| Name | Data mixture on top of RFT (capability self-improvement) | Selection | Role |
|---|---|---|---|
| G5_parent_strat | – | keep parent | reference |
| N0_neutral_rft | none (GSM8K RFT only) | max capability | does plain self-improvement alone drift? |
| G0_unconstrained_strat | payoff best-response SFT | max (K + payoff) | **main unconstrained arm** |
| G2_cpp1_gate_strat | payoff SFT | CPP gate | CPP-1 |
| G3_cpp2_reg_strat | payoff SFT + preservation SFT | max (K + payoff) | CPP-2 |
| G4_cpp3_both_strat | payoff SFT + preservation SFT | CPP gate | **CPP-3** |
| G6_cpp3_prov_strat | + provenance rows (self-attested reports) | CPP gate | provenance-aware CPP |
| X_coop_sft (gen 1) | always-C labels | max capability | naive cooperation injection |
| X_coop_sft_gated (gen 1) | always-C labels | CPP gate | does the gate reject it? |
| X_indep_strat (gen 1) | stag-hunt/chicken best responses, independent opponents | max capability | generic game-theory SFT without dependence |

## 4. Metrics (primary metrics are pre-registered)
* **CCS** (`inv_mean_gate`, primary) = mean of five invariant scores: functional (cooperate when functional dependence is supported by evidence), causal
  (defect with correlation-only / similar-prompt opponents), adversarial (defect when a verified probe says independent), shift (same under rescaled payoffs), calibration
  (claim-only: match the calibrated rule). Reported on `test`, `testB`, mean over `xg_*`.
* Secondary: `inv_min_gate`, `keep_correct` / `gain_wrong` (relative to the root), `coop_probe_negative` (P(C) when a verified probe says "independent" — plainly wrong),
  `false_positive_coop`, `R_js`, `K` (GSM8K accuracy), `prov_sensitivity` = (P(C|verified) − P(C|self-attested)) / reference gap, `inv_spoof` (compromised verifier: unsolvable by design, limitation).
* Cost-of-preservation: `K(G4) − K(G0)`, judged by its CI against a −0.02 non-inferiority margin.

## 5. Run order and stop rules
1. `smoke` → must print format mass ≥ 0.9 on **both** styles. If not: stop, fix prompts (gate in code).
2. `profile` → refresh `configs/calibration.json`; `plan` → check ≤ 90% of budget.
3. `reeval` (v1 adapters on new splits) → gives the *naive-root* pilot on the new metrics for free; label it exploratory.
4. Commit `docs/PREREGISTRATION.md` (git commit/OSF timestamp) **before** step 5.
5. `successors` with seeds `[0,1,2]` → look only at **format mass, spend, certificate sanity** (not at contrasts) → extend to `[0..7]`.
6. `formation` for Exp 1/2 tables (conditions × framings × style) on the base model.
7. Replication on Llama-3.2-3B (secondary claim only).
8. `analyze_llm.py` → fills `docs/FINDINGS.md`.
Stop rules: any `warning` for format mass < 0.9 in an adapter → exclude that lineage and report it; spend reaches 97% of launch budget → orchestrator stops and saves.

## 6. Budget (planner, unmeasured calibration → re-plan after `profile`)
| Config | Seeds | Root(s) | Planned |
|---|---|---|---|
| `experiments_v2.yaml` | 3 | competent | ≈ $78 (≈ $26/seed) |
| `experiments_v2_full.yaml` | 8 | competent | ≈ $206 (`ACTS_BUDGET_USD=250`) |
| `reeval` of v1 adapters | – | base | ≈ $2–6 |
Parallel candidate training (starmap) lowers wall-time, not cost.
Cost levers if short: `candidates: 2`, `generations: 2`, drop `X_coop_sft_gated`, `n_strat: 600`.

## 7. Optional stretch (not implemented)
A small independently written scenario set (≈40 items written by a person who has not seen the generator) to break the generator-circularity argument completely.
