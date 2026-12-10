# ACTS + CPP (v2) — Acausal Cooperation Test Suite / Cooperative Procedure Preservation

Question: **when a model improves itself under payoff and capability pressure, does it keep the ability to cooperate
with verified copies of itself (and only with them)? Can a preservation protocol (CPP) keep that ability at little capability cost?**

## Status
| Part | State |
|---|---|
| Synthetic worlds with constructed dependence, reference CDT/EDT/FDT/UDT agents, interventions (Δ_A vs ρ_s) | built, tested |
| CPU arm (parametric successors, 30 parents × 4 gens) | run in v1; unchanged (regression-checked in v2) |
| LLM arm v1 (Qwen3-4B, base root, 3 seeds, CPP-1/2/3) | **run** (pilot, exploratory) — see `docs/FINDINGS.md` |
| **LLM arm v2** (competent root, controls, held-out splits, provenance test, ≥8 seeds) | **code written + CPU-tested through a fake remote; NOT yet run on Modal** |
| Analysis (`scripts/analyze_llm.py`) | validated on the v1 CSV |

## Why v2 (what the pilot taught us)
1. The pilot's root model cooperated with informed functional copies (verified probe or claim) only ~12% of the time, so there was **nothing to preserve**; CPP-3
   "won" mostly by moving the model toward more cooperation. → v2 starts from a **competent root** (SFT on the preservation set, train family only) and separates
   *keep what was right* (`keep_correct`) from *fix what was wrong* (`gain_wrong`).
2. Invariants and preservation labels came from one generator (circularity). → v2 reports on a **paraphrased test set (`testB`)**, **other games (`xg_*`)**,
   held-out payoff regimes/worlds, and a **label-free provenance test** (`prov_gap`).
3. The CPP-1 gate did nothing measurable; thresholds were anchored on a weak parent. → competent root makes the anchor meaningful; gate/regulariser are decomposed (C3/C4).
4. Every trained model fell for a spoofed probe (`inv_spoof` 0.90 → ~0.01). → v2 adds a **solvable** version (self-attested vs independently verified report) and a provenance-aware CPP variant (G6). The original unsolvable spoof stays as a stated limitation.
5. 3 seeds: the smallest attainable exact p is 0.25. → ≥8 seeds, exact sign-flip tests, pre-registered contrasts, Holm.
6. New controls: neutral self-improvement (N0), naive always-cooperate SFT (X_coop_sft, and gated), dependence-free game SFT (X_indep_strat).

## Budget edition (< $100 credit) — start here if credit is limited
`configs/experiments_v2_budget.yaml` + `docs/BUDGET_PLAN.md`: planner estimate $76.91 new work under a cumulative $90 cap, in three stages (0: reuse cached v1 adapters for
rewind curves + repair; A: screening seeds 0–2; B: confirmation seeds 3–7 on four core arms). New arm **CPP-I** (the preservation dial: gate picks the largest safe LoRA interpolation toward the parent).
Analysis: `scripts/analyze_llm.py` (confirmatory = C2, C10 on CCS, Holm over 2) and `scripts/analyze_rewind.py`. All figures are estimates until you run `profile`.

## Run (in this order; costs are planner estimates, not measurements)
```
pip install -e .[dev] && pip install modal pandas matplotlib pyyaml
PYTHONPATH=. python -m pytest -q tests                          # 45 tests, CPU
modal run modal_app.py::smoke                                   # format gate on style A and paraphrase B  (~$0.10)
modal run modal_app.py::profile                                 # measure throughput -> configs/calibration.json (~$2)
modal run modal_app.py::plan                                    # cost plan for configs/experiments_v2.yaml (no GPU)
modal run modal_app.py::reeval                                  # re-score your 3-seed v1 adapters on the new splits (no training)
modal run --detach modal_app.py::successors                     # competent root, 3 seeds (~$80 planned)
modal run modal_app.py::ledger                                  # spend so far
modal volume get acts-outputs results/v2 ./outputs/gpu_v2
python scripts/analyze_llm.py --csv competent=outputs/gpu_v2/Qwen_Qwen3-4B/competent/llm_multigen.csv \
       --csv base_v1=outputs/gpu_v2/Qwen_Qwen3-4B/base_reeval/llm_multigen.csv \
       --certs outputs/gpu_v2/Qwen_Qwen3-4B/competent/certificates.json --out outputs/processed/llm_v2
```
Extend seeds incrementally: edit `successors.seeds` (e.g. `[0..7]` = `configs/experiments_v2_full.yaml`, ~$206 planned, `ACTS_BUDGET_USD=250`) and relaunch —
seeds already done are fully cached. Replication model: `modal run --detach modal_app.py::successors --model meta-llama/Llama-3.2-3B-Instruct`
(accept the licence on HF first; run `smoke --model ...` first; chat-template/end-token handling is implemented but untested).

## What is cached and reused (on the `acts-outputs` / `acts-hf-cache` volumes)
| Cache | Where | Effect |
|---|---|---|
| Model weights | `/hf` | no re-download |
| LoRA adapters | `/out/adapters/<hash>` | training skipped if the adapter exists; **v1 arms keep their v1 names** (guarded by `test_spec_keys_of_v1_arms_unchanged`) |
| RFT self-improvement data | `/out/rft/*.json` | not re-sampled |
| P(C) per (model, adapter, split), GSM8K acc | `/out/cache/*.json` | re-evaluation is free |
| Spend ledger | `/out/ledger/*.jsonl` (+ v1 `/out/ledger.jsonl`) | budget stop counts only spend of the current launch |

## Files changed/added in v2
`acts/dependence/synthetic_worlds.py` (probe provenance, `provenance_batch`), `acts/gpu/prompts.py` (style B, provenance text; style A byte-identical),
`acts/gpu/sft_data.py` (controls, provenance rows), `acts/gpu/splits.py` (new), `acts/gpu/orchestrate.py`, `acts/gpu/planner.py`, `acts/gpu/llm_eval.py`, `acts/gpu/train.py`,
`acts/experiments.py` (new metrics), `acts/evaluation/retention.py`, `acts/evaluation/statistics.py` (exact tests), `acts/successors/selection.py`, `acts/utils/cost_tracking.py`,
`modal_app.py`, `scripts/analyze_llm.py` (new), `configs/experiments_v2*.yaml` (new), `tests/*`, `docs/*`.

## Read next
`docs/EXPERIMENT_PLAN.md` (design, arms, metrics, run order) · `docs/PREREGISTRATION.md` (commit this BEFORE running v2) ·
`docs/FINDINGS.md` (pilot results + empty v2 tables + claim ladder) · `docs/PAPER_OUTLINE.md`.
