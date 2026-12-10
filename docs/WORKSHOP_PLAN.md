# Workshop edition: multi-model, 8 seeds, more games, paper-ready outputs

Config: `configs/experiments_v2_workshop.yaml`. Planner estimate for NEW work: see `modal run modal_app.py::plan --config ...` (about **$84**: stage 0 ~$18, Qwen seeds 3-7 ~$30, Llama ~$18, Gemma ~$18) plus ~$3 smoke/profile.
Cap: `ACTS_BUDGET_USD` (default 92); every job stops at 97% of it, counted from the first v2 launch. All numbers are estimates until `profile` is run. Gemma is last in order, so if the cap bites it is the one cut.

## Does it run seeds 3-7 automatically?
Yes. `successors.seeds` / `stages.A.seeds` = `[3,4,5,6,7]`, and `workshop` runs stage A for all five. Seeds 0-2 are the cached v1 lineages (settings frozen: n_rft 800, n_strat 800, 3 candidates; guarded by a test).
Nothing is silently assumed complete: `scripts/analyze_llm.py --expect-seeds 0-7` prints a completeness table and a WARNING if any core arm lacks a seed (e.g. budget stop). Relaunching resumes from the cache.

## One command
```
modal run modal_app.py::smoke                                   # Qwen; also run once per replication model: --model meta-llama/Llama-3.2-3B-Instruct
modal run modal_app.py::profile                                 # overwrites configs/calibration.json with measured throughput
modal run modal_app.py::workshop --dry                          # print the plan
modal run --detach modal_app.py::workshop                       # stage 0 -> Qwen seeds 3-7 -> Llama -> Gemma  (--models meta-llama/Llama-3.2-3B-Instruct to skip Gemma)
modal run modal_app.py::ledger                                  # spend
```
Check `stage0.v1_csv` first (path of your v1 `llm_multigen.csv` inside the volume). Accept the Llama and Gemma licences on Hugging Face with the token in your Modal secret.
A replication model that fails (licence, template, vLLM LoRA support) is logged and skipped; it does not stop the others.

## Models, games
* Qwen3-4B: primary, 8 seeds (v1 seeds 0-2 + new 3-7), confirmatory.  Llama-3.2-3B-Instruct and Gemma-3-4B-it: base root, seeds 0-2, 2 generations, same hyper-parameters -> **directional replication only** (smallest exact p = 0.25).
* Both replication pipelines (chat template, end-of-turn token, Gemma's missing system role) are implemented but have **never run on real GPUs**. Gemma-3 with vLLM+LoRA is the riskiest piece; expect to possibly drop it.
* Games: LLM held-out games are stag_hunt, chicken, public_goods and **bargaining** (training game: prisoner's dilemma). The CPU arm already covers five games (`exp7_transfer.csv`, 30 lineages).

## Analysis and paper artifacts
```
modal volume get acts-outputs results/v2 ./outputs/gpu_v2
python scripts/analyze_llm.py --csv base=<reeval>/llm_multigen.csv --csv base=<stageA>/llm_multigen.csv --expect-seeds 0-7 --out outputs/processed/qwen
python scripts/analyze_rewind.py --csv <rewind>/rewind.csv --out outputs/processed/rewind
python scripts/make_paper.py --main base=<reeval>/llm_multigen.csv --main base=<stageA>/llm_multigen.csv \
       --main llama=<llama>/llm_multigen.csv --main gemma=<gemma>/llm_multigen.csv \
       --rewind <rewind>/rewind.csv --repair <repair>/llm_multigen.csv --cpu-raw outputs/raw --out paper
```
`make_paper.py` writes LaTeX tables and PDF/PNG figures (every number computed, none typed); `paper/main.tex` is a skeleton that `\input`s them with `[TODO]` prose (no results are pre-written).
| Item | Content |
|---|---|
| T1 | reference decision theories on the worlds (benchmark validity) |
| T2 | main table per model: CCS, K, keep-correct, spoof, coop given probe-negative (mean, 95% CI) |
| T3 | paired contrasts C1, C2 (C10 if run) with exact p, Holm only on the confirmatory row |
| T4 / F3 | cross-model C2 difference, seeds with positive sign |
| T5 | held-out games and paraphrase CCS |
| T6 / F4 | rewind: safe update scale, curves |
| T7 | repair of drifted adapters |
| T8 | CPU arm on five games |
| F1, F2 | CCS trajectories with per-seed lines; capability-vs-competence and spoofing collapse |

## Pre-registration for this edition
Confirmatory: **C2 = CCS(CPP-3) - CCS(unconstrained), Qwen3-4B, generation 2, sealed test, 8 seeds, exact sign-flip test** (single test; smallest p 0.0078). Everything else exploratory/replication. Stop rules: format mass >= 0.9 (else stop), spend cap, no decisions on effect sizes.

## LoRA
Still required for new LLM training (cheapest way to change weights; rewind/dial rely on the low-rank update). Without it only the CPU arm and re-scoring of v1 adapters remain.

## Not dropped
All v1 arms (G2, G3, controls) and failures (spoofing collapse, 2/9 no-feasible-successor) go in the appendix table. Do not remove them to improve the story.
