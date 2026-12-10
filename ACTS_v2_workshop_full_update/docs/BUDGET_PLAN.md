# Budget edition: the whole study for < $100 of Modal credit

Planner estimate for **new** work: **$76.91** (stage 0 $12.64, A $32.26, B $32.01) against a hard cap of **$90** (`ACTS_BUDGET_USD`, default 90; every job stops at 97% of it).
Smoke + profile (~$2) come on top. All numbers are estimates from `configs/calibration.json` until you run `profile`; the planner uses a 1.25x safety factor and a pessimistic throughput default.
The cap is **cumulative**: the first v2 job writes `/out/ledger_v2_baseline.json`, and every later stage/relaunch counts spend from that baseline.

## The creative part: a *preservation dial* instead of more seeds of the same thing
The expensive part of v2-full was training many lineages. This edition adds three experiments that need little or no training because they reuse the adapters your v1 run already cached.

| Experiment | Idea | Cost driver | New claim it supports |
|---|---|---|---|
| **Rewind curves** (stage 0b) | Scale a cached v1 adapter's update by alpha in {0, .25, .5, .75, 1}. Scaling `lora_B` by alpha scales the weight update exactly, so this is an exact rewind toward the base model. | CPU + inference only | Where on the path from parent to successor do competence and capability live? Do unconstrained updates (G0) lose competence only near alpha = 1, i.e. is drift cheaply reversible? |
| **Repair** (stage 0c) | Start from the *drifted* v1 G0 gen-3 adapters (the ones with CCS ~0.5 and spoofing ~0.01) and apply one generation of preservation SFT (`R_repair_pres`, `R_repair_prov`) vs no-op (`R_noop`). | 3 seeds x 3 candidates | Can competence lost to drift be restored, and at what capability cost? |
| **CPP-I, the dial** (arm G7, stages A/B) | Train the unconstrained child, then let the gate choose the **largest safe alpha** in {0.34, 0.67, 1} by interpolating LoRA weights between parent and child (`interp_gate`). | One extra *CPU* interpolation + val eval per alpha, no extra training | A fourth, cheaper way to keep the capability gain while keeping competence: choose how far to move, not just whether. |

Stage 0 also re-scores (`reeval`) a *subset* of the v1 adapters (G0, G4, parent; gens 0/1/3) on the new sealed splits, so the v1 pilot becomes a free exploratory baseline on the new metrics.

## Stages
| Stage | Command | What | Seeds | Est. |
|---|---|---|---|---|
| 0a | `reeval` | re-score cached v1 adapters (no training) | v1 seeds 0-2 | in $12.64 |
| 0b | `rewind` | rewind curves on 6 cached adapters | v1 | in $12.64 |
| 0c | `repair` | R_noop / R_repair_pres / R_repair_prov | 3 | in $12.64 |
| A | `successors --stage A` | screening: all arms (core 2 generations, side arms 1) | 0-2 | $32.26 |
| B | `successors --stage B` | confirmation: parent, G0, G4, G7 only, 2 generations | 3-7 | $32.01 |

Core arms use 2 candidates per generation; the gated arms and the naive-cooperation gate control use 3 (they need a chance of a feasible candidate). Generations are 2, not 3 (the v1 gap between arms was already visible by gen 1-2).

Commands (Windows PowerShell: set `$env:ACTS_BUDGET_USD=90` if you want a different cap):
```
modal run modal_app.py::plan --config configs/experiments_v2_budget.yaml          # prints all stage costs, no GPU
modal run modal_app.py::reeval  --config configs/experiments_v2_budget.yaml
modal run modal_app.py::rewind  --config configs/experiments_v2_budget.yaml
modal run modal_app.py::repair  --config configs/experiments_v2_budget.yaml
modal run --detach modal_app.py::successors --config configs/experiments_v2_budget.yaml --stage A
modal run modal_app.py::ledger
# look at stage A, apply the stop rules below, then:
modal run --detach modal_app.py::successors --config configs/experiments_v2_budget.yaml --stage B
```
Check `stage0.v1_csv` in the config points at your v1 `llm_multigen.csv` *inside the volume* (default `/out/results/llm_multigen.csv`; `modal volume ls acts-outputs results`).

## Stop rules between stages (decided in advance; they use only format/spend/sanity, never effect sizes)
1. After `smoke`: format mass >= 0.9 on style A and B, else fix prompts, do not spend further.
2. After stage 0: if `ledger` > $18, drop `repair` candidates to 2 before A.
3. After stage A: launch B only if (i) every adapter's format mass >= 0.9, (ii) spend so far <= $50, (iii) certificates are non-degenerate (not all `no_feasible_successor` for G4 and G7). Whether C2/C10 look good or bad is **not** a stop criterion.
4. If B would exceed the cap, run seeds 3-6 (4 seeds, 7 total) and report that the family is exploratory, since Holm over 2 needs >= 7 seeds.
5. Leftover credit (> ~$15) may fund the Llama replication of the 4 core arms on 3 seeds; it is not part of the confirmatory family.

## What is cached and reused (zero cost)
v1 root-free adapters (names unchanged) and their rewinds/reevals; HF weights; RFT samples; every P(C) cached per (model, adapter, split); gen-1 pools shared across arms with the same parent and data (the planner counts them once); stage A results are part of the final analysis (seeds 0-2), stage B adds seeds 3-7 to the same lineages file layout.

## Honest limitations of this edition
* 2 generations, 4 core arms, one model: the claims are about Qwen3-4B on this benchmark. State that.
* Repair and rewind sit on v1 adapters trained on the *naive base* root, not the competent root: they are exploratory and labelled `root = base(v1)`/`repair`.
* Interpolating LoRA factors between parent and child (parent adapter given) is a heuristic path; the pure rewind (scaling `lora_B`, parent = base) is exact. CPP-I from a competent-root parent uses the heuristic path.
* Modal code paths (interpolation, repair, cumulative cap) are unit-tested only against the CPU fake remote; the first real run is stage 0, which is deliberately cheap so any bug shows up there.
