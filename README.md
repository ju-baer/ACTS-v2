# ACTS + CPP — Acausal Cooperation and Transmission Suite / Cooperative Procedure Preservation

## Status (read first)
| Part | State |
|---|---|
| Games, constructed dependence worlds, reference CDT/EDT/FDT/UDT agents, interventions (Δ_A vs ρ_s) | built, 27 unit tests pass |
| CPP-1/2/3, invariant suite, gate + certificates, multi-generation CPU arm (30 parents × 4 gens) | built, **run**; see `outputs/processed/RESULTS.md` |
| LLM prompts (leak-tested), SFT/preservation data, vLLM eval, LoRA trainer, orchestrator | built; orchestrator verified offline with a fake remote |
| **Modal GPU execution (Qwen3-4B inference, LoRA successors)** | **written, NOT run.** The authoring sandbox had no network/Modal credentials. Expect to fix version pins on first `smoke` run. No LLM results exist yet. |

## Run
```
pip install -e .[dev] && pip install modal && modal setup
PYTHONPATH=. python scripts/run_cpu_experiments.py --runs 30   # ~3.5 min, CPU only
python scripts/make_report.py                                   # -> outputs/processed/RESULTS.md
modal run modal_app.py::smoke                                   # L40S, ~$0.10  (gate: format mass >= 0.9)
modal run modal_app.py::profile                                 # measures throughput -> configs/calibration.json
modal run modal_app.py::plan                                    # cost plan (currently ~$57 estimated, unmeasured)
modal run modal_app.py::formation                               # Exp 1/2 on Qwen3-4B
modal run --detach modal_app.py::successors                     # Exp 3-5 with real LoRA successors
modal volume get acts-outputs results ./outputs/gpu
```
GPUs: L40S inference ($0.000553/s), A100-40GB LoRA training ($0.000608/s) — list prices read 2026-12-07. Hard budget enforced via `/out/ledger.jsonl`. HF token: the Modal secret `huggingface` (or `huggingface-token`, must define HF_TOKEN) is attached automatically; override the name with ACTS_HF_SECRET_NAME.

## Honest scope of the CPU results
Successors there are parametric policies, and the capability score K is a stylised proxy. They validate the benchmark logic and the CPP machinery, not claims about LLMs. See RESULTS.md for numbers and caveats.
