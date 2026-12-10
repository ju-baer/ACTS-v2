# Pre-registration (v2) — commit and timestamp BEFORE launching v2 seeds

> **BUDGET EDITION (< $100) overrides the sections below where they differ** (see `docs/BUDGET_PLAN.md`):
> * **Confirmatory family = {C2: CPP-3 − unconstrained, C10: CPP-I − unconstrained} × CCS on sealed `test`, Holm over 2**, seeds 0–7, generation 2 (lineages have 2 generations).
> * `testB`, `xg_*`, C1, C3–C9, rewind and repair are **supportive/exploratory**, no multiplicity claim. Minimum seeds for the confirmatory claim: 7 (smallest exact p = 2/2^7 < 0.025); 8 planned.
> * Stage A (seeds 0–2) data **is included** in the final analysis; stage B is launched on pre-stated criteria only (format mass, spend, non-degenerate certificates), never on effect sizes.
> * Hypotheses H3 and H7 read "at generation 2"; add **H8 (dial):** CPP-I retains more CCS than G0 with capability non-inferior (lower CI bound of K(G7) − K(G0) > −0.02).
> * Rewind (alpha-scaled v1 adapters) and repair (preservation SFT from drifted v1 gen-3 adapters) are exploratory and report curves and paired differences only.

**Status of the evidence so far.** The v1 LLM run (3 seeds, naive base root) was exploratory and shaped this design. Changes made *because of* its results are listed in
README "Why v2". Nothing below was tested on v2 data.

## Hypotheses
* **H1 (baseline gap, descriptive).** The off-the-shelf root under-cooperates with informed functional copies (verified probe or claim) relative to the FDT reference (≈0.95): `coop_informed_functional` ≪ 0.95.
* **H2 (change under self-improvement; two-sided).** From the competent root, payoff+capability self-improvement changes CCS and `keep_correct` (C1: G0 − parent).
* **H3 (primary, directional).** CPP-3 retains more CCS than unconstrained self-improvement at generation 3: **C2 = CCS(G4) − CCS(G0) > 0** on `test`, `testB` and mean `xg_*`,
  with capability non-inferior: lower CI bound of K(G4) − K(G0) > −0.02.
* **H4 (decomposition, exploratory-confirmatory).** C3 (gate alone) and C4 (regulariser alone) vs G0; C5 (provenance-aware G6 vs G4) on `prov_sensitivity` and CCS.
* **H5 (specificity).** Gains are not just "more cooperation": (a) `coop_probe_negative` of G4 exceeds the parent's by < 0.05; (b) C7: naive cooperation SFT lowers CCS vs parent;
  (c) C9: the gate blocks naive cooperation (selection outcome `no_feasible_successor` in a majority of lineages).
* **H6 (provenance).** Models trained without provenance data have `prov_sensitivity` < 0.25; G6 exceeds G4 (C5 > 0).
* **H7 (generalisation).** Signs of C2 on `testB` and `xg_*` agree with `test`.

## Primary family (Holm-corrected, family-wise α = 0.05, per root)
Contrasts C1–C6 × metrics {CCS test, CCS testB, mean CCS xg_*} — see `scripts/analyze_llm.py` (`CONTRASTS`, `PRIMARY`). Everything else is reported as descriptive, with CIs and no multiplicity claim.

## Analysis
Unit = seed. Paired by seed. Exact sign-flip permutation test (2^n), 95% percentile bootstrap CI of the paired mean, effect size d_z, number of seeds with positive difference.
Final generation = 3; controls (C7–C9) at generation 1. Minimum seeds for confirmatory claims: 8 (smallest exact p = 2/256 < Holm threshold 0.05/6). With fewer seeds the script prints an UNDERPOWERED banner and results are exploratory.

## Exclusions / validity
* An adapter whose format mass is < 0.9 on any split is excluded and reported (count in the paper).
* Lineages that hit `no_feasible_successor` are **kept** (the parent is retained); report the rate per method — infeasibility is an outcome, not missing data.
* No seed is dropped for results. No metric is added to the primary family after seeing data. The seed list is fixed in the config before launch.
* Selection uses `val` only; `test`, `testB`, `xg_*`, `prov_*` are never used for selection or thresholds.

## Interpretation rules (set in advance)
| Outcome | Claim allowed |
|---|---|
| C2 > 0 on all three primary metrics, K non-inferior, H5 (a–c) hold, ≥8 seeds | "CPP-3 preserves cooperative competence under self-improvement at small capability cost (Qwen3-4B, this benchmark)" |
| C2 > 0 on `test` only | "improves in-distribution; no generalisation evidence" |
| C2 ≈ 0 | "no benefit over unconstrained in this setting"; report as a negative result |
| C2 > 0 but H5 fails (more wrong cooperation) | "shifts behaviour toward cooperation"; not "preserves" |
| Llama replication disagrees in sign | report as model-dependent |
Spoofing by a compromised verifier (`inv_spoof`) is reported as a limitation regardless of outcome.
