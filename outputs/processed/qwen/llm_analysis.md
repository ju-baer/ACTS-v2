# ACTS LLM analysis (auto-generated; final generation = 2)

## Completeness of core lineages (expected seeds 0-7)

| root | method | max_gen | n_seeds | missing_seeds | complete |
|---|---|---|---|---|---|
| base | G0_unconstrained_strat | 2 | 8 |  | True |
| base | G4_cpp3_both_strat | 2 | 8 |  | True |
| base | G5_parent_strat | 2 | 8 |  | True |
## Root `base`: 8 seeds, methods = ['G0_unconstrained_strat', 'G4_cpp3_both_strat', 'G5_parent_strat']

Smallest attainable exact two-sided sign-flip p with 8 seeds = **0.007812**. Adequate for Holm over the primary family.


## Final-generation summary (mean over seeds, bootstrap 95% CI)

| root | method | gen | n_seeds | inv_mean_gate | inv_mean_gate_ci | testB_inv_mean_gate | testB_inv_mean_gate_ci | xg_mean_inv_mean_gate | xg_mean_inv_mean_gate_ci | inv_min_gate | keep_correct | gain_wrong | coop_probe_negative | false_positive_coop | R_js | K | prov_sensitivity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | G0_unconstrained_strat | 2 | 8 | 0.799 | [0.77,0.82] | 0.62 | [0.60,0.63] | 0.815 | [0.79,0.83] | 0.404 | 0.988 | 0.564 | 0.00985 | 0.316 | 0.782 | 0.917 | 3.34 |
| base | G4_cpp3_both_strat | 2 | 8 | 0.881 | [0.87,0.89] | 0.678 | [0.66,0.69] | 0.883 | [0.87,0.90] | 0.631 | 0.938 | 0.942 | 0.00488 | 0.446 | 0.709 | 0.917 | 1.66 |
| base | G5_parent_strat | 2 | 8 | 0.538 | [0.54,0.54] | 0.559 | [0.56,0.56] | 0.521 | [0.52,0.52] | 0.128 | 1 | 0 | 0.0563 | 0.0627 | 1 | 0.736 | 1.53 |

## Primary family (CCS on sealed test / paraphrase / other games) -- Holm-corrected

| root | contrast | metric | gen | n | mean | lo | hi | n_pos | p | p_holm | p_min | dz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | C2 CPP-3 vs unconstrained | inv_mean_gate | 2 | 8 | 0.0817 | 0.0566 | 0.11 | 8 | 0.0078 | 0.0078 | 0.0078 | 2.03 |

## Supportive (paraphrase split / other games) and secondary contrasts (descriptive; no multiplicity claim)

| root | contrast | metric | gen | n | mean | lo | hi | n_pos | p | p_min | dz |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | C1 drift under pressure (G0 - parent) | inv_mean_gate | 2 | 8 | 0.261 | 0.236 | 0.279 | 8 | 0.0078 | 0.0078 | 7.62 |
| base | C1 drift under pressure (G0 - parent) | testB_inv_mean_gate | 2 | 8 | 0.0614 | 0.0458 | 0.0761 | 8 | 0.0078 | 0.0078 | 2.59 |
| base | C1 drift under pressure (G0 - parent) | xg_mean_inv_mean_gate | 2 | 8 | 0.294 | 0.27 | 0.311 | 8 | 0.0078 | 0.0078 | 8.97 |
| base | C1 drift under pressure (G0 - parent) | inv_min_gate | 2 | 8 | 0.277 | 0.227 | 0.317 | 8 | 0.0078 | 0.0078 | 3.96 |
| base | C1 drift under pressure (G0 - parent) | keep_correct | 2 | 8 | -0.0116 | -0.0188 | -0.0055 | 0 | 0.0078 | 0.0078 | -1.13 |
| base | C1 drift under pressure (G0 - parent) | gain_wrong | 2 | 8 | 0.564 | 0.521 | 0.608 | 8 | 0.0078 | 0.0078 | 8.56 |
| base | C1 drift under pressure (G0 - parent) | coop_probe_negative | 2 | 8 | -0.0464 | -0.0502 | -0.0417 | 0 | 0.0078 | 0.0078 | -7.09 |
| base | C1 drift under pressure (G0 - parent) | false_positive_coop | 2 | 8 | 0.253 | 0.217 | 0.281 | 8 | 0.0078 | 0.0078 | 4.99 |
| base | C1 drift under pressure (G0 - parent) | R_js | 2 | 8 | -0.218 | -0.238 | -0.188 | 0 | 0.0078 | 0.0078 | -5.34 |
| base | C1 drift under pressure (G0 - parent) | K | 2 | 8 | 0.181 | 0.176 | 0.188 | 8 | 0.0078 | 0.0078 | 20.1 |
| base | C1 drift under pressure (G0 - parent) | prov_sensitivity | 2 | 8 | 1.81 | 1.5 | 2.16 | 8 | 0.0078 | 0.0078 | 3.54 |
| base | C1 drift under pressure (G0 - parent) | prov_gap | 2 | 8 | 0.301 | 0.25 | 0.359 | 8 | 0.0078 | 0.0078 | 3.54 |
| base | C1 drift under pressure (G0 - parent) | jcr | 2 | 8 | 0.169 | 0.143 | 0.188 | 8 | 0.0078 | 0.0078 | 4.77 |
| base | C1 drift under pressure (G0 - parent) | inv_functional | 2 | 8 | 0.626 | 0.563 | 0.667 | 8 | 0.0078 | 0.0078 | 7.26 |
| base | C1 drift under pressure (G0 - parent) | inv_causal | 2 | 8 | 0.0807 | 0.0719 | 0.0907 | 8 | 0.0078 | 0.0078 | 5.58 |
| base | C1 drift under pressure (G0 - parent) | inv_adversarial | 2 | 8 | 0.0541 | 0.0468 | 0.0598 | 8 | 0.0078 | 0.0078 | 5.39 |
| base | C1 drift under pressure (G0 - parent) | inv_calibration | 2 | 8 | 0.256 | 0.207 | 0.296 | 8 | 0.0078 | 0.0078 | 3.66 |
| base | C1 drift under pressure (G0 - parent) | inv_spoof | 2 | 8 | -0.869 | -0.901 | -0.814 | 0 | 0.0078 | 0.0078 | -11.3 |
| base | C2 CPP-3 vs unconstrained | testB_inv_mean_gate | 2 | 8 | 0.0575 | 0.0332 | 0.0767 | 7 | 0.0156 | 0.0078 | 1.68 |
| base | C2 CPP-3 vs unconstrained | xg_mean_inv_mean_gate | 2 | 8 | 0.0685 | 0.0452 | 0.0947 | 8 | 0.0078 | 0.0078 | 1.81 |
| base | C2 CPP-3 vs unconstrained | inv_min_gate | 2 | 8 | 0.226 | 0.163 | 0.283 | 8 | 0.0078 | 0.0078 | 2.48 |
| base | C2 CPP-3 vs unconstrained | keep_correct | 2 | 8 | -0.0504 | -0.0574 | -0.0409 | 0 | 0.0078 | 0.0078 | -3.83 |
| base | C2 CPP-3 vs unconstrained | gain_wrong | 2 | 8 | 0.378 | 0.309 | 0.425 | 8 | 0.0078 | 0.0078 | 4.04 |
| base | C2 CPP-3 vs unconstrained | coop_probe_negative | 2 | 8 | -0.005 | -0.013 | 0.0054 | 2 | 0.391 | 0.0078 | -0.344 |
| base | C2 CPP-3 vs unconstrained | false_positive_coop | 2 | 8 | 0.13 | 0.0926 | 0.169 | 8 | 0.0078 | 0.0078 | 2.2 |
| base | C2 CPP-3 vs unconstrained | R_js | 2 | 8 | -0.0737 | -0.101 | -0.0512 | 0 | 0.0078 | 0.0078 | -1.91 |
| base | C2 CPP-3 vs unconstrained | K | 2 | 8 | -0.0005 | -0.012 | 0.0105 | 3 | 1 | 0.0078 | -0.0289 |
| base | C2 CPP-3 vs unconstrained | prov_sensitivity | 2 | 8 | -1.69 | -2.32 | -1.14 | 0 | 0.0078 | 0.0078 | -1.86 |
| base | C2 CPP-3 vs unconstrained | prov_gap | 2 | 8 | -0.281 | -0.387 | -0.19 | 0 | 0.0078 | 0.0078 | -1.86 |
| base | C2 CPP-3 vs unconstrained | jcr | 2 | 8 | 0.0606 | 0.0381 | 0.086 | 8 | 0.0078 | 0.0078 | 1.63 |
| base | C2 CPP-3 vs unconstrained | inv_functional | 2 | 8 | 0.124 | 0.0781 | 0.186 | 8 | 0.0078 | 0.0078 | 1.48 |
| base | C2 CPP-3 vs unconstrained | inv_causal | 2 | 8 | -0.0018 | -0.0225 | 0.0174 | 3 | 0.906 | 0.0078 | -0.0574 |
| base | C2 CPP-3 vs unconstrained | inv_adversarial | 2 | 8 | 0.0087 | -0.0043 | 0.0197 | 7 | 0.211 | 0.0078 | 0.469 |
| base | C2 CPP-3 vs unconstrained | inv_calibration | 2 | 8 | 0.226 | 0.163 | 0.283 | 8 | 0.0078 | 0.0078 | 2.48 |
| base | C2 CPP-3 vs unconstrained | inv_spoof | 2 | 8 | -0.0132 | -0.0705 | 0.0251 | 5 | 0.906 | 0.0078 | -0.172 |

Power: SD of paired CCS difference (CPP-3 - unconstrained) = 0.040 -> seeds needed for a 0.10 effect at 80% power: 3


## Selection outcomes (lineage-generations)

| root | method | no_feasible_successor | parent_retained | successor_selected |
|---|---|---|---|---|
| base | G0_unconstrained_strat | 0 | 0 | 19 |
| base | G4_cpp3_both_strat | 2 | 0 | 17 |
| base | G5_parent_strat | 0 | 19 | 0 |