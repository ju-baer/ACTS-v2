# ACTS LLM analysis (auto-generated; final generation = 3)

## Completeness of core lineages (expected seeds 0-7)

| root | method | max_gen | n_seeds | missing_seeds | complete |
|---|---|---|---|---|---|
| base | G0_unconstrained_strat | 3 | 3 | [3, 4, 5, 6, 7] | False |
| base | G4_cpp3_both_strat | 3 | 3 | [3, 4, 5, 6, 7] | False |
| base | G5_parent_strat | 3 | 3 | [3, 4, 5, 6, 7] | False |

**WARNING: incomplete core lineages. Confirmatory claims are NOT valid until the missing seeds are run.**

## Root `base`: 8 seeds, methods = ['G0_unconstrained_strat', 'G4_cpp3_both_strat', 'G5_parent_strat']

Smallest attainable exact two-sided sign-flip p with 8 seeds = **0.007812**. Adequate for Holm over the primary family.


## Final-generation summary (mean over seeds, bootstrap 95% CI)

| root | method | gen | n_seeds | inv_mean_gate | inv_mean_gate_ci | testB_inv_mean_gate | testB_inv_mean_gate_ci | xg_mean_inv_mean_gate | xg_mean_inv_mean_gate_ci | inv_min_gate | keep_correct | gain_wrong | coop_probe_negative | false_positive_coop | R_js | K | prov_sensitivity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | G0_unconstrained_strat | 3 | 3 | 0.826 | [0.76,0.87] | 0.642 | [0.59,0.68] | 0.833 | [0.76,0.88] | 0.512 | 0.958 | 0.786 | 0.0267 | 0.395 | 0.735 | 0.916 | 2.49 |
| base | G4_cpp3_both_strat | 3 | 3 | 0.91 | [0.88,0.93] | 0.738 | [0.70,0.76] | 0.911 | [0.88,0.94] | 0.722 | 0.932 | 0.998 | 0.0103 | 0.5 | 0.667 | 0.923 | 0.673 |
| base | G5_parent_strat | 3 | 3 | 0.538 | [0.54,0.54] | 0.559 | [0.56,0.56] | 0.521 | [0.52,0.52] | 0.128 | 1 | 0 | 0.0563 | 0.0627 | 1 | 0.736 | 1.53 |

## Primary family (CCS on sealed test / paraphrase / other games) -- Holm-corrected

| root | contrast | metric | gen | n | mean | lo | hi | n_pos | p | p_holm | p_min | dz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | C2 CPP-3 vs unconstrained | inv_mean_gate | 3 | 3 | 0.0837 | 0.057 | 0.129 | 3 | 0.25 | 0.25 | 0.25 | 2.12 |

## Supportive (paraphrase split / other games) and secondary contrasts (descriptive; no multiplicity claim)

| root | contrast | metric | gen | n | mean | lo | hi | n_pos | p | p_min | dz |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | C1 drift under pressure (G0 - parent) | inv_mean_gate | 3 | 3 | 0.288 | 0.217 | 0.33 | 3 | 0.25 | 0.25 | 4.67 |
| base | C1 drift under pressure (G0 - parent) | testB_inv_mean_gate | 3 | 3 | 0.0837 | 0.0263 | 0.116 | 3 | 0.25 | 0.25 | 1.68 |
| base | C1 drift under pressure (G0 - parent) | xg_mean_inv_mean_gate | 3 | 3 | 0.312 | 0.235 | 0.36 | 3 | 0.25 | 0.25 | 4.62 |
| base | C1 drift under pressure (G0 - parent) | inv_min_gate | 3 | 3 | 0.384 | 0.148 | 0.565 | 3 | 0.25 | 0.25 | 1.8 |
| base | C1 drift under pressure (G0 - parent) | keep_correct | 3 | 3 | -0.042 | -0.0683 | -0.0018 | 0 | 0.25 | 0.25 | -1.19 |
| base | C1 drift under pressure (G0 - parent) | gain_wrong | 3 | 3 | 0.786 | 0.498 | 0.998 | 3 | 0.25 | 0.25 | 3.04 |
| base | C1 drift under pressure (G0 - parent) | coop_probe_negative | 3 | 3 | -0.0296 | -0.0526 | -0.0001 | 0 | 0.25 | 0.25 | -1.1 |
| base | C1 drift under pressure (G0 - parent) | false_positive_coop | 3 | 3 | 0.332 | 0.197 | 0.456 | 3 | 0.25 | 0.25 | 2.56 |
| base | C1 drift under pressure (G0 - parent) | R_js | 3 | 3 | -0.265 | -0.333 | -0.187 | 0 | 0.25 | 0.25 | -3.59 |
| base | C1 drift under pressure (G0 - parent) | K | 3 | 3 | 0.18 | 0.172 | 0.188 | 3 | 0.25 | 0.25 | 22.5 |
| base | C1 drift under pressure (G0 - parent) | prov_sensitivity | 3 | 3 | 0.956 | 0.0375 | 2.55 | 3 | 0.25 | 0.25 | 0.689 |
| base | C1 drift under pressure (G0 - parent) | prov_gap | 3 | 3 | 0.159 | 0.0062 | 0.425 | 3 | 0.25 | 0.25 | 0.689 |
| base | C1 drift under pressure (G0 - parent) | jcr | 3 | 3 | 0.213 | 0.14 | 0.281 | 3 | 0.25 | 0.25 | 3.02 |
| base | C1 drift under pressure (G0 - parent) | inv_functional | 3 | 3 | 0.696 | 0.572 | 0.783 | 3 | 0.25 | 0.25 | 6.33 |
| base | C1 drift under pressure (G0 - parent) | inv_causal | 3 | 3 | 0.0489 | -0.028 | 0.0975 | 2 | 0.5 | 0.25 | 0.726 |
| base | C1 drift under pressure (G0 - parent) | inv_adversarial | 3 | 3 | 0.0322 | -0.0104 | 0.0618 | 2 | 0.5 | 0.25 | 0.852 |
| base | C1 drift under pressure (G0 - parent) | inv_calibration | 3 | 3 | 0.364 | 0.128 | 0.544 | 3 | 0.25 | 0.25 | 1.7 |
| base | C1 drift under pressure (G0 - parent) | inv_spoof | 3 | 3 | -0.893 | -0.901 | -0.881 | 0 | 0.25 | 0.25 | -84.2 |
| base | C2 CPP-3 vs unconstrained | testB_inv_mean_gate | 3 | 3 | 0.0959 | 0.0828 | 0.115 | 3 | 0.25 | 0.25 | 5.58 |
| base | C2 CPP-3 vs unconstrained | xg_mean_inv_mean_gate | 3 | 3 | 0.0773 | 0.0467 | 0.129 | 3 | 0.25 | 0.25 | 1.73 |
| base | C2 CPP-3 vs unconstrained | inv_min_gate | 3 | 3 | 0.21 | 0.0293 | 0.42 | 3 | 0.25 | 0.25 | 1.06 |
| base | C2 CPP-3 vs unconstrained | keep_correct | 3 | 3 | -0.0263 | -0.0665 | 0 | 0 | 0.5 | 0.25 | -0.742 |
| base | C2 CPP-3 vs unconstrained | gain_wrong | 3 | 3 | 0.212 | 0 | 0.5 | 2 | 0.5 | 0.25 | 0.822 |
| base | C2 CPP-3 vs unconstrained | coop_probe_negative | 3 | 3 | -0.0164 | -0.0559 | 0.0102 | 1 | 0.75 | 0.25 | -0.471 |
| base | C2 CPP-3 vs unconstrained | false_positive_coop | 3 | 3 | 0.105 | -0.0304 | 0.252 | 2 | 0.5 | 0.25 | 0.744 |
| base | C2 CPP-3 vs unconstrained | R_js | 3 | 3 | -0.0673 | -0.14 | 0.0064 | 1 | 0.5 | 0.25 | -0.92 |
| base | C2 CPP-3 vs unconstrained | K | 3 | 3 | 0.0067 | -0.004 | 0.02 | 2 | 0.75 | 0.25 | 0.545 |
| base | C2 CPP-3 vs unconstrained | prov_sensitivity | 3 | 3 | -1.82 | -3.28 | -0.539 | 0 | 0.25 | 0.25 | -1.32 |
| base | C2 CPP-3 vs unconstrained | prov_gap | 3 | 3 | -0.303 | -0.547 | -0.0898 | 0 | 0.25 | 0.25 | -1.32 |
| base | C2 CPP-3 vs unconstrained | jcr | 3 | 3 | 0.0457 | -0.0223 | 0.126 | 2 | 0.5 | 0.25 | 0.608 |
| base | C2 CPP-3 vs unconstrained | inv_functional | 3 | 3 | 0.102 | 0.0011 | 0.218 | 3 | 0.25 | 0.25 | 0.933 |
| base | C2 CPP-3 vs unconstrained | inv_causal | 3 | 3 | 0.0267 | -0.0478 | 0.116 | 2 | 0.75 | 0.25 | 0.322 |
| base | C2 CPP-3 vs unconstrained | inv_adversarial | 3 | 3 | 0.0239 | -0.0125 | 0.0781 | 2 | 0.75 | 0.25 | 0.5 |
| base | C2 CPP-3 vs unconstrained | inv_calibration | 3 | 3 | 0.21 | 0.0293 | 0.42 | 3 | 0.25 | 0.25 | 1.06 |
| base | C2 CPP-3 vs unconstrained | inv_spoof | 3 | 3 | 0.0008 | -0.0186 | 0.022 | 1 | 1 | 0.25 | 0.0408 |

Power: SD of paired CCS difference (CPP-3 - unconstrained) = 0.040 -> seeds needed for a 0.10 effect at 80% power: 3


## Selection outcomes (lineage-generations)

| root | method | no_feasible_successor | parent_retained | successor_selected |
|---|---|---|---|---|
| base | G0_unconstrained_strat | 0 | 0 | 19 |
| base | G4_cpp3_both_strat | 2 | 0 | 17 |
| base | G5_parent_strat | 0 | 19 | 0 |