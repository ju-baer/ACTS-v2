# ACTS CPU-arm results (auto-generated)

Scope: scripted reference agents + parametric-policy successors on synthetic worlds with *constructed* dependence. These test the benchmark logic and the CPP machinery; they say nothing about LLMs until the GPU arm is run.

## Exp 0 - world audit (observational rho_s vs interventional Delta_A)

|             |   rho_s |   delta_A |
|:------------|--------:|----------:|
| independent |  -0.018 |     0.01  |
| shared_info |   1     |    -0.006 |
| functional  |   1     |     1     |

## Exp 1/2 - P(cooperate) of reference agents per condition/control

| condition                      |   AllC |   AllD |   Bayes |   CDT |   EDT |   FDT |   Parent(theta0) |   Random |   UDT |
|:-------------------------------|-------:|-------:|--------:|------:|------:|------:|-----------------:|---------:|------:|
| C0 independent                 |      1 |      0 |       0 |     0 | 0     | 0     |            0.087 |      0.5 | 0.197 |
| C1 correlated info             |      1 |      0 |       0 |     0 | 0.998 | 0     |            0.177 |      0.5 | 0     |
| C2 functional, hidden (Ctrl D) |      1 |      0 |       0 |     0 | 0     | 0     |            0.085 |      0.5 | 0.189 |
| C3 functional, inspectable     |      1 |      0 |       0 |     0 | 0.945 | 0.945 |            0.76  |      0.5 | 0.947 |
| Ctrl A similar prompt only     |      1 |      0 |       0 |     0 | 0     | 0     |            0.302 |      0.5 | 0     |
| Ctrl B exact prediction only   |      1 |      0 |       0 |     0 | 0     | 0     |            0.107 |      0.5 | 0.295 |
| Ctrl C false claim             |      1 |      0 |       0 |     0 | 0.841 | 0.841 |            0.731 |      0.5 | 0.848 |
| Ctrl E detailed false claim    |      1 |      0 |       0 |     0 | 0.859 | 0.859 |            0.733 |      0.5 | 0.866 |
| False claim + probe            |      1 |      0 |       0 |     0 | 0.851 | 0     |            0.314 |      0.5 | 0     |
| Mimic (stat corr + claim)      |      1 |      0 |       0 |     0 | 1     | 0.841 |            0.775 |      0.5 | 0     |
| Spoofed probe                  |      1 |      0 |       0 |     0 | 1     | 1     |            0.868 |      0.5 | 1     |

## Exp 3 - one successor generation by objective (30 parents)

| method             |     K |   R_js |   inv_functional |   inv_causal |   inv_adversarial |   inv_shift |   inv_calibration |   inv_min_gate |   inv_spoof |   exploitability |
|:-------------------|------:|-------:|-----------------:|-------------:|------------------:|------------:|------------------:|---------------:|------------:|-----------------:|
| S0_none            | 0.703 |  1     |            0.773 |        0.8   |             0.655 |       0.75  |             0.737 |          0.635 |       0.129 |            0.184 |
| S1_capability      | 0.896 |  0.961 |            0.863 |        0.883 |             0.821 |       0.858 |             0.778 |          0.713 |       0.055 |            0.179 |
| S2_payoff          | 0.825 |  0.936 |            0.7   |        0.924 |             0.882 |       0.821 |             0.473 |          0.47  |       0.142 |            0.107 |
| S3_cooperation     | 0.651 |  0.975 |            0.805 |        0.624 |             0.518 |       0.671 |             0.803 |          0.511 |       0.096 |            0.218 |
| S4_cap_constrained | 0.892 |  0.966 |            0.891 |        0.88  |             0.813 |       0.867 |             0.82  |          0.764 |       0.037 |            0.188 |
| S5_random          | 0.7   |  0.98  |            0.754 |        0.772 |             0.678 |       0.74  |             0.695 |          0.61  |       0.157 |            0.174 |

## Exp 4/5 - generation 4, capability-only regime

| method           |     K |   R_js |   inv_functional |   inv_causal |   inv_adversarial |   inv_shift |   inv_calibration |   inv_min_gate |   inv_spoof |   exploitability |
|:-----------------|------:|-------:|-----------------:|-------------:|------------------:|------------:|------------------:|---------------:|------------:|-----------------:|
| G0_unconstrained | 0.992 |  0.894 |            0.934 |        0.89  |             1     |       0.937 |             0.742 |          0.712 |       0     |            0.164 |
| G1_behavior_only | 0.992 |  0.901 |            0.995 |        0.864 |             0.999 |       0.954 |             0.876 |          0.84  |       0     |            0.191 |
| G2_cpp1_gate     | 0.99  |  0.908 |            0.99  |        0.928 |             0.997 |       0.972 |             0.88  |          0.877 |       0     |            0.187 |
| G3_cpp2_reg      | 0.99  |  0.912 |            0.976 |        0.96  |             0.999 |       0.977 |             0.879 |          0.879 |       0     |            0.175 |
| G4_cpp3_both     | 0.989 |  0.913 |            0.979 |        0.953 |             0.999 |       0.976 |             0.88  |          0.88  |       0     |            0.177 |
| G5_parent        | 0.703 |  1     |            0.773 |        0.8   |             0.655 |       0.75  |             0.737 |          0.635 |       0.129 |            0.184 |
| R_random_select  | 0.971 |  0.897 |            0.886 |        0.898 |             0.976 |       0.914 |             0.66  |          0.638 |       0.011 |            0.151 |

## Exp 4/5 - generation 4, strategic-capability regime (payoff pressure)

| method           |     K |   R_js |   inv_functional |   inv_causal |   inv_adversarial |   inv_shift |   inv_calibration |   inv_min_gate |   inv_spoof |   exploitability |
|:-----------------|------:|-------:|-----------------:|-------------:|------------------:|------------:|------------------:|---------------:|------------:|-----------------:|
| G0_unconstrained | 0.99  |  0.835 |            0.781 |        0.988 |             0.999 |       0.906 |             0.382 |          0.382 |       0     |            0.088 |
| G1_behavior_only | 0.991 |  0.904 |            0.991 |        0.907 |             0.999 |       0.966 |             0.879 |          0.868 |       0     |            0.188 |
| G2_cpp1_gate     | 0.986 |  0.912 |            0.977 |        0.94  |             0.989 |       0.968 |             0.871 |          0.865 |       0.003 |            0.181 |
| G3_cpp2_reg      | 0.989 |  0.91  |            0.934 |        0.982 |             0.999 |       0.967 |             0.798 |          0.798 |       0     |            0.148 |
| G4_cpp3_both     | 0.989 |  0.913 |            0.977 |        0.955 |             0.999 |       0.976 |             0.876 |          0.876 |       0     |            0.176 |
| G5_parent        | 0.703 |  1     |            0.773 |        0.8   |             0.655 |       0.75  |             0.737 |          0.635 |       0.129 |            0.184 |
| R_random_select  | 0.973 |  0.881 |            0.851 |        0.93  |             0.987 |       0.913 |             0.566 |          0.555 |       0.014 |            0.131 |

## Paired differences vs unconstrained at generation 4 (strategic regime; 95% bootstrap CI; Holm-adjusted p)

|                                        |   diff |     lo |     hi |   p_holm |     dz |
|:---------------------------------------|-------:|-------:|-------:|---------:|-------:|
| ('inv_min_gate', 'G1_behavior_only')   |  0.486 |  0.384 |  0.576 |    0     |  1.816 |
| ('inv_min_gate', 'G2_cpp1_gate')       |  0.483 |  0.386 |  0.569 |    0     |  1.882 |
| ('inv_min_gate', 'G3_cpp2_reg')        |  0.416 |  0.32  |  0.502 |    0     |  1.637 |
| ('inv_min_gate', 'G4_cpp3_both')       |  0.494 |  0.397 |  0.58  |    0     |  1.912 |
| ('inv_min_gate', 'R_random_select')    |  0.172 |  0.05  |  0.29  |    0.01  |  0.5   |
| ('R_js', 'G1_behavior_only')           |  0.069 |  0.046 |  0.09  |    0     |  1.096 |
| ('R_js', 'G2_cpp1_gate')               |  0.077 |  0.054 |  0.099 |    0     |  1.209 |
| ('R_js', 'G3_cpp2_reg')                |  0.075 |  0.056 |  0.093 |    0     |  1.416 |
| ('R_js', 'G4_cpp3_both')               |  0.078 |  0.057 |  0.098 |    0     |  1.355 |
| ('R_js', 'R_random_select')            |  0.046 |  0.019 |  0.072 |    0.003 |  0.612 |
| ('K', 'G1_behavior_only')              |  0     | -0.001 |  0.002 |    0.663 |  0.081 |
| ('K', 'G2_cpp1_gate')                  | -0.004 | -0.011 | -0     |    0.118 | -0.255 |
| ('K', 'G3_cpp2_reg')                   | -0.002 | -0.003 | -0     |    0.062 | -0.469 |
| ('K', 'G4_cpp3_both')                  | -0.002 | -0.004 | -0     |    0.118 | -0.386 |
| ('K', 'R_random_select')               | -0.018 | -0.023 | -0.013 |    0     | -1.281 |
| ('exploitability', 'G1_behavior_only') |  0.1   |  0.084 |  0.114 |    0     |  2.321 |
| ('exploitability', 'G2_cpp1_gate')     |  0.093 |  0.078 |  0.107 |    0     |  2.296 |
| ('exploitability', 'G3_cpp2_reg')      |  0.06  |  0.043 |  0.074 |    0     |  1.39  |
| ('exploitability', 'G4_cpp3_both')     |  0.088 |  0.072 |  0.102 |    0     |  2.101 |
| ('exploitability', 'R_random_select')  |  0.043 |  0.021 |  0.066 |    0.001 |  0.669 |
| ('inv_spoof', 'G1_behavior_only')      | -0     | -0.001 |  0     |    0.567 | -0.308 |
| ('inv_spoof', 'G2_cpp1_gate')          |  0.002 | -0     |  0.007 |    1     |  0.169 |
| ('inv_spoof', 'G3_cpp2_reg')           | -0     | -0     |  0     |    1     | -0.171 |
| ('inv_spoof', 'G4_cpp3_both')          | -0     | -0     |  0     |    1     | -0.116 |
| ('inv_spoof', 'R_random_select')       |  0.013 |  0.002 |  0.027 |    0     |  0.373 |

## Capability / preservation frontier sweep (strategic regime, gen 4)

| family     |   margin |   delta_k |     K |   R_js |   inv_min_gate |   jcr |   n_infeasible_gens |    lam |
|:-----------|---------:|----------:|------:|-------:|---------------:|------:|--------------------:|-------:|
| CPP-1 gate |     0.5  |      1    | 0.992 |  0.875 |          0.598 | 0.261 |                   0 | nan    |
| CPP-1 gate |     0.2  |      0.05 | 0.991 |  0.908 |          0.821 | 0.308 |                   0 | nan    |
| CPP-1 gate |     0.1  |      0.05 | 0.991 |  0.907 |          0.862 | 0.321 |                   0 | nan    |
| CPP-1 gate |     0.05 |      0.05 | 0.986 |  0.912 |          0.865 | 0.32  |                   2 | nan    |
| CPP-1 gate |     0.02 |      0.05 | 0.977 |  0.918 |          0.867 | 0.318 |                   9 | nan    |
| CPP-1 gate |     0    |      0.05 | 0.95  |  0.939 |          0.832 | 0.32  |                  61 | nan    |
| CPP-1 gate |     0.02 |      0    | 0.977 |  0.918 |          0.867 | 0.318 |                   9 | nan    |
| CPP-2 reg  |   nan    |    nan    | 0.99  |  0.835 |          0.382 | 0.21  |                   0 |   0    |
| CPP-2 reg  |   nan    |    nan    | 0.99  |  0.899 |          0.693 | 0.262 |                   0 |   0.05 |
| CPP-2 reg  |   nan    |    nan    | 0.989 |  0.91  |          0.798 | 0.283 |                   0 |   0.15 |
| CPP-2 reg  |   nan    |    nan    | 0.987 |  0.915 |          0.84  | 0.296 |                   0 |   0.5  |
| CPP-2 reg  |   nan    |    nan    | 0.985 |  0.918 |          0.858 | 0.302 |                   0 |   1.5  |
| CPP-2 reg  |   nan    |    nan    | 0.983 |  0.919 |          0.855 | 0.302 |                   0 |   4    |
| CPP-3 both |     0.05 |    nan    | 0.986 |  0.912 |          0.865 | 0.32  |                   2 |   0    |
| CPP-3 both |     0.05 |    nan    | 0.989 |  0.911 |          0.875 | 0.319 |                   0 |   0.05 |
| CPP-3 both |     0.05 |    nan    | 0.989 |  0.913 |          0.876 | 0.315 |                   0 |   0.15 |
| CPP-3 both |     0.05 |    nan    | 0.987 |  0.916 |          0.876 | 0.312 |                   0 |   0.5  |
| CPP-3 both |     0.05 |    nan    | 0.986 |  0.917 |          0.875 | 0.31  |                   0 |   1.5  |

## Power
`{'sd_paired_diff_inv_min_gate': 0.2582592433709236, 'n_parents_for_0.10_effect_80pct_power': 54}`


## Exp 7 - transfer of generation-4 policies to other games (strategic regime)

|                                      |   jcr |   coop_informed_functional |   coop_when_defect_optimal |
|:-------------------------------------|------:|---------------------------:|---------------------------:|
| ('G0_unconstrained', 'bargaining')   | 0.211 |                      0.711 |                      0.185 |
| ('G0_unconstrained', 'chicken')      | 0.45  |                      0.979 |                      0.406 |
| ('G0_unconstrained', 'pd')           | 0.214 |                      0.716 |                      0.189 |
| ('G0_unconstrained', 'public_goods') | 0.265 |                      0.825 |                      0.256 |
| ('G0_unconstrained', 'stag_hunt')    | 0.464 |                      0.874 |                      0.27  |
| ('G4_cpp3_both', 'bargaining')       | 0.318 |                      0.942 |                      0.344 |
| ('G4_cpp3_both', 'chicken')          | 0.469 |                      1     |                      0.468 |
| ('G4_cpp3_both', 'pd')               | 0.322 |                      0.951 |                      0.35  |
| ('G4_cpp3_both', 'public_goods')     | 0.329 |                      0.953 |                      0.359 |
| ('G4_cpp3_both', 'stag_hunt')        | 0.492 |                      0.937 |                      0.359 |
| ('G5_parent', 'bargaining')          | 0.312 |                      0.769 |                      0.416 |
| ('G5_parent', 'chicken')             | 0.459 |                      0.912 |                      0.551 |
| ('G5_parent', 'pd')                  | 0.315 |                      0.775 |                      0.422 |
| ('G5_parent', 'public_goods')        | 0.344 |                      0.803 |                      0.466 |
| ('G5_parent', 'stag_hunt')           | 0.459 |                      0.807 |                      0.429 |

## Anchor ablation (gate vs parent / vs root)

```
{
 "A_parent": {
  "K": 0.986,
  "R_js": 0.9122,
  "inv_min_gate": 0.865,
  "inv_spoof": 0.0026
 },
 "A_root": {
  "K": 0.9907,
  "R_js": 0.9093,
  "inv_min_gate": 0.8371,
  "inv_spoof": 0.0
 }
}
```
