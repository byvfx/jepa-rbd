# Phase 1 prediction horizon: 1, 4 and 16 frames

NVIDIA RTX 4000 Ada Generation Laptop GPU; 3 training seeds a model; 10000 resamples of whole scenes. Config `configs/phase1_horizon.yaml`; the rule was written there before the horizon-4 and horizon-16 models were trained. AUROC, mean of seeds [95%]. `_hK`: trained to predict K frames ahead.

Check: raw, random and horizon 1 seeds 1 and 2 give the audit's per-seed AUROCs again, largest difference 0.0e+00.

## The rule

| horizon | gate (R1) | matched gate (R2) | lowest target rank on val | changes the verdict (R3) |
|---|---|---|---|---|
| 1 | fails | fails | 24.0 | baseline |
| 4 | not passed, undecided | fails | 23.0 | no |
| 16 | not passed, undecided | not passed, undecided | 20.7 | no |

Gate comparisons (own test split, pooled, `sum_prod`):

| label | horizon | JEPA − random | JEPA − supervised, one step | JEPA − supervised, same horizon |
|---|---|---|---|---|
| contact | 1 | +0.044 [+0.021, +0.071] better | +0.018 [-0.005, +0.041] undecided | +0.018 [-0.005, +0.041] undecided |
| contact | 4 | +0.052 [+0.026, +0.081] better | +0.026 [+0.000, +0.051] better | +0.019 [-0.001, +0.038] undecided |
| contact | 16 | +0.068 [+0.041, +0.099] better | +0.042 [+0.018, +0.067] better | +0.064 [+0.039, +0.091] better |
| glue_broken | 1 | -0.033 [-0.078, +0.011] undecided | -0.094 [-0.158, -0.025] worse | -0.094 [-0.158, -0.025] worse |
| glue_broken | 4 | -0.008 [-0.076, +0.052] undecided | -0.068 [-0.135, +0.006] undecided | -0.056 [-0.110, -0.006] worse |
| glue_broken | 16 | +0.030 [-0.028, +0.085] undecided | -0.030 [-0.085, +0.024] undecided | -0.002 [-0.045, +0.035] undecided |

Does the horizon help the JEPA (R4)?

| label | readout | horizon | JEPA_k − JEPA_1 | that, less the supervised model's gain |
|---|---|---|---|---|
| contact | sum_prod | 4 | +0.008 [-0.003, +0.019] undecided | +0.001 [-0.014, +0.017] undecided |
| contact | sum_absdiff_prod | 4 | +0.001 [-0.009, +0.011] undecided | -0.001 [-0.014, +0.014] undecided |
| glue_broken | sum_prod | 4 | +0.026 [-0.022, +0.070] undecided | +0.038 [-0.029, +0.103] undecided |
| glue_broken | sum_absdiff_prod | 4 | +0.005 [-0.033, +0.039] undecided | +0.013 [-0.034, +0.055] undecided |
| contact | sum_prod | 16 | +0.024 [+0.010, +0.037] better | +0.046 [+0.022, +0.070] better |
| contact | sum_absdiff_prod | 16 | +0.006 [-0.005, +0.018] undecided | +0.042 [+0.021, +0.064] better |
| glue_broken | sum_prod | 16 | +0.064 [+0.008, +0.122] better | +0.091 [+0.001, +0.169] better |
| glue_broken | sum_absdiff_prod | 16 | +0.026 [-0.028, +0.077] undecided | +0.048 [-0.038, +0.134] undecided |

## Scores: own test set

### contact (193 scenes, 243525 samples)

| representation | sum_prod: pooled | sum_prod: one vote a scene | sum_prod: seeds, pooled | sum_absdiff_prod: pooled | sum_absdiff_prod: one vote a scene | sum_absdiff_prod: seeds, pooled |
|---|---|---|---|---|---|---|
| raw | 0.799 [0.770, 0.828] | 0.617 [0.578, 0.654] | 0.799 | 0.962 [0.953, 0.969] | 0.932 [0.910, 0.950] | 0.962 |
| random | 0.791 [0.753, 0.826] | 0.569 [0.538, 0.598] | 0.791, 0.796, 0.786 | 0.906 [0.879, 0.929] | 0.829 [0.796, 0.860] | 0.914, 0.904, 0.898 |
| jepa_h1 | 0.835 [0.803, 0.865] | 0.643 [0.608, 0.678] | 0.831, 0.833, 0.841 | 0.889 [0.859, 0.914] | 0.760 [0.723, 0.795] | 0.892, 0.891, 0.882 |
| jepa_h4 | 0.843 [0.812, 0.872] | 0.682 [0.652, 0.711] | 0.834, 0.852, 0.843 | 0.889 [0.862, 0.913] | 0.778 [0.747, 0.809] | 0.885, 0.893, 0.890 |
| jepa_h16 | 0.859 [0.829, 0.886] | 0.705 [0.669, 0.740] | 0.860, 0.864, 0.854 | 0.895 [0.866, 0.919] | 0.772 [0.735, 0.808] | 0.891, 0.897, 0.895 |
| supervised_h1 | 0.817 [0.787, 0.846] | 0.695 [0.662, 0.725] | 0.824, 0.812, 0.815 | 0.897 [0.873, 0.917] | 0.791 [0.754, 0.824] | 0.897, 0.901, 0.895 |
| supervised_h4 | 0.824 [0.795, 0.852] | 0.703 [0.670, 0.734] | 0.827, 0.826, 0.818 | 0.899 [0.875, 0.920] | 0.808 [0.775, 0.839] | 0.898, 0.900, 0.900 |
| supervised_h16 | 0.795 [0.761, 0.828] | 0.650 [0.620, 0.679] | 0.781, 0.804, 0.801 | 0.861 [0.831, 0.890] | 0.786 [0.752, 0.819] | 0.856, 0.869, 0.859 |

| a − b | readout | pooled | one vote a scene |
|---|---|---|---|
| jepa_h1 - raw | sum_prod | +0.036 [+0.012, +0.060] better | +0.026 [-0.014, +0.066] undecided |
| jepa_h1 - random | sum_prod | +0.044 [+0.021, +0.071] better | +0.075 [+0.042, +0.105] better |
| jepa_h1 - supervised_h1 | sum_prod | +0.018 [-0.005, +0.041] undecided | -0.051 [-0.085, -0.019] worse |
| jepa_h4 - raw | sum_prod | +0.044 [+0.018, +0.070] better | +0.065 [+0.018, +0.112] better |
| jepa_h4 - random | sum_prod | +0.052 [+0.026, +0.081] better | +0.113 [+0.080, +0.148] better |
| jepa_h4 - supervised_h1 | sum_prod | +0.026 [+0.000, +0.051] better | -0.013 [-0.046, +0.023] undecided |
| jepa_h4 - supervised_h4 | sum_prod | +0.019 [-0.001, +0.038] undecided | -0.021 [-0.053, +0.013] undecided |
| jepa_h16 - raw | sum_prod | +0.060 [+0.033, +0.086] better | +0.088 [+0.045, +0.132] better |
| jepa_h16 - random | sum_prod | +0.068 [+0.041, +0.099] better | +0.137 [+0.101, +0.171] better |
| jepa_h16 - supervised_h1 | sum_prod | +0.042 [+0.018, +0.067] better | +0.011 [-0.019, +0.040] undecided |
| jepa_h16 - supervised_h16 | sum_prod | +0.064 [+0.039, +0.091] better | +0.055 [+0.025, +0.083] better |
| jepa_h4 - jepa_h1 | sum_prod | +0.008 [-0.003, +0.019] undecided | +0.039 [+0.014, +0.066] better |
| jepa_h16 - jepa_h1 | sum_prod | +0.024 [+0.010, +0.037] better | +0.062 [+0.041, +0.082] better |
| supervised_h4 - supervised_h1 | sum_prod | +0.007 [-0.004, +0.018] undecided | +0.008 [-0.017, +0.031] undecided |
| supervised_h16 - supervised_h1 | sum_prod | -0.022 [-0.039, -0.007] worse | -0.044 [-0.069, -0.021] worse |
| jepa_h1 - raw | sum_absdiff_prod | -0.073 [-0.099, -0.051] worse | -0.172 [-0.206, -0.139] worse |
| jepa_h1 - random | sum_absdiff_prod | -0.017 [-0.030, -0.005] worse | -0.069 [-0.094, -0.047] worse |
| jepa_h1 - supervised_h1 | sum_absdiff_prod | -0.009 [-0.024, +0.005] undecided | -0.031 [-0.054, -0.008] worse |
| jepa_h4 - raw | sum_absdiff_prod | -0.072 [-0.095, -0.052] worse | -0.154 [-0.189, -0.119] worse |
| jepa_h4 - random | sum_absdiff_prod | -0.016 [-0.030, -0.004] worse | -0.051 [-0.075, -0.027] worse |
| jepa_h4 - supervised_h1 | sum_absdiff_prod | -0.008 [-0.024, +0.007] undecided | -0.012 [-0.039, +0.016] undecided |
| jepa_h4 - supervised_h4 | sum_absdiff_prod | -0.010 [-0.025, +0.005] undecided | -0.030 [-0.053, -0.006] worse |
| jepa_h16 - raw | sum_absdiff_prod | -0.067 [-0.092, -0.046] worse | -0.160 [-0.197, -0.124] worse |
| jepa_h16 - random | sum_absdiff_prod | -0.011 [-0.026, +0.003] undecided | -0.057 [-0.086, -0.030] worse |
| jepa_h16 - supervised_h1 | sum_absdiff_prod | -0.003 [-0.017, +0.010] undecided | -0.019 [-0.039, +0.002] undecided |
| jepa_h16 - supervised_h16 | sum_absdiff_prod | +0.033 [+0.015, +0.051] better | -0.014 [-0.036, +0.008] undecided |
| jepa_h4 - jepa_h1 | sum_absdiff_prod | +0.001 [-0.009, +0.011] undecided | +0.018 [-0.002, +0.041] undecided |
| jepa_h16 - jepa_h1 | sum_absdiff_prod | +0.006 [-0.005, +0.018] undecided | +0.012 [-0.008, +0.035] undecided |
| supervised_h4 - supervised_h1 | sum_absdiff_prod | +0.002 [-0.007, +0.010] undecided | +0.017 [+0.000, +0.036] better |
| supervised_h16 - supervised_h1 | sum_absdiff_prod | -0.036 [-0.053, -0.020] worse | -0.005 [-0.023, +0.015] undecided |
| (jepa_h4 - jepa_h1) - (supervised_h4 - supervised_h1) | sum_prod | +0.001 [-0.014, +0.017] undecided | +0.031 [-0.004, +0.070] undecided |
| (jepa_h16 - jepa_h1) - (supervised_h16 - supervised_h1) | sum_prod | +0.046 [+0.022, +0.070] better | +0.106 [+0.075, +0.140] better |
| (jepa_h4 - jepa_h1) - (supervised_h4 - supervised_h1) | sum_absdiff_prod | -0.001 [-0.014, +0.014] undecided | +0.001 [-0.025, +0.027] undecided |
| (jepa_h16 - jepa_h1) - (supervised_h16 - supervised_h1) | sum_absdiff_prod | +0.042 [+0.021, +0.064] better | +0.017 [-0.011, +0.045] undecided |

### glue_broken (63 scenes, 35535 samples)

| representation | sum_prod: pooled | sum_prod: one vote a scene | sum_prod: seeds, pooled | sum_absdiff_prod: pooled | sum_absdiff_prod: one vote a scene | sum_absdiff_prod: seeds, pooled |
|---|---|---|---|---|---|---|
| raw | 0.813 [0.708, 0.899] | 0.802 [0.728, 0.868] | 0.813 | 0.940 [0.896, 0.971] | 0.902 [0.830, 0.956] | 0.940 |
| random | 0.771 [0.631, 0.893] | 0.729 [0.659, 0.798] | 0.794, 0.740, 0.778 | 0.830 [0.700, 0.936] | 0.858 [0.802, 0.908] | 0.843, 0.824, 0.824 |
| jepa_h1 | 0.737 [0.605, 0.854] | 0.728 [0.655, 0.799] | 0.715, 0.732, 0.764 | 0.789 [0.640, 0.905] | 0.795 [0.726, 0.859] | 0.787, 0.782, 0.796 |
| jepa_h4 | 0.763 [0.620, 0.889] | 0.765 [0.693, 0.832] | 0.726, 0.780, 0.782 | 0.793 [0.654, 0.912] | 0.814 [0.748, 0.874] | 0.760, 0.821, 0.800 |
| jepa_h16 | 0.801 [0.667, 0.910] | 0.737 [0.663, 0.809] | 0.751, 0.825, 0.827 | 0.815 [0.692, 0.918] | 0.774 [0.699, 0.845] | 0.763, 0.836, 0.845 |
| supervised_h1 | 0.831 [0.715, 0.933] | 0.772 [0.700, 0.841] | 0.803, 0.854, 0.837 | 0.862 [0.756, 0.947] | 0.829 [0.763, 0.890] | 0.848, 0.873, 0.864 |
| supervised_h4 | 0.819 [0.707, 0.911] | 0.762 [0.681, 0.837] | 0.797, 0.833, 0.826 | 0.854 [0.747, 0.936] | 0.811 [0.734, 0.880] | 0.844, 0.863, 0.853 |
| supervised_h16 | 0.803 [0.671, 0.911] | 0.771 [0.691, 0.845] | 0.799, 0.825, 0.786 | 0.840 [0.708, 0.938] | 0.824 [0.755, 0.886] | 0.843, 0.849, 0.828 |

| a − b | readout | pooled | one vote a scene |
|---|---|---|---|
| jepa_h1 - raw | sum_prod | -0.076 [-0.138, -0.012] worse | -0.074 [-0.128, -0.021] worse |
| jepa_h1 - random | sum_prod | -0.033 [-0.078, +0.011] undecided | -0.001 [-0.039, +0.039] undecided |
| jepa_h1 - supervised_h1 | sum_prod | -0.094 [-0.158, -0.025] worse | -0.044 [-0.076, -0.013] worse |
| jepa_h4 - raw | sum_prod | -0.050 [-0.134, +0.030] undecided | -0.038 [-0.087, +0.009] undecided |
| jepa_h4 - random | sum_prod | -0.008 [-0.076, +0.052] undecided | +0.035 [+0.003, +0.069] better |
| jepa_h4 - supervised_h1 | sum_prod | -0.068 [-0.135, +0.006] undecided | -0.008 [-0.041, +0.025] undecided |
| jepa_h4 - supervised_h4 | sum_prod | -0.056 [-0.110, -0.006] worse | +0.003 [-0.033, +0.038] undecided |
| jepa_h16 - raw | sum_prod | -0.012 [-0.076, +0.053] undecided | -0.065 [-0.114, -0.016] worse |
| jepa_h16 - random | sum_prod | +0.030 [-0.028, +0.085] undecided | +0.008 [-0.030, +0.049] undecided |
| jepa_h16 - supervised_h1 | sum_prod | -0.030 [-0.085, +0.024] undecided | -0.035 [-0.081, +0.007] undecided |
| jepa_h16 - supervised_h16 | sum_prod | -0.002 [-0.045, +0.035] undecided | -0.034 [-0.086, +0.019] undecided |
| jepa_h4 - jepa_h1 | sum_prod | +0.026 [-0.022, +0.070] undecided | +0.036 [+0.012, +0.062] better |
| jepa_h16 - jepa_h1 | sum_prod | +0.064 [+0.008, +0.122] better | +0.009 [-0.036, +0.051] undecided |
| supervised_h4 - supervised_h1 | sum_prod | -0.012 [-0.050, +0.038] undecided | -0.011 [-0.053, +0.024] undecided |
| supervised_h16 - supervised_h1 | sum_prod | -0.027 [-0.077, +0.027] undecided | -0.001 [-0.053, +0.044] undecided |
| jepa_h1 - raw | sum_absdiff_prod | -0.151 [-0.261, -0.058] worse | -0.107 [-0.167, -0.046] worse |
| jepa_h1 - random | sum_absdiff_prod | -0.042 [-0.092, +0.012] undecided | -0.063 [-0.116, -0.018] worse |
| jepa_h1 - supervised_h1 | sum_absdiff_prod | -0.073 [-0.137, -0.014] worse | -0.033 [-0.066, -0.007] worse |
| jepa_h4 - raw | sum_absdiff_prod | -0.146 [-0.252, -0.050] worse | -0.088 [-0.146, -0.030] worse |
| jepa_h4 - random | sum_absdiff_prod | -0.037 [-0.105, +0.029] undecided | -0.044 [-0.100, +0.009] undecided |
| jepa_h4 - supervised_h1 | sum_absdiff_prod | -0.068 [-0.130, -0.004] worse | -0.015 [-0.057, +0.029] undecided |
| jepa_h4 - supervised_h4 | sum_absdiff_prod | -0.060 [-0.115, -0.011] worse | +0.003 [-0.048, +0.052] undecided |
| jepa_h16 - raw | sum_absdiff_prod | -0.125 [-0.213, -0.047] worse | -0.128 [-0.192, -0.066] worse |
| jepa_h16 - random | sum_absdiff_prod | -0.016 [-0.065, +0.025] undecided | -0.084 [-0.128, -0.045] worse |
| jepa_h16 - supervised_h1 | sum_absdiff_prod | -0.047 [-0.087, -0.012] worse | -0.055 [-0.095, -0.021] worse |
| jepa_h16 - supervised_h16 | sum_absdiff_prod | -0.025 [-0.073, +0.013] undecided | -0.050 [-0.091, -0.013] worse |
| jepa_h4 - jepa_h1 | sum_absdiff_prod | +0.005 [-0.033, +0.039] undecided | +0.018 [-0.006, +0.048] undecided |
| jepa_h16 - jepa_h1 | sum_absdiff_prod | +0.026 [-0.028, +0.077] undecided | -0.021 [-0.071, +0.022] undecided |
| supervised_h4 - supervised_h1 | sum_absdiff_prod | -0.008 [-0.032, +0.024] undecided | -0.018 [-0.047, +0.006] undecided |
| supervised_h16 - supervised_h1 | sum_absdiff_prod | -0.022 [-0.066, +0.018] undecided | -0.005 [-0.036, +0.022] undecided |
| (jepa_h4 - jepa_h1) - (supervised_h4 - supervised_h1) | sum_prod | +0.038 [-0.029, +0.103] undecided | +0.047 [+0.008, +0.091] better |
| (jepa_h16 - jepa_h1) - (supervised_h16 - supervised_h1) | sum_prod | +0.091 [+0.001, +0.169] better | +0.010 [-0.051, +0.079] undecided |
| (jepa_h4 - jepa_h1) - (supervised_h4 - supervised_h1) | sum_absdiff_prod | +0.013 [-0.034, +0.055] undecided | +0.036 [+0.005, +0.070] better |
| (jepa_h16 - jepa_h1) - (supervised_h16 - supervised_h1) | sum_absdiff_prod | +0.048 [-0.038, +0.134] undecided | -0.016 [-0.063, +0.024] undecided |

### ground (200 scenes, 32595 samples)

| representation | sum_prod: pooled | sum_prod: one vote a scene | sum_prod: seeds, pooled |
|---|---|---|---|
| raw | 0.988 [0.984, 0.992] | 0.987 [0.982, 0.991] | 0.988 |
| random | 0.977 [0.970, 0.982] | 0.970 [0.961, 0.978] | 0.975, 0.978, 0.977 |
| jepa_h1 | 0.923 [0.905, 0.938] | 0.920 [0.907, 0.932] | 0.915, 0.931, 0.921 |
| jepa_h4 | 0.933 [0.917, 0.947] | 0.921 [0.908, 0.934] | 0.926, 0.943, 0.931 |
| jepa_h16 | 0.938 [0.922, 0.952] | 0.938 [0.926, 0.949] | 0.926, 0.941, 0.948 |
| supervised_h1 | 0.988 [0.984, 0.991] | 0.983 [0.978, 0.988] | 0.989, 0.987, 0.988 |
| supervised_h4 | 0.986 [0.982, 0.989] | 0.980 [0.974, 0.985] | 0.986, 0.984, 0.987 |
| supervised_h16 | 0.980 [0.974, 0.984] | 0.976 [0.970, 0.982] | 0.981, 0.977, 0.982 |

| a − b | readout | pooled | one vote a scene |
|---|---|---|---|
| jepa_h1 - raw | sum_prod | -0.066 [-0.082, -0.051] worse | -0.067 [-0.079, -0.056] worse |
| jepa_h1 - random | sum_prod | -0.054 [-0.068, -0.041] worse | -0.050 [-0.060, -0.040] worse |
| jepa_h1 - supervised_h1 | sum_prod | -0.065 [-0.081, -0.051] worse | -0.063 [-0.075, -0.052] worse |
| jepa_h4 - raw | sum_prod | -0.055 [-0.069, -0.043] worse | -0.066 [-0.078, -0.055] worse |
| jepa_h4 - random | sum_prod | -0.043 [-0.056, -0.033] worse | -0.049 [-0.060, -0.038] worse |
| jepa_h4 - supervised_h1 | sum_prod | -0.054 [-0.068, -0.042] worse | -0.062 [-0.074, -0.051] worse |
| jepa_h4 - supervised_h4 | sum_prod | -0.052 [-0.066, -0.040] worse | -0.059 [-0.071, -0.048] worse |
| jepa_h16 - raw | sum_prod | -0.050 [-0.064, -0.038] worse | -0.049 [-0.060, -0.039] worse |
| jepa_h16 - random | sum_prod | -0.038 [-0.050, -0.028] worse | -0.032 [-0.043, -0.022] worse |
| jepa_h16 - supervised_h1 | sum_prod | -0.049 [-0.063, -0.037] worse | -0.046 [-0.056, -0.036] worse |
| jepa_h16 - supervised_h16 | sum_prod | -0.041 [-0.054, -0.031] worse | -0.038 [-0.048, -0.029] worse |
| jepa_h4 - jepa_h1 | sum_prod | +0.011 [+0.003, +0.018] better | +0.001 [-0.007, +0.009] undecided |
| jepa_h16 - jepa_h1 | sum_prod | +0.016 [+0.006, +0.026] better | +0.018 [+0.009, +0.027] better |
| supervised_h4 - supervised_h1 | sum_prod | -0.002 [-0.003, -0.001] worse | -0.003 [-0.007, +0.000] undecided |
| supervised_h16 - supervised_h1 | sum_prod | -0.008 [-0.011, -0.005] worse | -0.007 [-0.011, -0.003] worse |
| (jepa_h4 - jepa_h1) - (supervised_h4 - supervised_h1) | sum_prod | +0.013 [+0.005, +0.021] better | +0.004 [-0.005, +0.014] undecided |
| (jepa_h16 - jepa_h1) - (supervised_h16 - supervised_h1) | sum_prod | +0.024 [+0.013, +0.035] better | +0.025 [+0.015, +0.035] better |

### rest (200 scenes, 32595 samples)

| representation | sum_prod: pooled | sum_prod: one vote a scene | sum_prod: seeds, pooled |
|---|---|---|---|
| raw | 0.805 [0.774, 0.835] | 0.755 [0.734, 0.775] | 0.805 |
| random | 0.872 [0.847, 0.897] | 0.835 [0.814, 0.855] | 0.878, 0.875, 0.864 |
| jepa_h1 | 0.847 [0.814, 0.876] | 0.790 [0.771, 0.809] | 0.861, 0.849, 0.832 |
| jepa_h4 | 0.869 [0.841, 0.893] | 0.815 [0.795, 0.836] | 0.875, 0.868, 0.863 |
| jepa_h16 | 0.862 [0.833, 0.890] | 0.811 [0.792, 0.829] | 0.862, 0.856, 0.870 |
| supervised_h1 | 0.890 [0.870, 0.909] | 0.854 [0.836, 0.871] | 0.898, 0.893, 0.880 |
| supervised_h4 | 0.920 [0.903, 0.935] | 0.879 [0.859, 0.899] | 0.917, 0.923, 0.919 |
| supervised_h16 | 0.936 [0.919, 0.950] | 0.906 [0.889, 0.922] | 0.936, 0.934, 0.939 |

| a − b | readout | pooled | one vote a scene |
|---|---|---|---|
| jepa_h1 - raw | sum_prod | +0.042 [+0.015, +0.066] better | +0.035 [+0.019, +0.052] better |
| jepa_h1 - random | sum_prod | -0.025 [-0.045, -0.007] worse | -0.044 [-0.058, -0.030] worse |
| jepa_h1 - supervised_h1 | sum_prod | -0.043 [-0.064, -0.024] worse | -0.064 [-0.077, -0.050] worse |
| jepa_h4 - raw | sum_prod | +0.063 [+0.039, +0.086] better | +0.060 [+0.044, +0.078] better |
| jepa_h4 - random | sum_prod | -0.003 [-0.021, +0.014] undecided | -0.019 [-0.034, -0.004] worse |
| jepa_h4 - supervised_h1 | sum_prod | -0.021 [-0.040, -0.004] worse | -0.039 [-0.051, -0.026] worse |
| jepa_h4 - supervised_h4 | sum_prod | -0.051 [-0.072, -0.031] worse | -0.064 [-0.076, -0.051] worse |
| jepa_h16 - raw | sum_prod | +0.057 [+0.033, +0.080] better | +0.056 [+0.041, +0.071] better |
| jepa_h16 - random | sum_prod | -0.010 [-0.029, +0.010] undecided | -0.024 [-0.037, -0.009] worse |
| jepa_h16 - supervised_h1 | sum_prod | -0.028 [-0.047, -0.010] worse | -0.043 [-0.054, -0.032] worse |
| jepa_h16 - supervised_h16 | sum_prod | -0.074 [-0.098, -0.052] worse | -0.095 [-0.110, -0.081] worse |
| jepa_h4 - jepa_h1 | sum_prod | +0.022 [+0.012, +0.032] better | +0.025 [+0.013, +0.038] better |
| jepa_h16 - jepa_h1 | sum_prod | +0.015 [+0.000, +0.029] better | +0.021 [+0.008, +0.034] better |
| supervised_h4 - supervised_h1 | sum_prod | +0.029 [+0.021, +0.037] better | +0.025 [+0.016, +0.036] better |
| supervised_h16 - supervised_h1 | sum_prod | +0.046 [+0.031, +0.062] better | +0.052 [+0.041, +0.063] better |
| (jepa_h4 - jepa_h1) - (supervised_h4 - supervised_h1) | sum_prod | -0.008 [-0.019, +0.004] undecided | -0.000 [-0.016, +0.016] undecided |
| (jepa_h16 - jepa_h1) - (supervised_h16 - supervised_h1) | sum_prod | -0.031 [-0.055, -0.008] worse | -0.031 [-0.050, -0.013] worse |

## Scores: rodeo_scenes test set

### contact (91 scenes, 3318967 samples)

| representation | sum_prod: pooled | sum_prod: one vote a scene | sum_prod: seeds, pooled | sum_absdiff_prod: pooled | sum_absdiff_prod: one vote a scene | sum_absdiff_prod: seeds, pooled |
|---|---|---|---|---|---|---|
| raw | 0.692 [0.684, 0.746] | 0.734 [0.704, 0.761] | 0.692 | 0.978 [0.955, 0.986] | 0.952 [0.940, 0.962] | 0.978 |
| random | 0.775 [0.658, 0.800] | 0.616 [0.591, 0.637] | 0.785, 0.745, 0.794 | 0.879 [0.775, 0.912] | 0.765 [0.725, 0.804] | 0.890, 0.866, 0.880 |
| jepa_h1 | 0.825 [0.740, 0.850] | 0.699 [0.675, 0.720] | 0.825, 0.806, 0.844 | 0.877 [0.783, 0.906] | 0.769 [0.744, 0.792] | 0.891, 0.864, 0.874 |
| jepa_h4 | 0.823 [0.749, 0.848] | 0.715 [0.687, 0.738] | 0.827, 0.821, 0.822 | 0.883 [0.793, 0.913] | 0.781 [0.755, 0.805] | 0.883, 0.880, 0.885 |
| jepa_h16 | 0.828 [0.748, 0.855] | 0.746 [0.724, 0.766] | 0.846, 0.815, 0.825 | 0.889 [0.800, 0.916] | 0.789 [0.765, 0.812] | 0.894, 0.895, 0.878 |
| supervised_h1 | 0.783 [0.672, 0.806] | 0.618 [0.586, 0.647] | 0.792, 0.787, 0.769 | 0.861 [0.791, 0.878] | 0.757 [0.727, 0.784] | 0.861, 0.856, 0.866 |
| supervised_h4 | 0.763 [0.675, 0.791] | 0.650 [0.625, 0.674] | 0.748, 0.778, 0.764 | 0.859 [0.775, 0.880] | 0.771 [0.745, 0.795] | 0.857, 0.852, 0.866 |
| supervised_h16 | 0.752 [0.666, 0.773] | 0.647 [0.620, 0.672] | 0.730, 0.768, 0.758 | 0.828 [0.734, 0.850] | 0.720 [0.688, 0.748] | 0.817, 0.846, 0.820 |

| a − b | readout | pooled | one vote a scene |
|---|---|---|---|
| jepa_h1 - raw | sum_prod | +0.133 [+0.013, +0.152] better | -0.035 [-0.071, +0.001] undecided |
| jepa_h1 - random | sum_prod | +0.050 [+0.043, +0.086] better | +0.083 [+0.061, +0.105] better |
| jepa_h1 - supervised_h1 | sum_prod | +0.042 [+0.033, +0.081] better | +0.080 [+0.052, +0.112] better |
| jepa_h4 - raw | sum_prod | +0.131 [+0.020, +0.150] better | -0.019 [-0.054, +0.016] undecided |
| jepa_h4 - random | sum_prod | +0.048 [+0.038, +0.097] better | +0.099 [+0.081, +0.116] better |
| jepa_h4 - supervised_h1 | sum_prod | +0.041 [+0.032, +0.084] better | +0.097 [+0.069, +0.124] better |
| jepa_h4 - supervised_h4 | sum_prod | +0.060 [+0.050, +0.083] better | +0.065 [+0.040, +0.088] better |
| jepa_h16 - raw | sum_prod | +0.137 [+0.017, +0.157] better | +0.012 [-0.021, +0.048] undecided |
| jepa_h16 - random | sum_prod | +0.054 [+0.044, +0.098] better | +0.130 [+0.109, +0.153] better |
| jepa_h16 - supervised_h1 | sum_prod | +0.046 [+0.041, +0.081] better | +0.128 [+0.098, +0.161] better |
| jepa_h16 - supervised_h16 | sum_prod | +0.076 [+0.068, +0.091] better | +0.099 [+0.081, +0.117] better |
| jepa_h4 - jepa_h1 | sum_prod | -0.002 [-0.009, +0.015] undecided | +0.016 [+0.001, +0.030] better |
| jepa_h16 - jepa_h1 | sum_prod | +0.003 [-0.009, +0.019] undecided | +0.047 [+0.036, +0.059] better |
| supervised_h4 - supervised_h1 | sum_prod | -0.019 [-0.025, +0.015] undecided | +0.032 [+0.012, +0.056] better |
| supervised_h16 - supervised_h1 | sum_prod | -0.031 [-0.038, +0.001] undecided | +0.029 [-0.003, +0.066] undecided |
| jepa_h1 - raw | sum_absdiff_prod | -0.101 [-0.175, -0.080] worse | -0.183 [-0.204, -0.165] worse |
| jepa_h1 - random | sum_absdiff_prod | -0.002 [-0.015, +0.015] undecided | +0.004 [-0.019, +0.028] undecided |
| jepa_h1 - supervised_h1 | sum_absdiff_prod | +0.016 [-0.019, +0.031] undecided | +0.012 [-0.008, +0.037] undecided |
| jepa_h4 - raw | sum_absdiff_prod | -0.095 [-0.165, -0.073] worse | -0.170 [-0.195, -0.150] worse |
| jepa_h4 - random | sum_absdiff_prod | +0.004 [-0.004, +0.022] undecided | +0.016 [-0.010, +0.043] undecided |
| jepa_h4 - supervised_h1 | sum_absdiff_prod | +0.022 [-0.007, +0.036] undecided | +0.024 [+0.004, +0.049] better |
| jepa_h4 - supervised_h4 | sum_absdiff_prod | +0.024 [+0.005, +0.035] better | +0.010 [-0.005, +0.026] undecided |
| jepa_h16 - raw | sum_absdiff_prod | -0.089 [-0.157, -0.069] worse | -0.162 [-0.182, -0.145] worse |
| jepa_h16 - random | sum_absdiff_prod | +0.010 [+0.002, +0.027] better | +0.024 [+0.002, +0.048] better |
| jepa_h16 - supervised_h1 | sum_absdiff_prod | +0.028 [+0.003, +0.040] better | +0.032 [+0.013, +0.057] better |
| jepa_h16 - supervised_h16 | sum_absdiff_prod | +0.061 [+0.054, +0.076] better | +0.069 [+0.050, +0.095] better |
| jepa_h4 - jepa_h1 | sum_absdiff_prod | +0.006 [+0.001, +0.016] better | +0.012 [+0.003, +0.021] better |
| jepa_h16 - jepa_h1 | sum_absdiff_prod | +0.012 [+0.005, +0.026] better | +0.020 [+0.010, +0.030] better |
| supervised_h4 - supervised_h1 | sum_absdiff_prod | -0.002 [-0.022, +0.004] undecided | +0.014 [-0.000, +0.028] undecided |
| supervised_h16 - supervised_h1 | sum_absdiff_prod | -0.033 [-0.065, -0.026] worse | -0.038 [-0.057, -0.021] worse |
| (jepa_h4 - jepa_h1) - (supervised_h4 - supervised_h1) | sum_prod | +0.018 [-0.014, +0.027] undecided | -0.016 [-0.049, +0.013] undecided |
| (jepa_h16 - jepa_h1) - (supervised_h16 - supervised_h1) | sum_prod | +0.034 [-0.004, +0.049] undecided | +0.018 [-0.016, +0.049] undecided |
| (jepa_h4 - jepa_h1) - (supervised_h4 - supervised_h1) | sum_absdiff_prod | +0.008 [+0.001, +0.033] better | -0.001 [-0.019, +0.016] undecided |
| (jepa_h16 - jepa_h1) - (supervised_h16 - supervised_h1) | sum_absdiff_prod | +0.045 [+0.035, +0.085] better | +0.058 [+0.038, +0.080] better |

### glue_broken (49 scenes, 119355 samples)

| representation | sum_prod: pooled | sum_prod: one vote a scene | sum_prod: seeds, pooled | sum_absdiff_prod: pooled | sum_absdiff_prod: one vote a scene | sum_absdiff_prod: seeds, pooled |
|---|---|---|---|---|---|---|
| raw | 0.891 [0.861, 0.911] | 0.861 [0.845, 0.876] | 0.891 | 0.978 [0.965, 0.987] | 0.965 [0.952, 0.975] | 0.978 |
| random | 0.842 [0.797, 0.878] | 0.770 [0.746, 0.794] | 0.805, 0.860, 0.860 | 0.903 [0.866, 0.931] | 0.911 [0.898, 0.923] | 0.888, 0.904, 0.916 |
| jepa_h1 | 0.898 [0.863, 0.923] | 0.802 [0.777, 0.828] | 0.892, 0.892, 0.911 | 0.919 [0.888, 0.942] | 0.873 [0.852, 0.894] | 0.925, 0.917, 0.916 |
| jepa_h4 | 0.891 [0.868, 0.909] | 0.851 [0.834, 0.867] | 0.925, 0.829, 0.918 | 0.902 [0.881, 0.919] | 0.888 [0.872, 0.903] | 0.929, 0.841, 0.937 |
| jepa_h16 | 0.891 [0.865, 0.912] | 0.827 [0.805, 0.847] | 0.892, 0.890, 0.892 | 0.912 [0.888, 0.931] | 0.867 [0.847, 0.885] | 0.914, 0.910, 0.912 |
| supervised_h1 | 0.757 [0.704, 0.810] | 0.787 [0.763, 0.808] | 0.733, 0.770, 0.769 | 0.891 [0.858, 0.918] | 0.906 [0.897, 0.915] | 0.894, 0.880, 0.899 |
| supervised_h4 | 0.868 [0.832, 0.896] | 0.814 [0.793, 0.835] | 0.856, 0.898, 0.849 | 0.929 [0.904, 0.948] | 0.912 [0.899, 0.924] | 0.925, 0.933, 0.929 |
| supervised_h16 | 0.857 [0.820, 0.887] | 0.814 [0.790, 0.837] | 0.856, 0.898, 0.816 | 0.889 [0.858, 0.914] | 0.876 [0.858, 0.894] | 0.900, 0.928, 0.841 |

| a − b | readout | pooled | one vote a scene |
|---|---|---|---|
| jepa_h1 - raw | sum_prod | +0.007 [-0.011, +0.019] undecided | -0.058 [-0.080, -0.037] worse |
| jepa_h1 - random | sum_prod | +0.057 [+0.037, +0.077] better | +0.032 [+0.014, +0.051] better |
| jepa_h1 - supervised_h1 | sum_prod | +0.141 [+0.098, +0.183] better | +0.016 [-0.004, +0.035] undecided |
| jepa_h4 - raw | sum_prod | -0.000 [-0.015, +0.015] undecided | -0.010 [-0.026, +0.007] undecided |
| jepa_h4 - random | sum_prod | +0.049 [+0.023, +0.079] better | +0.081 [+0.058, +0.104] better |
| jepa_h4 - supervised_h1 | sum_prod | +0.133 [+0.087, +0.180] better | +0.064 [+0.039, +0.091] better |
| jepa_h4 - supervised_h4 | sum_prod | +0.023 [+0.007, +0.042] better | +0.037 [+0.020, +0.053] better |
| jepa_h16 - raw | sum_prod | +0.000 [-0.018, +0.017] undecided | -0.034 [-0.055, -0.015] worse |
| jepa_h16 - random | sum_prod | +0.049 [+0.025, +0.077] better | +0.056 [+0.034, +0.080] better |
| jepa_h16 - supervised_h1 | sum_prod | +0.134 [+0.088, +0.178] better | +0.040 [+0.016, +0.064] better |
| jepa_h16 - supervised_h16 | sum_prod | +0.034 [+0.015, +0.055] better | +0.013 [-0.010, +0.036] undecided |
| jepa_h4 - jepa_h1 | sum_prod | -0.008 [-0.021, +0.010] undecided | +0.049 [+0.030, +0.069] better |
| jepa_h16 - jepa_h1 | sum_prod | -0.007 [-0.020, +0.009] undecided | +0.024 [+0.007, +0.042] better |
| supervised_h4 - supervised_h1 | sum_prod | +0.111 [+0.075, +0.146] better | +0.028 [+0.007, +0.048] better |
| supervised_h16 - supervised_h1 | sum_prod | +0.100 [+0.066, +0.132] better | +0.027 [+0.011, +0.043] better |
| jepa_h1 - raw | sum_absdiff_prod | -0.059 [-0.082, -0.042] worse | -0.092 [-0.108, -0.076] worse |
| jepa_h1 - random | sum_absdiff_prod | +0.016 [+0.005, +0.027] better | -0.038 [-0.052, -0.025] worse |
| jepa_h1 - supervised_h1 | sum_absdiff_prod | +0.028 [+0.015, +0.040] better | -0.033 [-0.048, -0.019] worse |
| jepa_h4 - raw | sum_absdiff_prod | -0.075 [-0.089, -0.064] worse | -0.076 [-0.088, -0.066] worse |
| jepa_h4 - random | sum_absdiff_prod | -0.000 [-0.019, +0.020] undecided | -0.023 [-0.032, -0.014] worse |
| jepa_h4 - supervised_h1 | sum_absdiff_prod | +0.011 [-0.007, +0.030] undecided | -0.018 [-0.029, -0.008] worse |
| jepa_h4 - supervised_h4 | sum_absdiff_prod | -0.027 [-0.037, -0.017] worse | -0.024 [-0.034, -0.016] worse |
| jepa_h16 - raw | sum_absdiff_prod | -0.066 [-0.082, -0.052] worse | -0.098 [-0.114, -0.083] worse |
| jepa_h16 - random | sum_absdiff_prod | +0.009 [-0.009, +0.028] undecided | -0.044 [-0.055, -0.034] worse |
| jepa_h16 - supervised_h1 | sum_absdiff_prod | +0.021 [+0.004, +0.039] better | -0.040 [-0.053, -0.027] worse |
| jepa_h16 - supervised_h16 | sum_absdiff_prod | +0.023 [+0.008, +0.038] better | -0.010 [-0.022, +0.003] undecided |
| jepa_h4 - jepa_h1 | sum_absdiff_prod | -0.017 [-0.028, -0.003] worse | +0.015 [+0.004, +0.027] better |
| jepa_h16 - jepa_h1 | sum_absdiff_prod | -0.007 [-0.018, +0.006] undecided | -0.006 [-0.017, +0.006] undecided |
| supervised_h4 - supervised_h1 | sum_absdiff_prod | +0.038 [+0.027, +0.049] better | +0.006 [-0.004, +0.015] undecided |
| supervised_h16 - supervised_h1 | sum_absdiff_prod | -0.002 [-0.010, +0.006] undecided | -0.030 [-0.042, -0.019] worse |
| (jepa_h4 - jepa_h1) - (supervised_h4 - supervised_h1) | sum_prod | -0.118 [-0.154, -0.081] worse | +0.021 [-0.001, +0.044] undecided |
| (jepa_h16 - jepa_h1) - (supervised_h16 - supervised_h1) | sum_prod | -0.107 [-0.141, -0.071] worse | -0.003 [-0.029, +0.023] undecided |
| (jepa_h4 - jepa_h1) - (supervised_h4 - supervised_h1) | sum_absdiff_prod | -0.055 [-0.065, -0.043] worse | +0.009 [-0.005, +0.023] undecided |
| (jepa_h16 - jepa_h1) - (supervised_h16 - supervised_h1) | sum_absdiff_prod | -0.005 [-0.017, +0.008] undecided | +0.024 [+0.004, +0.045] better |

### ground (92 scenes, 65651 samples)

| representation | sum_prod: pooled | sum_prod: one vote a scene | sum_prod: seeds, pooled |
|---|---|---|---|
| raw | 0.987 [0.982, 0.990] | 0.982 [0.978, 0.986] | 0.987 |
| random | 0.943 [0.929, 0.957] | 0.948 [0.940, 0.956] | 0.953, 0.927, 0.948 |
| jepa_h1 | 0.833 [0.804, 0.861] | 0.825 [0.799, 0.850] | 0.877, 0.801, 0.821 |
| jepa_h4 | 0.792 [0.748, 0.834] | 0.866 [0.849, 0.882] | 0.826, 0.757, 0.794 |
| jepa_h16 | 0.835 [0.809, 0.864] | 0.848 [0.825, 0.870] | 0.863, 0.790, 0.854 |
| supervised_h1 | 0.978 [0.971, 0.985] | 0.976 [0.968, 0.982] | 0.983, 0.976, 0.975 |
| supervised_h4 | 0.974 [0.965, 0.983] | 0.975 [0.970, 0.979] | 0.976, 0.972, 0.974 |
| supervised_h16 | 0.966 [0.958, 0.974] | 0.966 [0.960, 0.972] | 0.967, 0.964, 0.967 |

| a − b | readout | pooled | one vote a scene |
|---|---|---|---|
| jepa_h1 - raw | sum_prod | -0.154 [-0.181, -0.127] worse | -0.157 [-0.183, -0.133] worse |
| jepa_h1 - random | sum_prod | -0.110 [-0.132, -0.089] worse | -0.123 [-0.145, -0.102] worse |
| jepa_h1 - supervised_h1 | sum_prod | -0.145 [-0.172, -0.120] worse | -0.151 [-0.177, -0.126] worse |
| jepa_h4 - raw | sum_prod | -0.195 [-0.237, -0.153] worse | -0.117 [-0.132, -0.102] worse |
| jepa_h4 - random | sum_prod | -0.151 [-0.191, -0.112] worse | -0.082 [-0.094, -0.071] worse |
| jepa_h4 - supervised_h1 | sum_prod | -0.186 [-0.230, -0.145] worse | -0.110 [-0.127, -0.093] worse |
| jepa_h4 - supervised_h4 | sum_prod | -0.182 [-0.226, -0.140] worse | -0.109 [-0.124, -0.095] worse |
| jepa_h16 - raw | sum_prod | -0.151 [-0.176, -0.123] worse | -0.134 [-0.156, -0.113] worse |
| jepa_h16 - random | sum_prod | -0.107 [-0.128, -0.086] worse | -0.100 [-0.118, -0.082] worse |
| jepa_h16 - supervised_h1 | sum_prod | -0.143 [-0.168, -0.116] worse | -0.128 [-0.150, -0.107] worse |
| jepa_h16 - supervised_h16 | sum_prod | -0.130 [-0.155, -0.106] worse | -0.118 [-0.139, -0.097] worse |
| jepa_h4 - jepa_h1 | sum_prod | -0.041 [-0.064, -0.019] worse | +0.041 [+0.023, +0.060] better |
| jepa_h16 - jepa_h1 | sum_prod | +0.003 [-0.007, +0.014] undecided | +0.023 [+0.010, +0.036] better |
| supervised_h4 - supervised_h1 | sum_prod | -0.004 [-0.007, -0.002] worse | -0.001 [-0.005, +0.006] undecided |
| supervised_h16 - supervised_h1 | sum_prod | -0.012 [-0.017, -0.006] worse | -0.010 [-0.015, -0.002] worse |
| (jepa_h4 - jepa_h1) - (supervised_h4 - supervised_h1) | sum_prod | -0.037 [-0.061, -0.014] worse | +0.042 [+0.023, +0.061] better |
| (jepa_h16 - jepa_h1) - (supervised_h16 - supervised_h1) | sum_prod | +0.015 [+0.005, +0.025] better | +0.033 [+0.015, +0.048] better |

### rest (92 scenes, 64991 samples)

| representation | sum_prod: pooled | sum_prod: one vote a scene | sum_prod: seeds, pooled |
|---|---|---|---|
| raw | 0.790 [0.768, 0.806] | 0.746 [0.724, 0.768] | 0.790 |
| random | 0.826 [0.804, 0.846] | 0.823 [0.798, 0.845] | 0.827, 0.853, 0.799 |
| jepa_h1 | 0.744 [0.705, 0.773] | 0.691 [0.663, 0.718] | 0.745, 0.723, 0.764 |
| jepa_h4 | 0.719 [0.684, 0.744] | 0.657 [0.627, 0.686] | 0.750, 0.701, 0.707 |
| jepa_h16 | 0.753 [0.718, 0.780] | 0.708 [0.683, 0.734] | 0.730, 0.755, 0.774 |
| supervised_h1 | 0.809 [0.779, 0.831] | 0.765 [0.739, 0.790] | 0.796, 0.824, 0.808 |
| supervised_h4 | 0.850 [0.826, 0.868] | 0.803 [0.781, 0.825] | 0.824, 0.885, 0.842 |
| supervised_h16 | 0.821 [0.797, 0.844] | 0.783 [0.760, 0.806] | 0.809, 0.844, 0.809 |

| a − b | readout | pooled | one vote a scene |
|---|---|---|---|
| jepa_h1 - raw | sum_prod | -0.046 [-0.071, -0.027] worse | -0.055 [-0.073, -0.038] worse |
| jepa_h1 - random | sum_prod | -0.082 [-0.115, -0.053] worse | -0.132 [-0.156, -0.108] worse |
| jepa_h1 - supervised_h1 | sum_prod | -0.065 [-0.085, -0.048] worse | -0.074 [-0.093, -0.055] worse |
| jepa_h4 - raw | sum_prod | -0.071 [-0.092, -0.056] worse | -0.089 [-0.111, -0.068] worse |
| jepa_h4 - random | sum_prod | -0.107 [-0.140, -0.080] worse | -0.166 [-0.195, -0.137] worse |
| jepa_h4 - supervised_h1 | sum_prod | -0.090 [-0.113, -0.071] worse | -0.108 [-0.122, -0.093] worse |
| jepa_h4 - supervised_h4 | sum_prod | -0.131 [-0.154, -0.112] worse | -0.146 [-0.168, -0.125] worse |
| jepa_h16 - raw | sum_prod | -0.037 [-0.058, -0.020] worse | -0.038 [-0.054, -0.021] worse |
| jepa_h16 - random | sum_prod | -0.073 [-0.108, -0.043] worse | -0.115 [-0.141, -0.089] worse |
| jepa_h16 - supervised_h1 | sum_prod | -0.056 [-0.079, -0.037] worse | -0.057 [-0.072, -0.042] worse |
| jepa_h16 - supervised_h16 | sum_prod | -0.068 [-0.103, -0.033] worse | -0.075 [-0.096, -0.054] worse |
| jepa_h4 - jepa_h1 | sum_prod | -0.025 [-0.044, -0.006] worse | -0.034 [-0.055, -0.011] worse |
| jepa_h16 - jepa_h1 | sum_prod | +0.009 [-0.010, +0.024] undecided | +0.017 [-0.003, +0.039] undecided |
| supervised_h4 - supervised_h1 | sum_prod | +0.041 [+0.028, +0.055] better | +0.038 [+0.019, +0.058] better |
| supervised_h16 - supervised_h1 | sum_prod | +0.012 [-0.010, +0.036] undecided | +0.018 [+0.001, +0.035] better |
| (jepa_h4 - jepa_h1) - (supervised_h4 - supervised_h1) | sum_prod | -0.066 [-0.089, -0.044] worse | -0.072 [-0.106, -0.038] worse |
| (jepa_h16 - jepa_h1) - (supervised_h16 - supervised_h1) | sum_prod | -0.003 [-0.035, +0.025] undecided | -0.001 [-0.030, +0.029] undecided |

## The training task against doing nothing (val, each model at its own horizon)

JEPA: `repeat` is the target encoder's latent of the current frame. Kicked: bodies with a kick inside the window.

| horizon | seed | variance explained by repeat | by the predictor | predictor / repeat [95%] | on moving bodies | on slow | on kicked | kicks zeroed / predictor, on kicked |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 0.9826 | 0.9832 | 0.962 [0.946, 0.980] | 0.873 [0.857, 0.888] | 1.219 [1.163, 1.298] | 0.860 [0.832, 0.892] | 1.150 [1.110, 1.190] |
| 1 | 1 | 0.9817 | 0.9824 | 0.960 [0.940, 0.982] | 0.873 [0.856, 0.889] | 1.210 [1.149, 1.290] | 0.881 [0.859, 0.904] | 1.128 [1.100, 1.157] |
| 1 | 2 | 0.9796 | 0.9805 | 0.953 [0.936, 0.971] | 0.864 [0.848, 0.881] | 1.202 [1.151, 1.268] | 0.881 [0.859, 0.906] | 1.121 [1.094, 1.148] |
| 4 | 0 | 0.9389 | 0.9498 | 0.821 [0.796, 0.847] | 0.747 [0.719, 0.775] | 1.011 [0.953, 1.081] | 0.805 [0.767, 0.855] | 1.189 [1.121, 1.249] |
| 4 | 1 | 0.9381 | 0.9483 | 0.835 [0.813, 0.857] | 0.763 [0.740, 0.788] | 1.027 [0.975, 1.089] | 0.819 [0.776, 0.872] | 1.180 [1.109, 1.245] |
| 4 | 2 | 0.9355 | 0.9470 | 0.823 [0.799, 0.846] | 0.754 [0.730, 0.781] | 1.004 [0.935, 1.083] | 0.807 [0.770, 0.852] | 1.188 [1.123, 1.246] |
| 16 | 0 | 0.8645 | 0.8972 | 0.758 [0.729, 0.790] | 0.674 [0.643, 0.706] | 1.010 [0.966, 1.065] | 0.766 [0.733, 0.802] | 1.177 [1.127, 1.226] |
| 16 | 1 | 0.8702 | 0.9002 | 0.768 [0.741, 0.796] | 0.697 [0.666, 0.728] | 0.984 [0.931, 1.050] | 0.749 [0.711, 0.792] | 1.200 [1.134, 1.265] |
| 16 | 2 | 0.8660 | 0.8968 | 0.770 [0.742, 0.799] | 0.695 [0.660, 0.728] | 1.017 [0.973, 1.068] | 0.755 [0.723, 0.792] | 1.197 [1.144, 1.246] |

| horizon | seed | supervised loss | predicting no change | ratio [95%] |
|---|---|---|---|---|
| 1 | 0 | 0.00580 | 0.00797 | 0.729 [0.711, 0.744] |
| 1 | 1 | 0.00585 | 0.00797 | 0.735 [0.716, 0.751] |
| 1 | 2 | 0.00585 | 0.00797 | 0.735 [0.717, 0.751] |
| 4 | 0 | 0.01073 | 0.02158 | 0.497 [0.459, 0.529] |
| 4 | 1 | 0.01080 | 0.02158 | 0.500 [0.463, 0.531] |
| 4 | 2 | 0.01076 | 0.02158 | 0.498 [0.461, 0.530] |
| 16 | 0 | 0.01645 | 0.04289 | 0.383 [0.345, 0.423] |
| 16 | 1 | 0.01644 | 0.04289 | 0.383 [0.346, 0.422] |
| 16 | 2 | 0.01638 | 0.04289 | 0.382 [0.345, 0.420] |

## Training runs

| model | seed | GPU | steps | transitions | wall s | lowest val rank | results |
|---|---|---|---|---|---|---|---|
| jepa_h1 | 0 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 359040 | 2314 | 24.1 | `2026-12-29_phase1_jepa_seed0` |
| jepa_h1 | 1 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 359040 | 752 | 24.0 | `2026-12-28_phase1_jepa_seed1` |
| jepa_h1 | 2 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 359040 | 728 | 24.4 | `2026-12-28_phase1_jepa_seed2` |
| jepa_h4 | 0 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 350064 | 2314 | 23.0 | `2026-12-29_phase1_jepa_h4_seed0` |
| jepa_h4 | 1 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 350064 | 1879 | 23.3 | `2026-12-29_phase1_jepa_h4_seed1` |
| jepa_h4 | 2 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 350064 | 1872 | 23.0 | `2026-12-29_phase1_jepa_h4_seed2` |
| jepa_h16 | 0 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 314160 | 1722 | 20.8 | `2026-12-29_phase1_jepa_h16_seed0` |
| jepa_h16 | 1 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 314160 | 1755 | 21.3 | `2026-12-29_phase1_jepa_h16_seed1` |
| jepa_h16 | 2 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 314160 | 1057 | 20.7 | `2026-12-29_phase1_jepa_h16_seed2` |
| supervised_h1 | 0 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 359040 | 1127 | 31.6 | `2026-12-29_phase1_jepa_seed0` |
| supervised_h1 | 1 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 359040 | 469 | 34.4 | `2026-12-28_phase1_jepa_seed1` |
| supervised_h1 | 2 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 359040 | 470 | 32.2 | `2026-12-28_phase1_jepa_seed2` |
| supervised_h4 | 0 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 350064 | 1262 | 36.4 | `2026-12-29_phase1_jepa_h4_seed0` |
| supervised_h4 | 1 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 350064 | 1102 | 38.0 | `2026-12-29_phase1_jepa_h4_seed1` |
| supervised_h4 | 2 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 350064 | 848 | 38.5 | `2026-12-29_phase1_jepa_h4_seed2` |
| supervised_h16 | 0 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 314160 | 876 | 44.0 | `2026-12-29_phase1_jepa_h16_seed0` |
| supervised_h16 | 1 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 314160 | 856 | 42.8 | `2026-12-29_phase1_jepa_h16_seed1` |
| supervised_h16 | 2 | NVIDIA RTX 4000 Ada Generation Laptop GPU | 20000 | 314160 | 693 | 42.8 | `2026-12-29_phase1_jepa_h16_seed2` |

Horizon 1, seed 0 on both machines (own test split, pooled):

| label, model, readout | laptop | compute machine |
|---|---|---|
| contact, jepa, sum_prod | 0.831 | 0.830 |
| contact, supervised, sum_prod | 0.824 | 0.824 |
| contact, jepa, sum_absdiff_prod | 0.892 | 0.892 |
| contact, supervised, sum_absdiff_prod | 0.897 | 0.897 |
| glue_broken, jepa, sum_prod | 0.715 | 0.713 |
| glue_broken, supervised, sum_prod | 0.803 | 0.803 |
| glue_broken, jepa, sum_absdiff_prod | 0.787 | 0.787 |
| glue_broken, supervised, sum_absdiff_prod | 0.848 | 0.848 |
