# Phase 1 open questions: the Houdini split, before the break, probe data

NVIDIA RTX 4000 Ada Generation Laptop GPU; 3 training seeds a model; 10000 resamples of whole scenes; 4505 s. Config `configs/phase1_open_questions.yaml`; the questions and how they are read were written there before this run. AUROC, mean of seeds [95%].

Check: at 400 probe scenes the own-test per-seed AUROCs are the audit's again, largest difference 0.0e+00.

## A. The Houdini split (`data/phase0_v1_laptop_smoke/houdini`), probes fitted on 400 v2 scenes

Runs of one Houdini scene are resampled together. One vote a scene means one vote a run here.

### contact: 66 runs of 12 scenes, positive rate 0.010

all: 66 runs, positive rate 0.010

| representation | sum_prod: pooled | sum_prod: one vote a run | sum_absdiff_prod: pooled | sum_absdiff_prod: one vote a run |
|---|---|---|---|---|
| raw | 0.481 [0.417, 0.631] | 0.664 [0.526, 0.738] | 0.890 [0.855, 0.936] | 0.947 [0.901, 0.967] |
| random | 0.463 [0.428, 0.578] | 0.531 [0.443, 0.609] | 0.811 [0.728, 0.850] | 0.763 [0.611, 0.845] |
| jepa | 0.730 [0.681, 0.812] | 0.630 [0.539, 0.703] | 0.860 [0.770, 0.904] | 0.739 [0.628, 0.809] |
| supervised | 0.457 [0.400, 0.565] | 0.556 [0.476, 0.621] | 0.735 [0.639, 0.792] | 0.734 [0.649, 0.784] |

| a − b | readout | pooled | one vote a run |
|---|---|---|---|
| jepa − random | sum_prod | +0.267 [+0.154, +0.311] better | +0.099 [+0.029, +0.141] better |
| jepa − supervised | sum_prod | +0.273 [+0.151, +0.310] better | +0.074 [+0.003, +0.132] better |
| jepa − raw | sum_prod | +0.249 [+0.078, +0.326] better | -0.034 [-0.117, +0.142] undecided |
| raw − random | sum_prod | +0.018 [-0.046, +0.161] undecided | +0.133 [-0.060, +0.229] undecided |
| raw − supervised | sum_prod | +0.024 [-0.050, +0.185] undecided | +0.108 [-0.081, +0.200] undecided |
| jepa − random | sum_absdiff_prod | +0.049 [+0.013, +0.089] better | -0.024 [-0.065, +0.075] undecided |
| jepa − supervised | sum_absdiff_prod | +0.126 [+0.084, +0.209] better | +0.005 [-0.044, +0.065] undecided |
| jepa − raw | sum_absdiff_prod | -0.030 [-0.159, +0.024] undecided | -0.207 [-0.293, -0.131] worse |
| raw − random | sum_absdiff_prod | +0.079 [+0.032, +0.190] better | +0.184 [+0.106, +0.313] better |
| raw − supervised | sum_absdiff_prod | +0.156 [+0.097, +0.279] better | +0.212 [+0.170, +0.274] better |

rodeo: 21 runs, positive rate 0.002

| representation | sum_prod: pooled | sum_prod: one vote a run | sum_absdiff_prod: pooled | sum_absdiff_prod: one vote a run |
|---|---|---|---|---|
| raw | 0.482 [0.348, 0.572] | 0.640 [0.519, 0.706] | 0.854 [0.835, 0.898] | 0.906 [0.872, 0.940] |
| random | 0.505 [0.316, 0.629] | 0.501 [0.349, 0.672] | 0.833 [0.744, 0.884] | 0.740 [0.627, 0.873] |
| jepa | 0.778 [0.675, 0.845] | 0.591 [0.462, 0.739] | 0.875 [0.813, 0.917] | 0.670 [0.535, 0.825] |
| supervised | 0.500 [0.417, 0.563] | 0.519 [0.390, 0.677] | 0.766 [0.706, 0.834] | 0.726 [0.649, 0.821] |

| a − b | readout | pooled | one vote a run |
|---|---|---|---|
| jepa − random | sum_prod | +0.274 [+0.161, +0.415] better | +0.091 [+0.020, +0.159] better |
| jepa − supervised | sum_prod | +0.278 [+0.196, +0.348] better | +0.072 [+0.013, +0.174] better |
| jepa − raw | sum_prod | +0.296 [+0.203, +0.433] better | -0.048 [-0.190, +0.184] undecided |
| raw − random | sum_prod | -0.022 [-0.133, +0.115] undecided | +0.139 [-0.072, +0.296] undecided |
| raw − supervised | sum_prod | -0.018 [-0.117, +0.071] undecided | +0.120 [-0.062, +0.253] undecided |
| jepa − random | sum_absdiff_prod | +0.043 [+0.004, +0.086] better | -0.070 [-0.107, -0.007] worse |
| jepa − supervised | sum_absdiff_prod | +0.109 [+0.047, +0.149] better | -0.056 [-0.126, +0.049] undecided |
| jepa − raw | sum_absdiff_prod | +0.021 [-0.070, +0.060] undecided | -0.236 [-0.360, -0.076] worse |
| raw − random | sum_absdiff_prod | +0.021 [-0.041, +0.140] undecided | +0.166 [+0.034, +0.267] better |
| raw − supervised | sum_absdiff_prod | +0.088 [+0.043, +0.156] better | +0.180 [+0.099, +0.246] better |

bullet: 45 runs, positive rate 0.014

| representation | sum_prod: pooled | sum_prod: one vote a run | sum_absdiff_prod: pooled | sum_absdiff_prod: one vote a run |
|---|---|---|---|---|
| raw | 0.527 [0.436, 0.673] | 0.674 [0.506, 0.756] | 0.902 [0.862, 0.950] | 0.964 [0.926, 0.976] |
| random | 0.456 [0.413, 0.596] | 0.544 [0.507, 0.639] | 0.793 [0.704, 0.847] | 0.773 [0.585, 0.853] |
| jepa | 0.725 [0.677, 0.819] | 0.646 [0.588, 0.742] | 0.836 [0.747, 0.903] | 0.769 [0.695, 0.834] |
| supervised | 0.441 [0.373, 0.586] | 0.572 [0.539, 0.661] | 0.706 [0.603, 0.788] | 0.738 [0.639, 0.784] |

| a − b | readout | pooled | one vote a run |
|---|---|---|---|
| jepa − random | sum_prod | +0.269 [+0.119, +0.315] better | +0.102 [+0.005, +0.143] better |
| jepa − supervised | sum_prod | +0.284 [+0.115, +0.332] better | +0.074 [-0.027, +0.129] undecided |
| jepa − raw | sum_prod | +0.198 [+0.023, +0.309] better | -0.029 [-0.104, +0.186] undecided |
| raw − random | sum_prod | +0.071 [-0.033, +0.228] undecided | +0.131 [-0.105, +0.229] undecided |
| raw − supervised | sum_prod | +0.086 [-0.040, +0.263] undecided | +0.103 [-0.140, +0.209] undecided |
| jepa − random | sum_absdiff_prod | +0.043 [+0.003, +0.103] better | -0.004 [-0.052, +0.142] undecided |
| jepa − supervised | sum_absdiff_prod | +0.130 [+0.079, +0.232] better | +0.031 [+0.013, +0.108] better |
| jepa − raw | sum_absdiff_prod | -0.066 [-0.194, +0.019] undecided | -0.195 [-0.251, -0.109] worse |
| raw − random | sum_absdiff_prod | +0.110 [+0.043, +0.223] better | +0.191 [+0.112, +0.355] better |
| raw − supervised | sum_absdiff_prod | +0.197 [+0.107, +0.327] better | +0.226 [+0.182, +0.303] better |

### ground: 66 runs of 12 scenes, positive rate 0.292

all: 66 runs, positive rate 0.292

| representation | sum_prod: pooled | sum_prod: one vote a run |
|---|---|---|
| raw | 0.979 [0.963, 0.991] | 0.976 [0.954, 0.986] |
| random | 0.898 [0.866, 0.938] | 0.926 [0.829, 0.959] |
| jepa | 0.897 [0.839, 0.937] | 0.856 [0.772, 0.896] |
| supervised | 0.951 [0.920, 0.984] | 0.959 [0.885, 0.985] |

| a − b | readout | pooled | one vote a run |
|---|---|---|---|
| jepa − random | sum_prod | -0.002 [-0.053, +0.012] undecided | -0.070 [-0.085, -0.038] worse |
| jepa − supervised | sum_prod | -0.055 [-0.103, -0.040] worse | -0.104 [-0.130, -0.075] worse |
| jepa − raw | sum_prod | -0.082 [-0.134, -0.052] worse | -0.121 [-0.184, -0.089] worse |
| raw − random | sum_prod | +0.080 [+0.048, +0.102] better | +0.051 [+0.025, +0.128] better |
| raw − supervised | sum_prod | +0.027 [+0.006, +0.046] better | +0.017 [-0.000, +0.072] undecided |

rodeo: 21 runs, positive rate 0.141

| representation | sum_prod: pooled | sum_prod: one vote a run |
|---|---|---|
| raw | 0.986 [0.970, 0.997] | 0.987 [0.977, 0.997] |
| random | 0.909 [0.869, 0.956] | 0.940 [0.876, 0.968] |
| jepa | 0.901 [0.820, 0.955] | 0.879 [0.799, 0.917] |
| supervised | 0.957 [0.921, 0.989] | 0.975 [0.941, 0.990] |

| a − b | readout | pooled | one vote a run |
|---|---|---|---|
| jepa − random | sum_prod | -0.008 [-0.072, +0.018] undecided | -0.062 [-0.078, -0.046] worse |
| jepa − supervised | sum_prod | -0.055 [-0.123, -0.026] worse | -0.096 [-0.144, -0.071] worse |
| jepa − raw | sum_prod | -0.085 [-0.154, -0.040] worse | -0.108 [-0.184, -0.073] worse |
| raw − random | sum_prod | +0.077 [+0.040, +0.103] better | +0.046 [+0.020, +0.108] better |
| raw − supervised | sum_prod | +0.030 [+0.006, +0.050] better | +0.012 [-0.002, +0.044] undecided |

bullet: 45 runs, positive rate 0.384

| representation | sum_prod: pooled | sum_prod: one vote a run |
|---|---|---|
| raw | 0.972 [0.948, 0.990] | 0.973 [0.942, 0.986] |
| random | 0.890 [0.849, 0.931] | 0.921 [0.807, 0.958] |
| jepa | 0.880 [0.825, 0.923] | 0.848 [0.758, 0.892] |
| supervised | 0.947 [0.907, 0.981] | 0.954 [0.861, 0.984] |

| a − b | readout | pooled | one vote a run |
|---|---|---|---|
| jepa − random | sum_prod | -0.010 [-0.056, +0.005] undecided | -0.073 [-0.091, -0.031] worse |
| jepa − supervised | sum_prod | -0.067 [-0.109, -0.049] worse | -0.106 [-0.132, -0.070] worse |
| jepa − raw | sum_prod | -0.092 [-0.139, -0.061] worse | -0.125 [-0.186, -0.089] worse |
| raw − random | sum_prod | +0.081 [+0.051, +0.105] better | +0.052 [+0.026, +0.138] better |
| raw − supervised | sum_prod | +0.025 [+0.005, +0.045] better | +0.019 [+0.000, +0.084] better |

### rest: 66 runs of 12 scenes, positive rate 0.535

all: 66 runs, positive rate 0.535

| representation | sum_prod: pooled | sum_prod: one vote a run |
|---|---|---|
| raw | 0.592 [0.518, 0.720] | 0.766 [0.600, 0.832] |
| random | 0.661 [0.595, 0.766] | 0.806 [0.679, 0.860] |
| jepa | 0.573 [0.465, 0.729] | 0.795 [0.625, 0.860] |
| supervised | 0.592 [0.455, 0.795] | 0.831 [0.679, 0.887] |

| a − b | readout | pooled | one vote a run |
|---|---|---|---|
| jepa − random | sum_prod | -0.088 [-0.160, +0.014] undecided | -0.011 [-0.074, +0.028] undecided |
| jepa − supervised | sum_prod | -0.019 [-0.089, +0.061] undecided | -0.036 [-0.082, -0.016] worse |
| jepa − raw | sum_prod | -0.019 [-0.116, +0.072] undecided | +0.029 [-0.022, +0.067] undecided |
| raw − random | sum_prod | -0.070 [-0.141, +0.027] undecided | -0.040 [-0.109, +0.022] undecided |
| raw − supervised | sum_prod | -0.000 [-0.122, +0.163] undecided | -0.065 [-0.108, -0.040] worse |

rodeo: 21 runs, positive rate 0.634

| representation | sum_prod: pooled | sum_prod: one vote a run |
|---|---|---|
| raw | 0.622 [0.531, 0.781] | 0.795 [0.586, 0.871] |
| random | 0.667 [0.603, 0.746] | 0.782 [0.635, 0.884] |
| jepa | 0.652 [0.562, 0.796] | 0.806 [0.632, 0.875] |
| supervised | 0.631 [0.519, 0.795] | 0.832 [0.614, 0.911] |

| a − b | readout | pooled | one vote a run |
|---|---|---|---|
| jepa − random | sum_prod | -0.014 [-0.093, +0.094] undecided | +0.024 [-0.048, +0.091] undecided |
| jepa − supervised | sum_prod | +0.021 [-0.022, +0.107] undecided | -0.025 [-0.066, +0.053] undecided |
| jepa − raw | sum_prod | +0.031 [-0.024, +0.092] undecided | +0.011 [-0.025, +0.075] undecided |
| raw − random | sum_prod | -0.045 [-0.132, +0.086] undecided | +0.013 [-0.092, +0.104] undecided |
| raw − supervised | sum_prod | -0.009 [-0.081, +0.117] undecided | -0.037 [-0.064, -0.003] worse |

bullet: 45 runs, positive rate 0.476

| representation | sum_prod: pooled | sum_prod: one vote a run |
|---|---|---|
| raw | 0.585 [0.477, 0.724] | 0.752 [0.553, 0.819] |
| random | 0.679 [0.594, 0.793] | 0.816 [0.674, 0.857] |
| jepa | 0.560 [0.421, 0.741] | 0.789 [0.548, 0.857] |
| supervised | 0.605 [0.435, 0.834] | 0.831 [0.642, 0.881] |

| a − b | readout | pooled | one vote a run |
|---|---|---|---|
| jepa − random | sum_prod | -0.119 [-0.225, -0.024] worse | -0.027 [-0.138, +0.004] undecided |
| jepa − supervised | sum_prod | -0.045 [-0.145, +0.045] undecided | -0.041 [-0.115, -0.018] worse |
| jepa − raw | sum_prod | -0.025 [-0.133, +0.093] undecided | +0.037 [-0.036, +0.079] undecided |
| raw − random | sum_prod | -0.093 [-0.200, +0.013] undecided | -0.064 [-0.137, -0.035] worse |
| raw − supervised | sum_prod | -0.020 [-0.175, +0.165] undecided | -0.078 [-0.141, -0.046] worse |

## B. Before the break: is a bond that is intact now broken k frames later?

Own test split, 63 glued scenes, every frame; probes fitted on the glued scenes of the 400 probe scenes. `_pred` is the predictor's output, which sees the frame's action; `raw_action` is the raw inputs with the action appended.

### 1 frame ahead: 721 of 180715 intact bond-frames break (0.0040), in 28 of 63 scenes

| representation | sum_prod: pooled | sum_prod: one vote a scene | sum_absdiff_prod: pooled | sum_absdiff_prod: one vote a scene |
|---|---|---|---|---|
| raw | 0.858 [0.775, 0.926] | 0.846 [0.773, 0.904] | 0.882 [0.820, 0.935] | 0.870 [0.799, 0.927] |
| raw_action | 0.860 [0.777, 0.927] | 0.862 [0.790, 0.917] | 0.883 [0.823, 0.935] | 0.890 [0.824, 0.939] |
| random | 0.916 [0.862, 0.958] | 0.880 [0.831, 0.924] | 0.911 [0.860, 0.954] | 0.883 [0.838, 0.919] |
| jepa | 0.908 [0.829, 0.966] | 0.853 [0.785, 0.913] | 0.905 [0.817, 0.966] | 0.862 [0.808, 0.911] |
| jepa_pred | 0.907 [0.824, 0.966] | 0.857 [0.787, 0.917] | 0.901 [0.804, 0.964] | 0.863 [0.809, 0.911] |
| supervised | 0.928 [0.883, 0.964] | 0.875 [0.818, 0.927] | 0.928 [0.879, 0.965] | 0.912 [0.866, 0.948] |
| supervised_pred | 0.932 [0.887, 0.966] | 0.888 [0.845, 0.928] | 0.922 [0.865, 0.965] | 0.914 [0.872, 0.947] |

| a − b | readout | pooled | one vote a scene |
|---|---|---|---|
| jepa − raw | sum_prod | +0.050 [-0.039, +0.150] undecided | +0.007 [-0.032, +0.043] undecided |
| jepa − random | sum_prod | -0.008 [-0.054, +0.032] undecided | -0.027 [-0.068, +0.005] undecided |
| jepa − supervised | sum_prod | -0.020 [-0.071, +0.025] undecided | -0.022 [-0.057, +0.014] undecided |
| jepa_pred − raw_action | sum_prod | +0.047 [-0.044, +0.148] undecided | -0.005 [-0.069, +0.041] undecided |
| jepa_pred − supervised_pred | sum_prod | -0.025 [-0.077, +0.021] undecided | -0.031 [-0.077, +0.009] undecided |
| jepa_pred − jepa | sum_prod | -0.002 [-0.006, +0.001] undecided | +0.004 [-0.003, +0.011] undecided |
| supervised_pred − supervised | sum_prod | +0.003 [-0.003, +0.012] undecided | +0.013 [-0.009, +0.043] undecided |
| raw_action − raw | sum_prod | +0.001 [-0.000, +0.003] undecided | +0.016 [-0.000, +0.044] undecided |
| jepa − raw | sum_absdiff_prod | +0.023 [-0.051, +0.099] undecided | -0.008 [-0.040, +0.028] undecided |
| jepa − random | sum_absdiff_prod | -0.006 [-0.061, +0.042] undecided | -0.021 [-0.061, +0.014] undecided |
| jepa − supervised | sum_absdiff_prod | -0.023 [-0.075, +0.021] undecided | -0.050 [-0.079, -0.024] worse |
| jepa_pred − raw_action | sum_absdiff_prod | +0.018 [-0.062, +0.097] undecided | -0.027 [-0.061, +0.005] undecided |
| jepa_pred − supervised_pred | sum_absdiff_prod | -0.022 [-0.072, +0.020] undecided | -0.050 [-0.087, -0.017] worse |
| jepa_pred − jepa | sum_absdiff_prod | -0.004 [-0.014, +0.003] undecided | +0.001 [-0.017, +0.021] undecided |
| supervised_pred − supervised | sum_absdiff_prod | -0.006 [-0.018, +0.007] undecided | +0.002 [-0.018, +0.022] undecided |
| raw_action − raw | sum_absdiff_prod | +0.001 [-0.001, +0.003] undecided | +0.020 [-0.002, +0.059] undecided |

**The JEPA knows before the break, 1 frame ahead: not shown** (its latent better than raw, random and supervised: False; its predicted latent better than raw with the action and the supervised predictor: False).

### 4 frames ahead: 2492 of 180715 intact bond-frames break (0.0138), in 28 of 63 scenes

| representation | sum_prod: pooled | sum_prod: one vote a scene | sum_absdiff_prod: pooled | sum_absdiff_prod: one vote a scene |
|---|---|---|---|---|
| raw | 0.877 [0.800, 0.935] | 0.854 [0.777, 0.918] | 0.886 [0.819, 0.937] | 0.880 [0.812, 0.933] |
| raw_action | 0.877 [0.801, 0.935] | 0.855 [0.778, 0.919] | 0.886 [0.819, 0.937] | 0.882 [0.815, 0.933] |
| random | 0.924 [0.869, 0.963] | 0.899 [0.853, 0.938] | 0.918 [0.861, 0.961] | 0.908 [0.873, 0.937] |
| jepa | 0.912 [0.816, 0.968] | 0.883 [0.827, 0.931] | 0.911 [0.810, 0.969] | 0.894 [0.850, 0.933] |
| jepa_pred | 0.913 [0.816, 0.969] | 0.879 [0.819, 0.930] | 0.911 [0.810, 0.969] | 0.896 [0.852, 0.934] |
| supervised | 0.932 [0.879, 0.969] | 0.892 [0.831, 0.942] | 0.931 [0.874, 0.970] | 0.921 [0.883, 0.953] |
| supervised_pred | 0.937 [0.890, 0.969] | 0.875 [0.805, 0.933] | 0.935 [0.881, 0.970] | 0.909 [0.868, 0.944] |

| a − b | readout | pooled | one vote a scene |
|---|---|---|---|
| jepa − raw | sum_prod | +0.036 [-0.033, +0.111] undecided | +0.029 [-0.000, +0.059] undecided |
| jepa − random | sum_prod | -0.012 [-0.067, +0.032] undecided | -0.016 [-0.035, +0.000] undecided |
| jepa − supervised | sum_prod | -0.019 [-0.080, +0.030] undecided | -0.009 [-0.026, +0.008] undecided |
| jepa_pred − raw_action | sum_prod | +0.036 [-0.033, +0.112] undecided | +0.024 [-0.001, +0.049] undecided |
| jepa_pred − supervised_pred | sum_prod | -0.024 [-0.085, +0.020] undecided | +0.005 [-0.012, +0.023] undecided |
| jepa_pred − jepa | sum_prod | +0.001 [-0.002, +0.004] undecided | -0.004 [-0.016, +0.005] undecided |
| supervised_pred − supervised | sum_prod | +0.006 [-0.001, +0.015] undecided | -0.017 [-0.037, -0.004] worse |
| raw_action − raw | sum_prod | +0.000 [-0.000, +0.001] undecided | +0.001 [-0.002, +0.004] undecided |
| jepa − raw | sum_absdiff_prod | +0.025 [-0.055, +0.103] undecided | +0.014 [-0.014, +0.051] undecided |
| jepa − random | sum_absdiff_prod | -0.007 [-0.067, +0.042] undecided | -0.013 [-0.040, +0.009] undecided |
| jepa − supervised | sum_absdiff_prod | -0.020 [-0.078, +0.025] undecided | -0.027 [-0.043, -0.011] worse |
| jepa_pred − raw_action | sum_absdiff_prod | +0.025 [-0.055, +0.103] undecided | +0.014 [-0.015, +0.052] undecided |
| jepa_pred − supervised_pred | sum_absdiff_prod | -0.023 [-0.082, +0.018] undecided | -0.013 [-0.029, +0.004] undecided |
| jepa_pred − jepa | sum_absdiff_prod | +0.000 [-0.001, +0.002] undecided | +0.002 [-0.003, +0.008] undecided |
| supervised_pred − supervised | sum_absdiff_prod | +0.004 [-0.001, +0.011] undecided | -0.012 [-0.020, -0.006] worse |
| raw_action − raw | sum_absdiff_prod | +0.000 [-0.000, +0.000] undecided | +0.002 [-0.001, +0.006] undecided |

**The JEPA knows before the break, 4 frames ahead: not shown** (its latent better than raw, random and supervised: False; its predicted latent better than raw with the action and the supervised predictor: False).

### 16 frames ahead: 6486 of 180715 intact bond-frames break (0.0359), in 28 of 63 scenes

| representation | sum_prod: pooled | sum_prod: one vote a scene | sum_absdiff_prod: pooled | sum_absdiff_prod: one vote a scene |
|---|---|---|---|---|
| raw | 0.898 [0.848, 0.933] | 0.797 [0.715, 0.868] | 0.889 [0.837, 0.926] | 0.797 [0.718, 0.866] |
| raw_action | 0.898 [0.848, 0.933] | 0.798 [0.715, 0.869] | 0.889 [0.837, 0.926] | 0.798 [0.719, 0.867] |
| random | 0.921 [0.880, 0.951] | 0.868 [0.825, 0.905] | 0.917 [0.874, 0.947] | 0.876 [0.831, 0.917] |
| jepa | 0.921 [0.858, 0.957] | 0.810 [0.742, 0.871] | 0.919 [0.854, 0.957] | 0.835 [0.781, 0.885] |
| jepa_pred | 0.922 [0.860, 0.958] | 0.810 [0.738, 0.873] | 0.920 [0.856, 0.957] | 0.837 [0.783, 0.888] |
| supervised | 0.931 [0.889, 0.958] | 0.832 [0.739, 0.905] | 0.929 [0.886, 0.958] | 0.873 [0.822, 0.917] |
| supervised_pred | 0.929 [0.887, 0.957] | 0.822 [0.731, 0.894] | 0.927 [0.885, 0.956] | 0.857 [0.796, 0.908] |

| a − b | readout | pooled | one vote a scene |
|---|---|---|---|
| jepa − raw | sum_prod | +0.022 [-0.017, +0.064] undecided | +0.012 [-0.035, +0.053] undecided |
| jepa − random | sum_prod | -0.000 [-0.036, +0.030] undecided | -0.058 [-0.117, -0.012] worse |
| jepa − supervised | sum_prod | -0.010 [-0.042, +0.014] undecided | -0.022 [-0.074, +0.025] undecided |
| jepa_pred − raw_action | sum_prod | +0.023 [-0.015, +0.065] undecided | +0.012 [-0.035, +0.054] undecided |
| jepa_pred − supervised_pred | sum_prod | -0.007 [-0.038, +0.017] undecided | -0.012 [-0.056, +0.030] undecided |
| jepa_pred − jepa | sum_prod | +0.001 [-0.000, +0.003] undecided | +0.000 [-0.006, +0.006] undecided |
| supervised_pred − supervised | sum_prod | -0.002 [-0.005, +0.001] undecided | -0.010 [-0.020, -0.002] worse |
| raw_action − raw | sum_prod | +0.000 [-0.000, +0.000] undecided | +0.000 [+0.000, +0.001] better |
| jepa − raw | sum_absdiff_prod | +0.030 [-0.010, +0.073] undecided | +0.037 [-0.002, +0.076] undecided |
| jepa − random | sum_absdiff_prod | +0.002 [-0.036, +0.036] undecided | -0.042 [-0.083, -0.009] worse |
| jepa − supervised | sum_absdiff_prod | -0.010 [-0.042, +0.015] undecided | -0.038 [-0.065, -0.013] worse |
| jepa_pred − raw_action | sum_absdiff_prod | +0.031 [-0.008, +0.073] undecided | +0.039 [+0.004, +0.074] better |
| jepa_pred − supervised_pred | sum_absdiff_prod | -0.008 [-0.039, +0.016] undecided | -0.020 [-0.044, +0.003] undecided |
| jepa_pred − jepa | sum_absdiff_prod | +0.001 [-0.000, +0.003] undecided | +0.002 [-0.004, +0.009] undecided |
| supervised_pred − supervised | sum_absdiff_prod | -0.002 [-0.006, +0.003] undecided | -0.016 [-0.031, -0.004] worse |
| raw_action − raw | sum_absdiff_prod | +0.000 [+0.000, +0.000] better | +0.000 [-0.000, +0.001] undecided |

**The JEPA knows before the break, 16 frames ahead: not shown** (its latent better than raw, random and supervised: False; its predicted latent better than raw with the action and the supervised predictor: False).

## C. Probe data: own test split, pooled, by the number of probe-training scenes

### contact, `sum_prod`

| scenes | raw | random | jepa | supervised | JEPA − random | JEPA − supervised | JEPA − raw |
|---|---|---|---|---|---|---|---|
| 50 | 0.789 [0.761, 0.815] | 0.745 [0.708, 0.779] | 0.793 [0.756, 0.827] | 0.812 [0.786, 0.837] | +0.049 [+0.017, +0.081] better | -0.019 [-0.050, +0.010] undecided | +0.005 [-0.030, +0.036] undecided |
| 100 | 0.789 [0.759, 0.817] | 0.768 [0.732, 0.804] | 0.802 [0.767, 0.834] | 0.796 [0.766, 0.826] | +0.033 [+0.002, +0.066] better | +0.006 [-0.026, +0.035] undecided | +0.013 [-0.019, +0.044] undecided |
| 200 | 0.792 [0.759, 0.825] | 0.770 [0.729, 0.809] | 0.816 [0.782, 0.849] | 0.801 [0.768, 0.833] | +0.046 [+0.019, +0.077] better | +0.015 [-0.011, +0.041] undecided | +0.024 [-0.005, +0.053] undecided |
| 400 | 0.799 [0.770, 0.828] | 0.791 [0.753, 0.826] | 0.835 [0.803, 0.865] | 0.817 [0.787, 0.846] | +0.044 [+0.021, +0.070] better | +0.018 [-0.006, +0.041] undecided | +0.035 [+0.012, +0.059] better |
| 800 | 0.801 [0.771, 0.830] | 0.801 [0.764, 0.835] | 0.850 [0.817, 0.879] | 0.826 [0.797, 0.853] | +0.049 [+0.025, +0.076] better | +0.024 [-0.001, +0.046] undecided | +0.048 [+0.023, +0.073] better |

### contact, `sum_absdiff_prod`

| scenes | raw | random | jepa | supervised | JEPA − random | JEPA − supervised | JEPA − raw |
|---|---|---|---|---|---|---|---|
| 50 | 0.952 [0.942, 0.961] | 0.877 [0.844, 0.906] | 0.829 [0.787, 0.866] | 0.878 [0.851, 0.902] | -0.048 [-0.081, -0.018] worse | -0.049 [-0.086, -0.017] worse | -0.123 [-0.161, -0.088] worse |
| 100 | 0.954 [0.944, 0.962] | 0.888 [0.860, 0.912] | 0.844 [0.812, 0.873] | 0.885 [0.859, 0.908] | -0.044 [-0.067, -0.024] worse | -0.042 [-0.067, -0.018] worse | -0.110 [-0.138, -0.085] worse |
| 200 | 0.959 [0.950, 0.967] | 0.892 [0.865, 0.916] | 0.863 [0.833, 0.890] | 0.881 [0.855, 0.904] | -0.029 [-0.047, -0.011] worse | -0.018 [-0.036, +0.001] undecided | -0.096 [-0.121, -0.073] worse |
| 400 | 0.962 [0.953, 0.969] | 0.906 [0.879, 0.929] | 0.889 [0.859, 0.914] | 0.897 [0.873, 0.917] | -0.017 [-0.030, -0.005] worse | -0.009 [-0.024, +0.005] undecided | -0.073 [-0.099, -0.051] worse |
| 800 | 0.962 [0.953, 0.969] | 0.914 [0.889, 0.936] | 0.904 [0.875, 0.929] | 0.904 [0.881, 0.923] | -0.010 [-0.023, +0.000] undecided | +0.000 [-0.014, +0.013] undecided | -0.057 [-0.083, -0.036] worse |

### glue_broken, `sum_prod`

| scenes | raw | random | jepa | supervised | JEPA − random | JEPA − supervised | JEPA − raw |
|---|---|---|---|---|---|---|---|
| 50 | 0.715 [0.612, 0.811] | 0.703 [0.585, 0.810] | 0.718 [0.584, 0.828] | 0.752 [0.659, 0.833] | +0.014 [-0.126, +0.162] undecided | -0.034 [-0.148, +0.079] undecided | +0.003 [-0.108, +0.117] undecided |
| 100 | 0.681 [0.561, 0.793] | 0.627 [0.482, 0.765] | 0.671 [0.554, 0.783] | 0.704 [0.601, 0.805] | +0.044 [-0.093, +0.193] undecided | -0.033 [-0.137, +0.073] undecided | -0.010 [-0.145, +0.132] undecided |
| 200 | 0.732 [0.625, 0.829] | 0.717 [0.586, 0.841] | 0.671 [0.524, 0.807] | 0.784 [0.671, 0.879] | -0.046 [-0.105, +0.018] undecided | -0.113 [-0.186, -0.038] worse | -0.061 [-0.161, +0.036] undecided |
| 400 | 0.813 [0.708, 0.899] | 0.771 [0.631, 0.893] | 0.737 [0.604, 0.853] | 0.831 [0.715, 0.933] | -0.034 [-0.078, +0.010] undecided | -0.094 [-0.159, -0.025] worse | -0.077 [-0.138, -0.013] worse |
| 800 | 0.820 [0.731, 0.898] | 0.808 [0.679, 0.923] | 0.765 [0.617, 0.898] | 0.835 [0.725, 0.931] | -0.043 [-0.099, +0.008] undecided | -0.070 [-0.128, -0.016] worse | -0.055 [-0.130, +0.020] undecided |

### glue_broken, `sum_absdiff_prod`

| scenes | raw | random | jepa | supervised | JEPA − random | JEPA − supervised | JEPA − raw |
|---|---|---|---|---|---|---|---|
| 50 | 0.800 [0.696, 0.888] | 0.778 [0.673, 0.874] | 0.814 [0.677, 0.909] | 0.823 [0.733, 0.899] | +0.035 [-0.071, +0.142] undecided | -0.009 [-0.093, +0.066] undecided | +0.014 [-0.060, +0.088] undecided |
| 100 | 0.823 [0.733, 0.902] | 0.726 [0.594, 0.850] | 0.753 [0.642, 0.854] | 0.777 [0.677, 0.872] | +0.027 [-0.074, +0.143] undecided | -0.024 [-0.096, +0.050] undecided | -0.070 [-0.141, -0.004] worse |
| 200 | 0.823 [0.705, 0.921] | 0.789 [0.654, 0.909] | 0.738 [0.575, 0.879] | 0.833 [0.714, 0.933] | -0.051 [-0.096, -0.007] worse | -0.095 [-0.157, -0.034] worse | -0.085 [-0.161, -0.012] worse |
| 400 | 0.940 [0.896, 0.971] | 0.830 [0.700, 0.936] | 0.788 [0.640, 0.905] | 0.862 [0.756, 0.947] | -0.042 [-0.092, +0.012] undecided | -0.073 [-0.137, -0.014] worse | -0.151 [-0.261, -0.058] worse |
| 800 | 0.947 [0.913, 0.972] | 0.867 [0.761, 0.953] | 0.799 [0.656, 0.925] | 0.860 [0.755, 0.946] | -0.068 [-0.126, -0.020] worse | -0.061 [-0.114, -0.013] worse | -0.148 [-0.261, -0.044] worse |

**The order at 400 probe scenes holds at 800: False** (changed: contact: jepa|sum_absdiff_prod - random|sum_absdiff_prod: worse → undecided; glue_broken: jepa|sum_prod - raw|sum_prod: worse → undecided; glue_broken: jepa|sum_absdiff_prod - random|sum_absdiff_prod: undecided → worse).
