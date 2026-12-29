## own (`data/phase0_v2/test`)

### contact: 193 scenes, 131 with positives, positive rate 0.056

| representation | per seed | mean AUROC [95%] | JEPA − it [95%] | within-scene AUROC [95%] | JEPA − it, within |
|---|---|---|---|---|---|
| raw | 0.799 | 0.799 [0.770, 0.828] | +0.035 [+0.012, +0.059] better | 0.739 [0.688, 0.768] | +0.017 [-0.055, +0.066] undecided |
| random | 0.791, 0.796, 0.786 | 0.791 [0.753, 0.826] | +0.044 [+0.021, +0.070] better | 0.604 [0.583, 0.623] | +0.151 [+0.078, +0.205] better |
| jepa | 0.830, 0.833, 0.841 | 0.835 [0.803, 0.865] | – | 0.755 [0.672, 0.817] | – |
| supervised | 0.824, 0.812, 0.815 | 0.817 [0.787, 0.846] | +0.018 [-0.006, +0.041] undecided | 0.719 [0.688, 0.741] | +0.036 [-0.037, +0.087] undecided |

### glue_broken: 63 scenes, 28 with positives, positive rate 0.266

| representation | per seed | mean AUROC [95%] | JEPA − it [95%] | within-scene AUROC [95%] | JEPA − it, within |
|---|---|---|---|---|---|
| raw | 0.813 | 0.813 [0.708, 0.899] | -0.077 [-0.138, -0.013] worse | 0.780 [0.705, 0.854] | -0.044 [-0.090, +0.003] undecided |
| random | 0.794, 0.740, 0.778 | 0.771 [0.631, 0.893] | -0.034 [-0.078, +0.010] undecided | 0.729 [0.650, 0.815] | +0.008 [-0.037, +0.049] undecided |
| jepa | 0.713, 0.732, 0.764 | 0.737 [0.604, 0.853] | – | 0.737 [0.662, 0.818] | – |
| supervised | 0.803, 0.854, 0.837 | 0.831 [0.715, 0.933] | -0.094 [-0.159, -0.025] worse | 0.766 [0.688, 0.852] | -0.030 [-0.065, +0.005] undecided |
| opening_ref | 0.984 | 0.984 [0.969, 0.993] | -0.247 [-0.378, -0.128] worse | 0.958 [0.895, 0.991] | -0.222 [-0.298, -0.129] worse |
| one_frame_mlp_ref | 0.787, 0.781, 0.784 | 0.784 [0.676, 0.875] | -0.047 [-0.115, +0.016] undecided | 0.823 [0.747, 0.888] | -0.086 [-0.142, -0.030] worse |

### ground: 200 scenes, 180 with positives, positive rate 0.448

| representation | per seed | mean AUROC [95%] | JEPA − it [95%] | within-scene AUROC [95%] | JEPA − it, within |
|---|---|---|---|---|---|
| raw | 0.988 | 0.988 [0.984, 0.992] | -0.066 [-0.082, -0.051] worse | 0.988 [0.984, 0.992] | -0.092 [-0.112, -0.073] worse |
| random | 0.975, 0.978, 0.977 | 0.977 [0.970, 0.982] | -0.054 [-0.068, -0.041] worse | 0.971 [0.962, 0.979] | -0.075 [-0.093, -0.059] worse |
| jepa | 0.915, 0.931, 0.921 | 0.923 [0.905, 0.938] | – | 0.896 [0.874, 0.916] | – |
| supervised | 0.989, 0.987, 0.988 | 0.988 [0.984, 0.991] | -0.065 [-0.081, -0.051] worse | 0.984 [0.979, 0.988] | -0.088 [-0.108, -0.070] worse |

### rest: 200 scenes, 200 with positives, positive rate 0.789

| representation | per seed | mean AUROC [95%] | JEPA − it [95%] | within-scene AUROC [95%] | JEPA − it, within |
|---|---|---|---|---|---|
| raw | 0.805 | 0.805 [0.774, 0.835] | +0.042 [+0.015, +0.066] better | 0.760 [0.737, 0.782] | +0.041 [+0.020, +0.061] better |
| random | 0.878, 0.875, 0.864 | 0.872 [0.847, 0.897] | -0.025 [-0.045, -0.007] worse | 0.867 [0.847, 0.885] | -0.065 [-0.079, -0.051] worse |
| jepa | 0.862, 0.849, 0.832 | 0.848 [0.814, 0.876] | – | 0.801 [0.778, 0.821] | – |
| supervised | 0.898, 0.893, 0.880 | 0.890 [0.870, 0.909] | -0.043 [-0.064, -0.024] worse | 0.887 [0.870, 0.902] | -0.086 [-0.102, -0.071] worse |

### glue_broken by opening: broken bonds in the bin against all intact bonds

| opening (mm) | broken bonds | scenes | raw | random | jepa | supervised | opening_ref | one_frame_mlp_ref |
|---|---|---|---|---|---|---|---|---|
| 0–1 | 406 | 18 | 0.585 | 0.621 | 0.605 | 0.648 | 0.667 | 0.595 |
| 1–10 | 2497 | 22 | 0.599 | 0.530 | 0.516 | 0.611 | 0.992 | 0.576 |
| 10–100 | 3385 | 21 | 0.835 | 0.823 | 0.753 | 0.894 | 1.000 | 0.789 |
| 100–inf | 3164 | 16 | 0.988 | 0.924 | 0.910 | 0.960 | 1.000 | 0.967 |

**Gate on own: fail** (contact against random: better; contact against supervised: undecided; glue_broken against random: undecided; glue_broken against supervised: worse).

## rodeo_scenes (`data/rodeo_scenes/rodeo_scenes`)

### contact: 91 scenes, 85 with positives, positive rate 0.008

| representation | per seed | mean AUROC [95%] | JEPA − it [95%] | within-scene AUROC [95%] | JEPA − it, within |
|---|---|---|---|---|---|
| raw | 0.692 | 0.692 [0.684, 0.746] | +0.133 [+0.012, +0.152] better | 0.849 [0.744, 0.856] | -0.030 [-0.049, -0.027] worse |
| random | 0.785, 0.745, 0.794 | 0.775 [0.658, 0.800] | +0.050 [+0.044, +0.086] better | 0.712 [0.616, 0.718] | +0.107 [+0.083, +0.108] better |
| jepa | 0.825, 0.806, 0.844 | 0.825 [0.739, 0.850] | – | 0.819 [0.706, 0.826] | – |
| supervised | 0.792, 0.787, 0.769 | 0.783 [0.672, 0.806] | +0.042 [+0.033, +0.080] better | 0.724 [0.654, 0.728] | +0.094 [+0.040, +0.098] better |

### glue_broken: 49 scenes, 46 with positives, positive rate 0.610

| representation | per seed | mean AUROC [95%] | JEPA − it [95%] | within-scene AUROC [95%] | JEPA − it, within |
|---|---|---|---|---|---|
| raw | 0.891 | 0.891 [0.861, 0.911] | +0.007 [-0.012, +0.019] undecided | 0.849 [0.825, 0.872] | -0.045 [-0.064, -0.028] worse |
| random | 0.805, 0.860, 0.860 | 0.842 [0.797, 0.878] | +0.056 [+0.036, +0.076] better | 0.784 [0.762, 0.804] | +0.020 [-0.002, +0.042] undecided |
| jepa | 0.890, 0.892, 0.911 | 0.898 [0.862, 0.923] | – | 0.804 [0.776, 0.831] | – |
| supervised | 0.733, 0.770, 0.769 | 0.757 [0.704, 0.810] | +0.140 [+0.097, +0.182] better | 0.796 [0.774, 0.816] | +0.007 [-0.016, +0.031] undecided |
| opening_ref | 0.997 | 0.997 [0.994, 0.998] | -0.099 [-0.133, -0.075] worse | 0.989 [0.977, 0.997] | -0.185 [-0.207, -0.162] worse |
| one_frame_mlp_ref | 0.910, 0.886, 0.892 | 0.896 [0.858, 0.924] | +0.002 [-0.012, +0.014] undecided | 0.851 [0.824, 0.876] | -0.047 [-0.064, -0.029] worse |

### ground: 92 scenes, 81 with positives, positive rate 0.473

| representation | per seed | mean AUROC [95%] | JEPA − it [95%] | within-scene AUROC [95%] | JEPA − it, within |
|---|---|---|---|---|---|
| raw | 0.987 | 0.987 [0.982, 0.990] | -0.152 [-0.178, -0.126] worse | 0.984 [0.976, 0.987] | -0.143 [-0.171, -0.136] worse |
| random | 0.953, 0.927, 0.948 | 0.943 [0.929, 0.957] | -0.108 [-0.130, -0.088] worse | 0.926 [0.922, 0.943] | -0.084 [-0.127, -0.073] worse |
| jepa | 0.882, 0.801, 0.821 | 0.835 [0.806, 0.862] | – | 0.841 [0.808, 0.850] | – |
| supervised | 0.983, 0.976, 0.975 | 0.978 [0.971, 0.985] | -0.144 [-0.170, -0.119] worse | 0.971 [0.969, 0.979] | -0.129 [-0.168, -0.120] worse |

### rest: 92 scenes, 90 with positives, positive rate 0.578

| representation | per seed | mean AUROC [95%] | JEPA − it [95%] | within-scene AUROC [95%] | JEPA − it, within |
|---|---|---|---|---|---|
| raw | 0.790 | 0.790 [0.768, 0.806] | -0.046 [-0.070, -0.027] worse | 0.786 [0.757, 0.794] | -0.002 [-0.045, +0.012] undecided |
| random | 0.827, 0.853, 0.799 | 0.826 [0.804, 0.846] | -0.081 [-0.114, -0.053] worse | 0.818 [0.802, 0.864] | -0.035 [-0.128, -0.000] worse |
| jepa | 0.747, 0.723, 0.764 | 0.745 [0.706, 0.773] | – | 0.784 [0.720, 0.804] | – |
| supervised | 0.796, 0.824, 0.808 | 0.809 [0.779, 0.831] | -0.064 [-0.084, -0.048] worse | 0.816 [0.790, 0.827] | -0.032 [-0.079, -0.016] worse |

### glue_broken by opening: broken bonds in the bin against all intact bonds

| opening (mm) | broken bonds | scenes | raw | random | jepa | supervised | opening_ref | one_frame_mlp_ref |
|---|---|---|---|---|---|---|---|---|
| 0–1 | 3412 | 46 | 0.633 | 0.525 | 0.594 | 0.547 | 0.935 | 0.618 |
| 1–10 | 10372 | 46 | 0.693 | 0.649 | 0.790 | 0.582 | 1.000 | 0.760 |
| 10–100 | 29476 | 45 | 0.888 | 0.833 | 0.894 | 0.743 | 1.000 | 0.887 |
| 100–inf | 29500 | 44 | 0.993 | 0.955 | 0.974 | 0.857 | 1.000 | 0.986 |

**Gate on rodeo_scenes: pass** (contact against random: better; contact against supervised: better; glue_broken against random: better; glue_broken against supervised: better).
