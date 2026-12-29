# Phase 1 audit: readouts, averaging, depth, copy baselines

NVIDIA RTX 4000 Ada Generation Laptop GPU; 3 training seeds a model; 10000 resamples of whole scenes; 4043 s. Config `configs/phase1_audit.yaml`; the claims and how they are judged were written there before this run.

Check: `sum_prod` gives the gate check's per-seed AUROCs again, largest difference 3.4e-08.

## Claims

| claim | outcome | comparisons (a − b, mean of seeds [95%]) |
|---|---|---|
| **C1_the_gate_readout_hides_pair_information**: The raw inputs read contacts and broken glue better once the readout has a difference term. | **holds** | own, contact, pooled: raw (sum_absdiff_prod) − raw (sum_prod) = +0.162 [+0.136, +0.188] better; expected better: as expected<br>own, glue_broken, pooled: raw (sum_absdiff_prod) − raw (sum_prod) = +0.126 [+0.066, +0.193] better; expected better: as expected |
| **C2_the_contact_lead_depends_on_the_readout**: With the difference term the JEPA no longer beats the random encoder or the supervised model on contacts. | **holds** | own, contact, pooled: jepa − random (sum_absdiff_prod) = -0.017 [-0.030, -0.005] worse; expected not_better: as expected<br>own, contact, pooled: jepa − supervised (sum_absdiff_prod) = -0.009 [-0.024, +0.005] undecided; expected not_better: as expected |
| **C3_the_gate_fails_on_glue_under_the_wider_readout_too**: With the difference term the JEPA is still worse than the supervised model on broken glue. | **holds** | own, glue_broken, pooled: jepa − supervised (sum_absdiff_prod) = -0.073 [-0.137, -0.014] worse; expected worse: as expected |
| **C4_no_encoder_beats_its_own_inputs_on_pair_labels**: With the difference term the raw inputs read contacts and broken glue better than every encoder's latents. | **holds** | own, contact, pooled: raw − random (sum_absdiff_prod) = +0.056 [+0.035, +0.079] better; expected better: as expected<br>own, contact, pooled: raw − jepa (sum_absdiff_prod) = +0.073 [+0.051, +0.099] better; expected better: as expected<br>own, contact, pooled: raw − supervised (sum_absdiff_prod) = +0.064 [+0.046, +0.085] better; expected better: as expected<br>own, glue_broken, pooled: raw − random (sum_absdiff_prod) = +0.109 [+0.029, +0.202] better; expected better: as expected<br>own, glue_broken, pooled: raw − jepa (sum_absdiff_prod) = +0.151 [+0.058, +0.261] better; expected better: as expected<br>own, glue_broken, pooled: raw − supervised (sum_absdiff_prod) = +0.078 [+0.018, +0.144] better; expected better: as expected |
| **C5_per_scene_the_supervised_model_leads_on_contacts_with_the_gate_readout**: The JEPA's contact lead is in the pooling. One vote a scene, the supervised model is ahead with the gate's own readout. | **holds** | own, contact, per_scene: jepa − supervised (sum_prod) = -0.053 [-0.086, -0.020] worse; expected worse: as expected |
| **C6_the_jepa_loses_ground_contact_with_depth**: Ground contact is read better from the JEPA's body embedding than from its final latent. | **holds** | own, ground, pooled: jepa@0 − jepa (sum_prod) = +0.064 [+0.050, +0.080] better; expected better: as expected |
| **C7_reading_the_online_encoder_does_not_change_the_gate**: Read from the JEPA's online encoder instead of its EMA target, the gate comes out the same (worse than supervised on glue, not better on contacts). | **holds** | own, glue_broken, pooled: jepa_online − supervised (sum_prod) = -0.094 [-0.157, -0.027] worse; expected worse: as expected<br>own, contact, pooled: jepa_online − supervised (sum_prod) = +0.018 [-0.005, +0.041] undecided; expected not_better: as expected |
| **C8_the_one_step_target_is_close_to_a_copy**: Repeating the current latent leaves under 5% of the target's variance, the predictor removes under 10% of what is left, and zeroing the action costs under 1%. | **holds** | seed 0: repeat explains 0.9826 of the variance (as expected); predictor / repeat 0.962 [0.945, 0.980] (as expected); no action / predictor 1.0023 [1.0015, 1.0033] (as expected)<br>seed 1: repeat explains 0.9817 of the variance (as expected); predictor / repeat 0.960 [0.940, 0.982] (as expected); no action / predictor 1.0020 [1.0013, 1.0028] (as expected)<br>seed 2: repeat explains 0.9796 of the variance (as expected); predictor / repeat 0.953 [0.936, 0.971] (as expected); no action / predictor 1.0019 [1.0013, 1.0027] (as expected) |

## Open comparisons (not seen before this run)

- rodeo_scenes, contact, pooled: jepa − random (sum_absdiff_prod) = -0.002 [-0.015, +0.015] undecided
- rodeo_scenes, contact, pooled: jepa − supervised (sum_absdiff_prod) = +0.016 [-0.019, +0.031] undecided
- rodeo_scenes, glue_broken, pooled: jepa − random (sum_absdiff_prod) = +0.016 [+0.004, +0.027] better
- rodeo_scenes, glue_broken, pooled: jepa − supervised (sum_absdiff_prod) = +0.028 [+0.015, +0.040] better
- rodeo_scenes, contact, pooled: raw − jepa (sum_absdiff_prod) = +0.101 [+0.080, +0.175] better
- rodeo_scenes, glue_broken, pooled: raw − jepa (sum_absdiff_prod) = +0.059 [+0.042, +0.082] better
- own, contact, per_scene: jepa − supervised (sum_absdiff_prod) = -0.029 [-0.052, -0.006] worse
- own, glue_broken, per_scene: jepa − supervised (sum_absdiff_prod) = -0.033 [-0.065, -0.007] worse
- own, glue_broken, pooled: jepa − random (sum_absdiff_prod) = -0.042 [-0.092, +0.012] undecided
- own, rest, pooled: jepa@0 − jepa (sum_prod) = +0.010 [-0.009, +0.030] undecided
- own, contact, pooled: supervised@0 − supervised (sum_prod) = +0.024 [+0.006, +0.042] better
- own, glue_broken, pooled: supervised@0 − supervised (sum_prod) = -0.069 [-0.131, -0.004] worse

## One-step training against doing nothing (val: 200 scenes, 24000 transitions)

JEPA: mean squared error to the next frame's target latent, per latent component. `repeat` is the target encoder's latent of the current frame.

| seed | target variance | bodies | predictor | action zeroed | repeat | predictor / repeat [95%] | action zeroed / predictor [95%] |
|---|---|---|---|---|---|---|---|
| 0 | 0.840 | all (259320) | 0.01405 | 0.01408 | 0.01460 | 0.962 [0.945, 0.980] | 1.0023 [1.0015, 1.0033] |
| 0 | 0.840 | kicked (302) | 0.18099 | 0.20827 | 0.21042 | 0.860 [0.831, 0.891] | 1.1507 [1.1105, 1.1913] |
| 0 | 0.840 | moving (52868) | 0.04635 | 0.04638 | 0.05311 | 0.873 [0.858, 0.888] | 1.0005 [1.0002, 1.0008] |
| 0 | 0.840 | slow (206452) | 0.00578 | 0.00581 | 0.00474 | 1.218 [1.162, 1.297] | 1.0062 [1.0039, 1.0089] |
| 1 | 0.838 | all (259320) | 0.01474 | 0.01477 | 0.01536 | 0.960 [0.940, 0.982] | 1.0020 [1.0013, 1.0028] |
| 1 | 0.838 | kicked (302) | 0.19068 | 0.21518 | 0.21641 | 0.881 [0.859, 0.904] | 1.1284 [1.1001, 1.1569] |
| 1 | 0.838 | moving (52868) | 0.04877 | 0.04880 | 0.05589 | 0.873 [0.856, 0.889] | 1.0005 [1.0002, 1.0008] |
| 1 | 0.838 | slow (206452) | 0.00603 | 0.00606 | 0.00498 | 1.210 [1.149, 1.290] | 1.0051 [1.0034, 1.0071] |
| 2 | 0.839 | all (259320) | 0.01632 | 0.01635 | 0.01713 | 0.953 [0.936, 0.971] | 1.0019 [1.0013, 1.0027] |
| 2 | 0.839 | kicked (302) | 0.21630 | 0.24258 | 0.24544 | 0.881 [0.859, 0.906] | 1.1215 [1.0937, 1.1484] |
| 2 | 0.839 | moving (52868) | 0.05353 | 0.05355 | 0.06194 | 0.864 [0.848, 0.881] | 1.0004 [1.0002, 1.0006] |
| 2 | 0.839 | slow (206452) | 0.00679 | 0.00683 | 0.00565 | 1.202 [1.151, 1.268] | 1.0050 [1.0034, 1.0071] |

Supervised model: its training loss beside predicting no change, and each feature group's share of the loss.

| seed | model loss | no-change loss | model / no change [95%] | position: share of no-change, of model | A: share of no-change, of model | v: share of no-change, of model | w: share of no-change, of model |
|---|---|---|---|---|---|---|---|
| 0 | 0.00580 | 0.00797 | 0.729 [0.711, 0.744] | 0.000, 0.000 | 0.024, 0.018 | 0.038, 0.031 | 0.938, 0.951 |
| 1 | 0.00585 | 0.00797 | 0.735 [0.716, 0.751] | 0.000, 0.000 | 0.024, 0.019 | 0.038, 0.031 | 0.938, 0.950 |
| 2 | 0.00585 | 0.00797 | 0.735 [0.717, 0.751] | 0.000, 0.000 | 0.024, 0.019 | 0.038, 0.031 | 0.938, 0.950 |

## own (`data/phase0_v2/test`)

### contact: 193 scenes, 131 with positives, positive rate 0.056

AUROC, pooled, mean of seeds [95%]:

| representation | sum_prod (gate) | absdiff_prod | sum_absdiff_prod |
|---|---|---|---|
| raw | 0.799 [0.770, 0.828] | 0.957 [0.947, 0.965] | 0.962 [0.953, 0.969] |
| random | 0.791 [0.753, 0.826] | 0.905 [0.879, 0.928] | 0.906 [0.879, 0.929] |
| jepa | 0.835 [0.803, 0.865] | 0.845 [0.815, 0.873] | 0.889 [0.859, 0.914] |
| supervised | 0.817 [0.787, 0.846] | 0.893 [0.871, 0.913] | 0.897 [0.873, 0.917] |

AUROC, one vote a scene, mean of seeds [95%]:

| representation | sum_prod (gate) | absdiff_prod | sum_absdiff_prod |
|---|---|---|---|
| raw | 0.617 [0.578, 0.654] | 0.934 [0.913, 0.951] | 0.932 [0.910, 0.950] |
| random | 0.569 [0.538, 0.598] | 0.827 [0.795, 0.858] | 0.829 [0.796, 0.860] |
| jepa | 0.642 [0.606, 0.677] | 0.733 [0.698, 0.768] | 0.762 [0.726, 0.796] |
| supervised | 0.695 [0.662, 0.725] | 0.787 [0.750, 0.820] | 0.791 [0.754, 0.824] |

JEPA − other and raw − other under each readout (pooled; one vote a scene):

| a − b | readout | pooled [95%] | one vote a scene [95%] |
|---|---|---|---|
| jepa − raw | sum_prod | +0.035 [+0.012, +0.059] better | +0.025 [-0.016, +0.064] undecided |
| jepa − random | sum_prod | +0.044 [+0.021, +0.070] better | +0.073 [+0.041, +0.104] better |
| jepa − supervised | sum_prod | +0.018 [-0.006, +0.041] undecided | -0.053 [-0.086, -0.020] worse |
| raw − random | sum_prod | +0.008 [-0.010, +0.027] undecided | +0.049 [+0.012, +0.085] better |
| raw − supervised | sum_prod | -0.018 [-0.038, +0.002] undecided | -0.077 [-0.122, -0.033] worse |
| jepa − raw | absdiff_prod | -0.111 [-0.137, -0.087] worse | -0.201 [-0.235, -0.167] worse |
| jepa − random | absdiff_prod | -0.059 [-0.079, -0.042] worse | -0.094 [-0.119, -0.071] worse |
| jepa − supervised | absdiff_prod | -0.048 [-0.068, -0.029] worse | -0.053 [-0.077, -0.029] worse |
| raw − random | absdiff_prod | +0.052 [+0.030, +0.075] better | +0.107 [+0.077, +0.138] better |
| raw − supervised | absdiff_prod | +0.063 [+0.045, +0.083] better | +0.147 [+0.117, +0.181] better |
| jepa − raw | sum_absdiff_prod | -0.073 [-0.099, -0.051] worse | -0.170 [-0.204, -0.137] worse |
| jepa − random | sum_absdiff_prod | -0.017 [-0.030, -0.005] worse | -0.068 [-0.091, -0.046] worse |
| jepa − supervised | sum_absdiff_prod | -0.009 [-0.024, +0.005] undecided | -0.029 [-0.052, -0.006] worse |
| raw − random | sum_absdiff_prod | +0.056 [+0.035, +0.079] better | +0.103 [+0.071, +0.135] better |
| raw − supervised | sum_absdiff_prod | +0.064 [+0.046, +0.085] better | +0.142 [+0.110, +0.176] better |

The same representation, readout − `sum_prod` (pooled):

| representation | absdiff_prod | sum_absdiff_prod |
|---|---|---|
| raw | +0.157 [+0.130, +0.185] better | +0.162 [+0.136, +0.188] better |
| random | +0.114 [+0.083, +0.150] better | +0.115 [+0.084, +0.150] better |
| jepa | +0.011 [-0.008, +0.030] undecided | +0.054 [+0.040, +0.069] better |
| supervised | +0.076 [+0.053, +0.102] better | +0.080 [+0.058, +0.105] better |

By depth, `sum_prod`: pooled / one vote a scene; in brackets layer − final latent, pooled, with its verdict:

| read after | random | jepa | supervised |
|---|---|---|---|
| 0 blocks | 0.821 / 0.685 (+0.030 better) | 0.833 / 0.711 (-0.002 undecided) | 0.841 / 0.742 (+0.024 better) |
| 1 blocks | 0.797 / 0.602 (+0.006 better) | 0.833 / 0.656 (-0.001 undecided) | 0.832 / 0.692 (+0.015 better) |
| 2 blocks | 0.796 / 0.579 (+0.005 better) | 0.823 / 0.648 (-0.012 worse) | 0.827 / 0.696 (+0.010 better) |
| 3 blocks | 0.793 / 0.573 (+0.002 undecided) | 0.835 / 0.645 (-0.000 undecided) | 0.827 / 0.700 (+0.009 better) |
| final latent | 0.791 / 0.569 | 0.835 / 0.642 | 0.817 / 0.695 |
| final, online encoder | – | 0.835 / 0.643 (+0.001 undecided) | – |

### glue_broken: 63 scenes, 28 with positives, positive rate 0.266

AUROC, pooled, mean of seeds [95%]:

| representation | sum_prod (gate) | absdiff_prod | sum_absdiff_prod |
|---|---|---|---|
| raw | 0.813 [0.708, 0.899] | 0.943 [0.907, 0.971] | 0.940 [0.896, 0.971] |
| random | 0.771 [0.631, 0.893] | 0.820 [0.692, 0.927] | 0.830 [0.700, 0.936] |
| jepa | 0.737 [0.604, 0.853] | 0.769 [0.613, 0.894] | 0.788 [0.640, 0.905] |
| supervised | 0.831 [0.715, 0.933] | 0.860 [0.751, 0.946] | 0.862 [0.756, 0.947] |

AUROC, one vote a scene, mean of seeds [95%]:

| representation | sum_prod (gate) | absdiff_prod | sum_absdiff_prod |
|---|---|---|---|
| raw | 0.802 [0.728, 0.868] | 0.925 [0.883, 0.962] | 0.902 [0.830, 0.956] |
| random | 0.729 [0.659, 0.798] | 0.851 [0.799, 0.898] | 0.858 [0.802, 0.908] |
| jepa | 0.728 [0.654, 0.799] | 0.780 [0.714, 0.842] | 0.795 [0.726, 0.859] |
| supervised | 0.772 [0.700, 0.841] | 0.826 [0.758, 0.888] | 0.829 [0.763, 0.890] |

JEPA − other and raw − other under each readout (pooled; one vote a scene):

| a − b | readout | pooled [95%] | one vote a scene [95%] |
|---|---|---|---|
| jepa − raw | sum_prod | -0.077 [-0.138, -0.013] worse | -0.074 [-0.128, -0.021] worse |
| jepa − random | sum_prod | -0.034 [-0.078, +0.010] undecided | -0.001 [-0.040, +0.039] undecided |
| jepa − supervised | sum_prod | -0.094 [-0.159, -0.025] worse | -0.044 [-0.076, -0.014] worse |
| raw − random | sum_prod | +0.042 [-0.015, +0.101] undecided | +0.073 [+0.026, +0.121] better |
| raw − supervised | sum_prod | -0.018 [-0.075, +0.049] undecided | +0.030 [-0.012, +0.074] undecided |
| jepa − raw | absdiff_prod | -0.174 [-0.306, -0.069] worse | -0.145 [-0.201, -0.096] worse |
| jepa − random | absdiff_prod | -0.051 [-0.109, +0.009] undecided | -0.071 [-0.129, -0.021] worse |
| jepa − supervised | absdiff_prod | -0.091 [-0.159, -0.027] worse | -0.046 [-0.090, -0.005] worse |
| raw − random | absdiff_prod | +0.123 [+0.030, +0.229] better | +0.074 [+0.041, +0.110] better |
| raw − supervised | absdiff_prod | +0.083 [+0.017, +0.166] better | +0.099 [+0.059, +0.146] better |
| jepa − raw | sum_absdiff_prod | -0.151 [-0.261, -0.058] worse | -0.107 [-0.166, -0.046] worse |
| jepa − random | sum_absdiff_prod | -0.042 [-0.092, +0.012] undecided | -0.063 [-0.115, -0.018] worse |
| jepa − supervised | sum_absdiff_prod | -0.073 [-0.137, -0.014] worse | -0.033 [-0.065, -0.007] worse |
| raw − random | sum_absdiff_prod | +0.109 [+0.029, +0.202] better | +0.044 [-0.014, +0.092] undecided |
| raw − supervised | sum_absdiff_prod | +0.078 [+0.018, +0.144] better | +0.073 [+0.022, +0.122] better |

The same representation, readout − `sum_prod` (pooled):

| representation | absdiff_prod | sum_absdiff_prod |
|---|---|---|
| raw | +0.130 [+0.058, +0.213] better | +0.126 [+0.066, +0.193] better |
| random | +0.049 [+0.024, +0.079] better | +0.060 [+0.029, +0.098] better |
| jepa | +0.032 [-0.014, +0.081] undecided | +0.052 [+0.019, +0.087] better |
| supervised | +0.029 [-0.001, +0.071] undecided | +0.031 [+0.006, +0.066] better |

By depth, `sum_prod`: pooled / one vote a scene; in brackets layer − final latent, pooled, with its verdict:

| read after | random | jepa | supervised |
|---|---|---|---|
| 0 blocks | 0.763 / 0.787 (-0.008 undecided) | 0.757 / 0.780 (+0.020 undecided) | 0.762 / 0.785 (-0.069 worse) |
| 1 blocks | 0.798 / 0.743 (+0.027 better) | 0.753 / 0.738 (+0.016 undecided) | 0.823 / 0.773 (-0.008 undecided) |
| 2 blocks | 0.788 / 0.725 (+0.017 undecided) | 0.759 / 0.731 (+0.023 undecided) | 0.826 / 0.770 (-0.005 undecided) |
| 3 blocks | 0.767 / 0.744 (-0.004 undecided) | 0.728 / 0.708 (-0.008 undecided) | 0.831 / 0.763 (-0.000 undecided) |
| final latent | 0.771 / 0.729 | 0.737 / 0.728 | 0.831 / 0.772 |
| final, online encoder | – | 0.737 / 0.729 (+0.000 undecided) | – |

### ground: 200 scenes, 180 with positives, positive rate 0.448

AUROC, pooled, mean of seeds [95%]:

| representation | sum_prod (gate) |
|---|---|
| raw | 0.988 [0.984, 0.992] |
| random | 0.977 [0.970, 0.982] |
| jepa | 0.923 [0.905, 0.938] |
| supervised | 0.988 [0.984, 0.991] |

AUROC, one vote a scene, mean of seeds [95%]:

| representation | sum_prod (gate) |
|---|---|
| raw | 0.987 [0.982, 0.991] |
| random | 0.970 [0.961, 0.978] |
| jepa | 0.920 [0.907, 0.933] |
| supervised | 0.983 [0.978, 0.988] |

JEPA − other and raw − other under each readout (pooled; one vote a scene):

| a − b | readout | pooled [95%] | one vote a scene [95%] |
|---|---|---|---|
| jepa − raw | sum_prod | -0.066 [-0.082, -0.051] worse | -0.067 [-0.078, -0.056] worse |
| jepa − random | sum_prod | -0.054 [-0.068, -0.041] worse | -0.050 [-0.060, -0.040] worse |
| jepa − supervised | sum_prod | -0.065 [-0.081, -0.051] worse | -0.063 [-0.074, -0.052] worse |
| raw − random | sum_prod | +0.012 [+0.007, +0.017] better | +0.017 [+0.011, +0.024] better |
| raw − supervised | sum_prod | +0.001 [-0.001, +0.003] undecided | +0.004 [+0.001, +0.007] better |

By depth, `sum_prod`: pooled / one vote a scene; in brackets layer − final latent, pooled, with its verdict:

| read after | random | jepa | supervised |
|---|---|---|---|
| 0 blocks | 0.987 / 0.984 (+0.011 better) | 0.986 / 0.983 (+0.064 better) | 0.989 / 0.989 (+0.001 undecided) |
| 1 blocks | 0.981 / 0.977 (+0.004 better) | 0.949 / 0.943 (+0.027 better) | 0.989 / 0.985 (+0.001 better) |
| 2 blocks | 0.979 / 0.975 (+0.002 better) | 0.937 / 0.928 (+0.014 better) | 0.988 / 0.985 (+0.001 better) |
| 3 blocks | 0.978 / 0.973 (+0.002 better) | 0.935 / 0.928 (+0.012 better) | 0.988 / 0.984 (+0.001 better) |
| final latent | 0.977 / 0.970 | 0.923 / 0.920 | 0.988 / 0.983 |
| final, online encoder | – | 0.922 / 0.920 (-0.001 worse) | – |

### rest: 200 scenes, 200 with positives, positive rate 0.789

AUROC, pooled, mean of seeds [95%]:

| representation | sum_prod (gate) |
|---|---|
| raw | 0.805 [0.774, 0.835] |
| random | 0.872 [0.847, 0.897] |
| jepa | 0.848 [0.814, 0.876] |
| supervised | 0.890 [0.870, 0.909] |

AUROC, one vote a scene, mean of seeds [95%]:

| representation | sum_prod (gate) |
|---|---|
| raw | 0.755 [0.734, 0.775] |
| random | 0.835 [0.814, 0.855] |
| jepa | 0.791 [0.772, 0.810] |
| supervised | 0.854 [0.836, 0.871] |

JEPA − other and raw − other under each readout (pooled; one vote a scene):

| a − b | readout | pooled [95%] | one vote a scene [95%] |
|---|---|---|---|
| jepa − raw | sum_prod | +0.042 [+0.015, +0.066] better | +0.036 [+0.020, +0.053] better |
| jepa − random | sum_prod | -0.025 [-0.045, -0.007] worse | -0.044 [-0.057, -0.029] worse |
| jepa − supervised | sum_prod | -0.043 [-0.064, -0.024] worse | -0.063 [-0.076, -0.049] worse |
| raw − random | sum_prod | -0.067 [-0.083, -0.051] worse | -0.080 [-0.093, -0.066] worse |
| raw − supervised | sum_prod | -0.085 [-0.106, -0.066] worse | -0.099 [-0.114, -0.084] worse |

By depth, `sum_prod`: pooled / one vote a scene; in brackets layer − final latent, pooled, with its verdict:

| read after | random | jepa | supervised |
|---|---|---|---|
| 0 blocks | 0.856 / 0.824 (-0.016 worse) | 0.857 / 0.819 (+0.010 undecided) | 0.853 / 0.821 (-0.037 worse) |
| 1 blocks | 0.888 / 0.838 (+0.016 better) | 0.870 / 0.820 (+0.022 better) | 0.889 / 0.850 (-0.001 undecided) |
| 2 blocks | 0.878 / 0.832 (+0.006 better) | 0.866 / 0.812 (+0.019 better) | 0.887 / 0.846 (-0.003 undecided) |
| 3 blocks | 0.877 / 0.833 (+0.005 better) | 0.858 / 0.805 (+0.010 better) | 0.885 / 0.847 (-0.005 worse) |
| final latent | 0.872 / 0.835 | 0.848 / 0.791 | 0.890 / 0.854 |
| final, online encoder | – | 0.848 / 0.792 (+0.001 better) | – |

## rodeo_scenes (`data/rodeo_scenes/rodeo_scenes`)

### contact: 91 scenes, 85 with positives, positive rate 0.008

AUROC, pooled, mean of seeds [95%]:

| representation | sum_prod (gate) | absdiff_prod | sum_absdiff_prod |
|---|---|---|---|
| raw | 0.692 [0.684, 0.746] | 0.974 [0.949, 0.984] | 0.978 [0.955, 0.986] |
| random | 0.775 [0.658, 0.800] | 0.874 [0.772, 0.908] | 0.879 [0.775, 0.912] |
| jepa | 0.825 [0.739, 0.850] | 0.863 [0.768, 0.894] | 0.877 [0.783, 0.906] |
| supervised | 0.783 [0.672, 0.806] | 0.859 [0.790, 0.875] | 0.861 [0.791, 0.878] |

AUROC, one vote a scene, mean of seeds [95%]:

| representation | sum_prod (gate) | absdiff_prod | sum_absdiff_prod |
|---|---|---|---|
| raw | 0.734 [0.704, 0.761] | 0.947 [0.935, 0.958] | 0.952 [0.940, 0.962] |
| random | 0.616 [0.591, 0.637] | 0.761 [0.720, 0.801] | 0.765 [0.725, 0.804] |
| jepa | 0.698 [0.674, 0.719] | 0.752 [0.727, 0.775] | 0.769 [0.744, 0.792] |
| supervised | 0.618 [0.586, 0.647] | 0.757 [0.728, 0.782] | 0.757 [0.727, 0.784] |

JEPA − other and raw − other under each readout (pooled; one vote a scene):

| a − b | readout | pooled [95%] | one vote a scene [95%] |
|---|---|---|---|
| jepa − raw | sum_prod | +0.133 [+0.012, +0.152] better | -0.036 [-0.071, +0.000] undecided |
| jepa − random | sum_prod | +0.050 [+0.044, +0.086] better | +0.082 [+0.061, +0.105] better |
| jepa − supervised | sum_prod | +0.042 [+0.033, +0.080] better | +0.080 [+0.051, +0.111] better |
| raw − random | sum_prod | -0.083 [-0.103, +0.070] undecided | +0.118 [+0.085, +0.150] better |
| raw − supervised | sum_prod | -0.091 [-0.111, +0.056] undecided | +0.116 [+0.078, +0.155] better |
| jepa − raw | absdiff_prod | -0.111 [-0.184, -0.090] worse | -0.195 [-0.214, -0.178] worse |
| jepa − random | absdiff_prod | -0.011 [-0.026, +0.001] undecided | -0.009 [-0.035, +0.017] undecided |
| jepa − supervised | absdiff_prod | +0.005 [-0.029, +0.020] undecided | -0.005 [-0.024, +0.019] undecided |
| raw − random | absdiff_prod | +0.100 [+0.075, +0.179] better | +0.186 [+0.154, +0.218] better |
| raw − supervised | absdiff_prod | +0.116 [+0.106, +0.162] better | +0.190 [+0.169, +0.216] better |
| jepa − raw | sum_absdiff_prod | -0.101 [-0.175, -0.080] worse | -0.182 [-0.204, -0.165] worse |
| jepa − random | sum_absdiff_prod | -0.002 [-0.015, +0.015] undecided | +0.004 [-0.019, +0.028] undecided |
| jepa − supervised | sum_absdiff_prod | +0.016 [-0.019, +0.031] undecided | +0.012 [-0.008, +0.037] undecided |
| raw − random | sum_absdiff_prod | +0.099 [+0.074, +0.181] better | +0.187 [+0.156, +0.218] better |
| raw − supervised | sum_absdiff_prod | +0.117 [+0.107, +0.166] better | +0.194 [+0.171, +0.222] better |

The same representation, readout − `sum_prod` (pooled):

| representation | absdiff_prod | sum_absdiff_prod |
|---|---|---|
| raw | +0.282 [+0.212, +0.291] better | +0.286 [+0.218, +0.294] better |
| random | +0.099 [+0.080, +0.142] better | +0.104 [+0.087, +0.144] better |
| jepa | +0.038 [+0.012, +0.051] better | +0.052 [+0.034, +0.061] better |
| supervised | +0.076 [+0.067, +0.124] better | +0.078 [+0.070, +0.126] better |

By depth, `sum_prod`: pooled / one vote a scene; in brackets layer − final latent, pooled, with its verdict:

| read after | random | jepa | supervised |
|---|---|---|---|
| 0 blocks | 0.808 / 0.727 (+0.034 better) | 0.815 / 0.772 (-0.010 undecided) | 0.808 / 0.771 (+0.026 better) |
| 1 blocks | 0.797 / 0.605 (+0.023 undecided) | 0.818 / 0.716 (-0.008 undecided) | 0.780 / 0.642 (-0.003 undecided) |
| 2 blocks | 0.790 / 0.616 (+0.015 undecided) | 0.768 / 0.707 (-0.057 worse) | 0.790 / 0.634 (+0.007 better) |
| 3 blocks | 0.772 / 0.593 (-0.003 worse) | 0.787 / 0.683 (-0.038 worse) | 0.785 / 0.634 (+0.003 better) |
| final latent | 0.775 / 0.616 | 0.825 / 0.698 | 0.783 / 0.618 |
| final, online encoder | – | 0.827 / 0.700 (+0.002 better) | – |

### glue_broken: 49 scenes, 46 with positives, positive rate 0.610

AUROC, pooled, mean of seeds [95%]:

| representation | sum_prod (gate) | absdiff_prod | sum_absdiff_prod |
|---|---|---|---|
| raw | 0.891 [0.861, 0.911] | 0.958 [0.939, 0.972] | 0.978 [0.965, 0.987] |
| random | 0.842 [0.797, 0.878] | 0.900 [0.865, 0.927] | 0.903 [0.866, 0.931] |
| jepa | 0.898 [0.862, 0.923] | 0.883 [0.856, 0.904] | 0.919 [0.888, 0.942] |
| supervised | 0.757 [0.704, 0.810] | 0.892 [0.860, 0.917] | 0.891 [0.858, 0.918] |

AUROC, one vote a scene, mean of seeds [95%]:

| representation | sum_prod (gate) | absdiff_prod | sum_absdiff_prod |
|---|---|---|---|
| raw | 0.861 [0.845, 0.876] | 0.950 [0.938, 0.961] | 0.965 [0.952, 0.975] |
| random | 0.770 [0.746, 0.794] | 0.901 [0.886, 0.915] | 0.911 [0.898, 0.923] |
| jepa | 0.801 [0.775, 0.827] | 0.857 [0.836, 0.877] | 0.872 [0.851, 0.893] |
| supervised | 0.787 [0.763, 0.808] | 0.902 [0.893, 0.910] | 0.906 [0.897, 0.915] |

JEPA − other and raw − other under each readout (pooled; one vote a scene):

| a − b | readout | pooled [95%] | one vote a scene [95%] |
|---|---|---|---|
| jepa − raw | sum_prod | +0.007 [-0.012, +0.019] undecided | -0.060 [-0.082, -0.039] worse |
| jepa − random | sum_prod | +0.056 [+0.036, +0.076] better | +0.031 [+0.012, +0.049] better |
| jepa − supervised | sum_prod | +0.140 [+0.097, +0.182] better | +0.014 [-0.005, +0.033] undecided |
| raw − random | sum_prod | +0.049 [+0.026, +0.075] better | +0.091 [+0.065, +0.116] better |
| raw − supervised | sum_prod | +0.134 [+0.087, +0.180] better | +0.074 [+0.051, +0.097] better |
| jepa − raw | absdiff_prod | -0.075 [-0.091, -0.062] worse | -0.094 [-0.109, -0.079] worse |
| jepa − random | absdiff_prod | -0.017 [-0.032, -0.002] worse | -0.044 [-0.055, -0.033] worse |
| jepa − supervised | absdiff_prod | -0.009 [-0.025, +0.006] undecided | -0.045 [-0.061, -0.029] worse |
| raw − random | absdiff_prod | +0.058 [+0.041, +0.077] better | +0.049 [+0.039, +0.061] better |
| raw − supervised | absdiff_prod | +0.066 [+0.050, +0.084] better | +0.049 [+0.039, +0.058] better |
| jepa − raw | sum_absdiff_prod | -0.059 [-0.082, -0.042] worse | -0.092 [-0.109, -0.077] worse |
| jepa − random | sum_absdiff_prod | +0.016 [+0.004, +0.027] better | -0.039 [-0.052, -0.026] worse |
| jepa − supervised | sum_absdiff_prod | +0.028 [+0.015, +0.040] better | -0.034 [-0.049, -0.019] worse |
| raw − random | sum_absdiff_prod | +0.075 [+0.052, +0.103] better | +0.054 [+0.045, +0.063] better |
| raw − supervised | sum_absdiff_prod | +0.087 [+0.065, +0.113] better | +0.058 [+0.049, +0.067] better |

The same representation, readout − `sum_prod` (pooled):

| representation | absdiff_prod | sum_absdiff_prod |
|---|---|---|
| raw | +0.067 [+0.055, +0.082] better | +0.087 [+0.072, +0.109] better |
| random | +0.058 [+0.044, +0.075] better | +0.061 [+0.046, +0.080] better |
| jepa | -0.015 [-0.027, -0.000] worse | +0.021 [+0.015, +0.030] better |
| supervised | +0.135 [+0.098, +0.173] better | +0.134 [+0.098, +0.171] better |

By depth, `sum_prod`: pooled / one vote a scene; in brackets layer − final latent, pooled, with its verdict:

| read after | random | jepa | supervised |
|---|---|---|---|
| 0 blocks | 0.882 / 0.848 (+0.040 better) | 0.875 / 0.828 (-0.022 worse) | 0.916 / 0.882 (+0.159 better) |
| 1 blocks | 0.825 / 0.793 (-0.016 worse) | 0.808 / 0.789 (-0.089 worse) | 0.765 / 0.786 (+0.007 better) |
| 2 blocks | 0.831 / 0.783 (-0.010 worse) | 0.829 / 0.778 (-0.069 worse) | 0.742 / 0.768 (-0.015 worse) |
| 3 blocks | 0.811 / 0.776 (-0.030 worse) | 0.859 / 0.744 (-0.038 worse) | 0.743 / 0.761 (-0.014 worse) |
| final latent | 0.842 / 0.770 | 0.898 / 0.801 | 0.757 / 0.787 |
| final, online encoder | – | 0.901 / 0.806 (+0.003 better) | – |

### ground: 92 scenes, 81 with positives, positive rate 0.473

AUROC, pooled, mean of seeds [95%]:

| representation | sum_prod (gate) |
|---|---|
| raw | 0.987 [0.982, 0.990] |
| random | 0.943 [0.929, 0.957] |
| jepa | 0.835 [0.806, 0.862] |
| supervised | 0.978 [0.971, 0.985] |

AUROC, one vote a scene, mean of seeds [95%]:

| representation | sum_prod (gate) |
|---|---|
| raw | 0.982 [0.978, 0.986] |
| random | 0.948 [0.940, 0.956] |
| jepa | 0.829 [0.805, 0.853] |
| supervised | 0.976 [0.968, 0.982] |

JEPA − other and raw − other under each readout (pooled; one vote a scene):

| a − b | readout | pooled [95%] | one vote a scene [95%] |
|---|---|---|---|
| jepa − raw | sum_prod | -0.152 [-0.178, -0.126] worse | -0.153 [-0.177, -0.130] worse |
| jepa − random | sum_prod | -0.108 [-0.130, -0.088] worse | -0.119 [-0.140, -0.099] worse |
| jepa − supervised | sum_prod | -0.144 [-0.170, -0.119] worse | -0.147 [-0.172, -0.123] worse |
| raw − random | sum_prod | +0.044 [+0.033, +0.054] better | +0.034 [+0.029, +0.040] better |
| raw − supervised | sum_prod | +0.009 [+0.004, +0.013] better | +0.006 [+0.002, +0.014] better |

By depth, `sum_prod`: pooled / one vote a scene; in brackets layer − final latent, pooled, with its verdict:

| read after | random | jepa | supervised |
|---|---|---|---|
| 0 blocks | 0.978 / 0.972 (+0.035 better) | 0.971 / 0.966 (+0.137 better) | 0.988 / 0.984 (+0.010 better) |
| 1 blocks | 0.950 / 0.958 (+0.007 better) | 0.864 / 0.903 (+0.030 better) | 0.981 / 0.981 (+0.003 better) |
| 2 blocks | 0.947 / 0.951 (+0.004 better) | 0.804 / 0.868 (-0.030 worse) | 0.979 / 0.979 (+0.001 undecided) |
| 3 blocks | 0.944 / 0.949 (+0.002 undecided) | 0.799 / 0.839 (-0.035 worse) | 0.979 / 0.978 (+0.001 undecided) |
| final latent | 0.943 / 0.948 | 0.835 / 0.829 | 0.978 / 0.976 |
| final, online encoder | – | 0.835 / 0.830 (+0.000 undecided) | – |

### rest: 92 scenes, 90 with positives, positive rate 0.578

AUROC, pooled, mean of seeds [95%]:

| representation | sum_prod (gate) |
|---|---|
| raw | 0.790 [0.768, 0.806] |
| random | 0.826 [0.804, 0.846] |
| jepa | 0.745 [0.706, 0.773] |
| supervised | 0.809 [0.779, 0.831] |

AUROC, one vote a scene, mean of seeds [95%]:

| representation | sum_prod (gate) |
|---|---|
| raw | 0.746 [0.724, 0.768] |
| random | 0.823 [0.798, 0.845] |
| jepa | 0.691 [0.663, 0.718] |
| supervised | 0.765 [0.739, 0.790] |

JEPA − other and raw − other under each readout (pooled; one vote a scene):

| a − b | readout | pooled [95%] | one vote a scene [95%] |
|---|---|---|---|
| jepa − raw | sum_prod | -0.046 [-0.070, -0.027] worse | -0.055 [-0.073, -0.038] worse |
| jepa − random | sum_prod | -0.081 [-0.114, -0.053] worse | -0.132 [-0.156, -0.108] worse |
| jepa − supervised | sum_prod | -0.064 [-0.084, -0.048] worse | -0.074 [-0.093, -0.055] worse |
| raw − random | sum_prod | -0.036 [-0.060, -0.012] worse | -0.077 [-0.094, -0.059] worse |
| raw − supervised | sum_prod | -0.019 [-0.037, +0.000] undecided | -0.019 [-0.033, -0.005] worse |

By depth, `sum_prod`: pooled / one vote a scene; in brackets layer − final latent, pooled, with its verdict:

| read after | random | jepa | supervised |
|---|---|---|---|
| 0 blocks | 0.809 / 0.790 (-0.017 undecided) | 0.812 / 0.792 (+0.067 better) | 0.807 / 0.779 (-0.002 undecided) |
| 1 blocks | 0.850 / 0.837 (+0.024 better) | 0.780 / 0.746 (+0.036 better) | 0.807 / 0.769 (-0.002 undecided) |
| 2 blocks | 0.824 / 0.819 (-0.002 undecided) | 0.780 / 0.744 (+0.035 better) | 0.802 / 0.764 (-0.007 worse) |
| 3 blocks | 0.831 / 0.825 (+0.005 better) | 0.768 / 0.723 (+0.023 better) | 0.801 / 0.755 (-0.008 worse) |
| final latent | 0.826 / 0.823 | 0.745 / 0.691 | 0.809 / 0.765 |
| final, online encoder | – | 0.746 / 0.689 (+0.001 better) | – |
