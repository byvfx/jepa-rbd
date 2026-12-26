| representation | contact AUROC / AP | ground AUROC / AP | glue_broken AUROC / AP | rest AUROC / AP | eff. rank |
|---|---|---|---|---|---|
| raw | 0.822 / 0.190 | 0.992 / 0.987 | 0.840 / 0.598 | 0.800 / 0.926 | 18.4 |
| random | 0.812 / 0.180 | 0.982 / 0.963 | 0.915 / 0.761 | 0.878 / 0.957 | 39.0 |
| jepa | 0.864 / 0.294 | 0.936 / 0.908 | 0.774 / 0.671 | 0.872 / 0.963 | 71.8 |
| supervised | 0.855 / 0.274 | 0.993 / 0.987 | 0.903 / 0.724 | 0.889 / 0.964 | 51.3 |

| next position, one frame | mean error (mm) |
|---|---|
| constant_velocity | 0.436 |
| supervised | 1.598 |
| jepa_target_decode | 2.993 |
| jepa_predicted | 2.938 |
