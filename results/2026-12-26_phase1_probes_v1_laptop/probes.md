| representation | contact AUROC / AP | ground AUROC / AP | glue_broken AUROC / AP | rest AUROC / AP | eff. rank |
|---|---|---|---|---|---|
| raw | 0.822 / 0.190 | 0.992 / 0.987 | 0.840 / 0.598 | 0.800 / 0.926 | 18.7 |
| random | 0.812 / 0.180 | 0.982 / 0.963 | 0.915 / 0.761 | 0.878 / 0.957 | 39.9 |
| jepa | 0.864 / 0.294 | 0.936 / 0.908 | 0.774 / 0.671 | 0.872 / 0.963 | 73.1 |
| supervised | 0.855 / 0.274 | 0.993 / 0.987 | 0.903 / 0.724 | 0.889 / 0.964 | 51.6 |

| next position, one frame | mean error (mm) |
|---|---|
| constant_velocity | 0.436 |
| supervised | 1.598 |
| jepa_target_decode | 2.993 |
| jepa_predicted | 2.938 |

| contact: family (scenes, positive rate) | raw | random | jepa | supervised |
|---|---|---|---|---|
| drop (16, 0.000) | – | – | – | – |
| glued (31, 0.010) | 0.603 | 0.586 | 0.663 | 0.491 |
| pile (29, 0.012) | 0.730 | 0.652 | 0.688 | 0.666 |
| springs (10, 0.002) | 0.580 | 0.524 | 0.609 | 0.795 |
| stack (47, 0.211) | 0.523 | 0.512 | 0.680 | 0.780 |
| wall (23, 0.151) | 0.694 | 0.562 | 0.744 | 0.663 |

| ground: family (scenes, positive rate) | raw | random | jepa | supervised |
|---|---|---|---|---|
| drop (16, 0.840) | 0.950 | 0.891 | 0.885 | 0.982 |
| glued (31, 0.432) | 0.980 | 0.957 | 0.869 | 0.981 |
| pile (29, 0.837) | 0.989 | 0.956 | 0.891 | 0.984 |
| springs (10, 0.000) | – | – | – | – |
| stack (47, 0.145) | 0.995 | 0.992 | 0.954 | 0.995 |
| wall (23, 0.232) | 0.993 | 0.990 | 0.841 | 0.991 |

| glue_broken: family (scenes, positive rate) | raw | random | jepa | supervised |
|---|---|---|---|---|
| glued (31, 0.129) | 0.840 | 0.915 | 0.774 | 0.903 |

| rest: family (scenes, positive rate) | raw | random | jepa | supervised |
|---|---|---|---|---|
| drop (16, 0.762) | 0.773 | 0.830 | 0.837 | 0.880 |
| glued (31, 0.765) | 0.725 | 0.843 | 0.849 | 0.847 |
| pile (29, 0.757) | 0.794 | 0.902 | 0.847 | 0.921 |
| springs (10, 0.372) | 0.692 | 0.779 | 0.736 | 0.874 |
| stack (47, 0.896) | 0.671 | 0.714 | 0.727 | 0.695 |
| wall (23, 0.989) | 0.735 | 0.788 | 0.911 | 0.776 |

| next position (mm): family | constant_velocity | supervised | jepa_target_decode | jepa_predicted |
|---|---|---|---|---|
| drop | 0.703 | 2.374 | 3.550 | 3.533 |
| glued | 0.499 | 1.592 | 2.744 | 2.701 |
| pile | 0.653 | 2.259 | 3.661 | 3.567 |
| springs | 1.060 | 4.344 | 8.169 | 8.266 |
| stack | 0.215 | 0.985 | 2.166 | 2.163 |
| wall | 0.144 | 0.778 | 2.306 | 2.207 |
