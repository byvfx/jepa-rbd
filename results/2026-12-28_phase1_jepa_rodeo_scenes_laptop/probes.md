| representation | contact AUROC / AP | ground AUROC / AP | glue_broken AUROC / AP | rest AUROC / AP | eff. rank |
|---|---|---|---|---|---|
| raw | 0.692 / 0.013 | 0.987 / 0.981 | 0.891 / 0.942 | 0.790 / 0.784 | 19.0 |
| random | 0.785 / 0.022 | 0.953 / 0.923 | 0.805 / 0.874 | 0.827 / 0.831 | 40.9 |
| jepa | 0.825 / 0.029 | 0.882 / 0.852 | 0.890 / 0.936 | 0.747 / 0.757 | 67.0 |
| supervised | 0.792 / 0.022 | 0.983 / 0.973 | 0.733 / 0.779 | 0.796 / 0.801 | 58.7 |

| next position, one frame | mean error (mm) |
|---|---|
| constant_velocity | 0.813 |
| supervised | 3.603 |
| jepa_target_decode | 6.117 |
| jepa_predicted | 6.277 |

| contact: family (scenes, positive rate) | raw | random | jepa | supervised |
|---|---|---|---|---|
| glued (49, 0.020) | 0.709 | 0.624 | 0.725 | 0.619 |
| joints (14, 0.052) | 0.600 | 0.471 | 0.605 | 0.612 |
| pile (23, 0.002) | 0.803 | 0.707 | 0.833 | 0.760 |
| springs (1, 0.006) | 0.649 | 0.658 | 0.427 | 0.714 |
| stack (3, 0.101) | 0.310 | 0.684 | 0.861 | 0.860 |
| wall (1, 0.076) | 0.793 | 0.633 | 0.915 | 0.810 |

| ground: family (scenes, positive rate) | raw | random | jepa | supervised |
|---|---|---|---|---|
| drop (1, 0.867) | 1.000 | 1.000 | 1.000 | 1.000 |
| glued (49, 0.341) | 0.976 | 0.935 | 0.832 | 0.974 |
| joints (14, 0.070) | 0.996 | 0.989 | 0.941 | 0.996 |
| pile (23, 0.736) | 0.990 | 0.927 | 0.878 | 0.980 |
| springs (1, 0.010) | 1.000 | 0.990 | 0.798 | 0.990 |
| stack (3, 0.062) | 1.000 | 0.999 | 0.999 | 0.999 |
| wall (1, 0.144) | 0.999 | 0.998 | 0.969 | 0.996 |

| glue_broken: family (scenes, positive rate) | raw | random | jepa | supervised |
|---|---|---|---|---|
| glued (49, 0.610) | 0.891 | 0.805 | 0.890 | 0.733 |

| rest: family (scenes, positive rate) | raw | random | jepa | supervised |
|---|---|---|---|---|
| drop (1, 0.733) | 1.000 | 1.000 | 1.000 | 1.000 |
| glued (49, 0.581) | 0.772 | 0.813 | 0.721 | 0.741 |
| joints (14, 0.375) | 0.774 | 0.793 | 0.730 | 0.787 |
| pile (23, 0.570) | 0.825 | 0.862 | 0.768 | 0.856 |
| springs (1, 0.029) | 0.709 | 0.961 | 0.036 | 0.967 |
| stack (3, 0.933) | 0.576 | 0.591 | 0.556 | 0.540 |
| wall (1, 0.933) | 0.677 | 0.849 | 0.623 | 0.656 |

| next position (mm): family | constant_velocity | supervised | jepa_target_decode | jepa_predicted |
|---|---|---|---|---|
| drop | 0.498 | 1.582 | 3.143 | 2.875 |
| glued | 0.717 | 3.076 | 5.113 | 5.318 |
| joints | 1.223 | 5.250 | 9.387 | 9.334 |
| pile | 0.977 | 4.464 | 7.644 | 7.740 |
| springs | 1.760 | 6.306 | 13.414 | 13.957 |
| stack | 0.001 | 0.926 | 2.694 | 3.239 |
| wall | 0.001 | 0.894 | 2.852 | 2.706 |
