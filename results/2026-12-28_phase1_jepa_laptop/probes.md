| representation | contact AUROC / AP | ground AUROC / AP | glue_broken AUROC / AP | rest AUROC / AP | eff. rank |
|---|---|---|---|---|---|
| raw | 0.799 / 0.158 | 0.988 / 0.983 | 0.813 / 0.718 | 0.805 / 0.915 | 18.8 |
| random | 0.791 / 0.146 | 0.975 / 0.960 | 0.794 / 0.629 | 0.878 / 0.952 | 39.2 |
| jepa | 0.830 / 0.233 | 0.915 / 0.881 | 0.713 / 0.569 | 0.862 / 0.951 | 73.3 |
| supervised | 0.824 / 0.209 | 0.989 / 0.982 | 0.803 / 0.713 | 0.898 / 0.959 | 53.3 |

| next position, one frame | mean error (mm) |
|---|---|
| constant_velocity | 0.501 |
| supervised | 1.738 |
| jepa_target_decode | 3.605 |
| jepa_predicted | 3.537 |

| contact: family (scenes, positive rate) | raw | random | jepa | supervised |
|---|---|---|---|---|
| drop (20, 0.000) | – | – | – | – |
| glued (63, 0.022) | 0.657 | 0.663 | 0.668 | 0.676 |
| pile (31, 0.012) | 0.691 | 0.652 | 0.674 | 0.683 |
| springs (18, 0.002) | 0.608 | 0.536 | 0.639 | 0.943 |
| stack (43, 0.215) | 0.507 | 0.494 | 0.633 | 0.780 |
| wall (25, 0.143) | 0.669 | 0.528 | 0.715 | 0.619 |

| ground: family (scenes, positive rate) | raw | random | jepa | supervised |
|---|---|---|---|---|
| drop (20, 0.841) | 0.957 | 0.907 | 0.883 | 0.969 |
| glued (63, 0.463) | 0.974 | 0.946 | 0.831 | 0.972 |
| pile (31, 0.842) | 0.991 | 0.967 | 0.919 | 0.991 |
| springs (18, 0.000) | – | – | – | – |
| stack (43, 0.147) | 0.995 | 0.991 | 0.924 | 0.995 |
| wall (25, 0.223) | 0.993 | 0.990 | 0.863 | 0.991 |

| glue_broken: family (scenes, positive rate) | raw | random | jepa | supervised |
|---|---|---|---|---|
| glued (63, 0.266) | 0.813 | 0.794 | 0.713 | 0.803 |

| rest: family (scenes, positive rate) | raw | random | jepa | supervised |
|---|---|---|---|---|
| drop (20, 0.768) | 0.758 | 0.830 | 0.835 | 0.855 |
| glued (63, 0.730) | 0.755 | 0.830 | 0.814 | 0.888 |
| pile (31, 0.755) | 0.788 | 0.902 | 0.841 | 0.911 |
| springs (18, 0.380) | 0.702 | 0.843 | 0.819 | 0.916 |
| stack (43, 0.901) | 0.688 | 0.768 | 0.786 | 0.748 |
| wall (25, 0.987) | 0.647 | 0.687 | 0.726 | 0.760 |

| next position (mm): family | constant_velocity | supervised | jepa_target_decode | jepa_predicted |
|---|---|---|---|---|
| drop | 0.701 | 2.084 | 3.810 | 3.770 |
| glued | 0.613 | 1.851 | 3.457 | 3.418 |
| pile | 0.615 | 2.238 | 4.028 | 3.935 |
| springs | 1.079 | 4.376 | 8.017 | 8.023 |
| stack | 0.216 | 0.927 | 2.754 | 2.648 |
| wall | 0.150 | 0.748 | 2.898 | 2.807 |
