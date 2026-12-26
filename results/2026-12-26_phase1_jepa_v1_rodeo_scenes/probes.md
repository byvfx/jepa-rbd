| representation | contact AUROC / AP | ground AUROC / AP | glue_broken AUROC / AP | rest AUROC / AP | eff. rank |
|---|---|---|---|---|---|
| raw | 0.685 / 0.013 | 0.987 / 0.980 | 0.896 / 0.941 | 0.787 / 0.781 | 19.0 |
| random | 0.769 / 0.020 | 0.947 / 0.918 | 0.721 / 0.788 | 0.819 / 0.833 | 40.9 |
| jepa | 0.797 / 0.040 | 0.857 / 0.832 | 0.769 / 0.835 | 0.727 / 0.739 | 65.9 |
| supervised | 0.794 / 0.024 | 0.982 / 0.973 | 0.736 / 0.806 | 0.804 / 0.778 | 56.8 |

| next position, one frame | mean error (mm) |
|---|---|
| constant_velocity | 0.813 |
| supervised | 3.666 |
| jepa_target_decode | 5.904 |
| jepa_predicted | 5.992 |

| contact: family (scenes, positive rate) | raw | random | jepa | supervised |
|---|---|---|---|---|
| glued (49, 0.020) | 0.681 | 0.594 | 0.689 | 0.601 |
| joints (14, 0.052) | 0.650 | 0.452 | 0.529 | 0.596 |
| pile (23, 0.002) | 0.802 | 0.710 | 0.833 | 0.751 |
| springs (1, 0.006) | 0.618 | 0.465 | 0.735 | 0.559 |
| stack (3, 0.101) | 0.505 | 0.716 | 0.924 | 0.850 |
| wall (1, 0.076) | 0.797 | 0.722 | 0.925 | 0.823 |

| ground: family (scenes, positive rate) | raw | random | jepa | supervised |
|---|---|---|---|---|
| drop (1, 0.867) | 1.000 | 1.000 | 1.000 | 1.000 |
| glued (49, 0.341) | 0.977 | 0.920 | 0.795 | 0.970 |
| joints (14, 0.070) | 0.996 | 0.994 | 0.963 | 0.997 |
| pile (23, 0.736) | 0.989 | 0.941 | 0.861 | 0.981 |
| springs (1, 0.010) | 1.000 | 1.000 | 0.962 | 1.000 |
| stack (3, 0.062) | 1.000 | 0.998 | 0.936 | 0.999 |
| wall (1, 0.144) | 0.998 | 0.998 | 0.970 | 0.995 |

| glue_broken: family (scenes, positive rate) | raw | random | jepa | supervised |
|---|---|---|---|---|
| glued (49, 0.610) | 0.896 | 0.721 | 0.769 | 0.736 |

| rest: family (scenes, positive rate) | raw | random | jepa | supervised |
|---|---|---|---|---|
| drop (1, 0.733) | 1.000 | 1.000 | 0.500 | 0.750 |
| glued (49, 0.581) | 0.761 | 0.816 | 0.688 | 0.796 |
| joints (14, 0.375) | 0.774 | 0.786 | 0.793 | 0.790 |
| pile (23, 0.570) | 0.832 | 0.876 | 0.770 | 0.814 |
| springs (1, 0.029) | 0.683 | 0.882 | 0.134 | 0.918 |
| stack (3, 0.933) | 0.602 | 0.591 | 0.540 | 0.565 |
| wall (1, 0.933) | 0.707 | 0.829 | 0.579 | 0.623 |

| next position (mm): family | constant_velocity | supervised | jepa_target_decode | jepa_predicted |
|---|---|---|---|---|
| drop | 0.498 | 1.551 | 1.697 | 1.485 |
| glued | 0.717 | 2.874 | 4.890 | 5.004 |
| joints | 1.223 | 4.948 | 8.826 | 8.968 |
| pile | 0.977 | 4.986 | 7.469 | 7.525 |
| springs | 1.760 | 6.735 | 14.163 | 14.584 |
| stack | 0.001 | 0.857 | 2.879 | 2.468 |
| wall | 0.001 | 0.690 | 2.177 | 2.240 |
