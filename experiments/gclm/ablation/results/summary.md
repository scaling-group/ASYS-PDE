| run | cand / qual | best rel L2 | best abs Δβ | cost $ list-price | cost $ recorded + est. capped | out tok | Cluster CPU h | local CPU h | time-cap | starved s (max frac) |
|---|---|---|---|---|---|---|---|---|---|---|
| v0-asys-s0 | 13 / 11 | 1.75e-10 | 1.3e-11 | 36.16 | 27.11 + 5.52 | 548862 | 2.54 | 0.00 | 3 | 0 (0.0%) |
| v0-asys-s1 | 12 / 12 | 1.31e-10 | 1.7e-11 | 27.36 | 21.81 + 1.68 | 433951 | 3.40 | 0.02 | 1 | 0 (0.0%) |
| v0-asys-s2r | 12 / 10 | 1.06e-10 | 2.0e-11 | 30.78 | 18.11 + 6.37 | 360199 | 2.12 | 2.68 | 3 | 0 (0.0%) |
| v0-symbolic-s0 | 13 / 13 | 7.86e-06 | 8.9e-07 | 11.60 | 11.60 + 0.00 | 244271 | 12.64 | 0.00 | 0 | 0 (0.0%) |
| v0-symbolic-s1 | 13 / 13 | 7.26e-06 | 9.6e-07 | 10.06 | 10.06 + 0.00 | 197634 | 13.13 | 0.00 | 0 | 0 (0.0%) |
| v0-symbolic-s2 | 13 / 13 | 3.87e-06 | 3.4e-07 | 9.88 | 9.88 + 0.00 | 183057 | 13.21 | 0.00 | 0 | 0 (0.0%) |
| v1-asys-s0 | 13 / 13 | 4.16e-10 | 8.1e-12 | 34.83 | 25.99 + 5.56 | 494812 | 3.77 | 6.06 | 2 | 0 (0.0%) |
| v1-asys-s1 | 13 / 13 | 1.34e-10 | 1.6e-11 | 27.92 | 16.55 + 6.62 | 332507 | 2.71 | 5.19 | 4 | 0 (0.0%) |
| v1-asys-s2 | 13 / 12 | 1.32e-10 | 1.7e-11 | 34.65 | 21.68 + 8.10 | 430875 | 3.65 | 6.36 | 3 | 0 (0.0%) |
| v1-symbolic-s0 | 13 / 13 | 2.72e-06 | 2.3e-07 | 11.36 | 11.36 + 0.00 | 236993 | 13.37 | 0.03 | 0 | 8 (3.0%) |
| v1-symbolic-s1 | 13 / 13 | 7.25e-06 | 9.6e-07 | 11.54 | 11.54 + 0.00 | 240784 | 13.23 | 0.01 | 0 | 0 (0.0%) |
| v1-symbolic-s2 | 13 / 13 | 7.25e-06 | 9.6e-07 | 9.72 | 9.72 + 0.00 | 197525 | 13.12 | 0.01 | 0 | 0 (0.0%) |

| run | rollout | time cap | agent wall s | paused wall s | starved s | local CPU s | Cluster CPU s | best / lineage |
|---|---|---|---|---|---|---|---|---|
| v0-asys-s0 | 4710_step_1_de3237b7a7ab |  | 1680 | 0 | 0 | 0 | 1170 | lineage |
| v0-asys-s0 | 3821_step_2_88025baef247 |  | 2586 | 0 | 0 | 0 | 907 | lineage |
| v0-asys-s0 | 3821_step_2_a1afd4ebfa60 | yes | 3600 | 0 | 0 | 0 | 0 |  |
| v0-asys-s0 | 1001_step_4_6a968d7b9440 |  | 3195 | 0 | 0 | 0 | 753 | lineage |
| v0-asys-s0 | 1810_step_5_51396514799e | yes | 3600 | 0 | 0 | 0 | 593 |  |
| v0-asys-s0 | 1810_step_5_aeabaf5462e2 |  | 2413 | 0 | 0 | 0 | 1171 | lineage |
| v0-asys-s0 | 2922_step_6_aa5d8f1b71e6 | yes | 3600 | 0 | 0 | 0 | 1145 |  |
| v0-asys-s0 | 2922_step_6_ad48eca960b7 |  | 3064 | 0 | 0 | 0 | 928 | best |
| v0-asys-s1 | 4310_step_1_2520137063ed |  | 434 | 0 | 0 | 0 | 1170 | lineage |
| v0-asys-s1 | 1438_step_2_7545d7dd93d1 |  | 1601 | 0 | 0 | 0 | 1170 | lineage |
| v0-asys-s1 | 0222_step_3_fb341adc180e |  | 1926 | 0 | 0 | 0 | 1171 | lineage |
| v0-asys-s1 | 4941_step_4_cf3d68a9e9ac |  | 2034 | 0 | 0 | 0 | 1131 | lineage |
| v0-asys-s1 | 4348_step_5_3ea3dd314d47 |  | 2943 | 0 | 0 | 0 | 1072 | lineage |
| v0-asys-s1 | 4348_step_5_dd8121d690a9 | yes | 3600 | 0 | 0 | 0 | 1172 |  |
| v0-asys-s1 | 0402_step_6_f034da0a66dd |  | 1487 | 0 | 0 | 0 | 1009 | best |
| v0-asys-s2r | 4712_step_2_afd47c0b67d5 | yes | 3600 | 0 | 0 | 0 | 960 |  |
| v0-asys-s2r | 0725_step_3_cf45899d8663 |  | 1793 | 0 | 0 | 0 | 629 | lineage |
| v0-asys-s2r | 2446_step_4_dd04ab884f75 |  | 1856 | 0 | 0 | 0 | 735 | lineage |
| v0-asys-s2r | 5826_step_5_4f8bb35dc66b |  | 2837 | 0 | 0 | 0 | 1155 | lineage |
| v0-asys-s2r | 5826_step_5_7cde5acd0daa | yes | 3600 | 0 | 0 | 0 | 808 |  |
| v0-asys-s2r | 1941_step_6_5471d36877b5 |  | 3407 | 13242 | 0 | 4007 | 799 | best |
| v0-asys-s2r | 1941_step_6_79aa017443f4 | yes | 3600 | 13267 | 0 | 5639 | 569 |  |
| v0-symbolic-s0 | 4701_step_1_692043c3cef2 |  | 108 | 0 | 0 | 0 | 3730 | lineage |
| v0-symbolic-s0 | 4933_step_2_849723f8e942 |  | 302 | 0 | 0 | 0 | 3598 | lineage |
| v0-symbolic-s0 | 5825_step_4_a3417a5ba93c |  | 266 | 0 | 0 | 0 | 3452 | lineage |
| v0-symbolic-s0 | 1018_step_5_6eb7d9d6a585 |  | 273 | 0 | 0 | 0 | 4105 | best |
| v0-symbolic-s1 | 4702_step_1_b29d0e6a878f |  | 259 | 0 | 0 | 0 | 3967 | lineage |
| v0-symbolic-s1 | 4922_step_2_11c8a4e0de54 |  | 192 | 0 | 0 | 0 | 3637 | lineage |
| v0-symbolic-s1 | 5825_step_4_2d8928e75a47 |  | 166 | 0 | 0 | 0 | 4086 | best |
| v0-symbolic-s2 | 5305_step_1_4cf401d2c46a |  | 140 | 0 | 0 | 0 | 3495 | lineage |
| v0-symbolic-s2 | 5825_step_4_38273a578af9 |  | 219 | 0 | 0 | 0 | 3766 | lineage |
| v0-symbolic-s2 | 1048_step_5_2fd0452c7ceb |  | 243 | 0 | 0 | 0 | 4089 | lineage |
| v0-symbolic-s2 | 3435_step_6_d9953e7c23d8 |  | 151 | 0 | 0 | 2 | 4087 | best |
| v1-asys-s0 | 4723_step_1_739ae61b0a84 |  | 1149 | 208 | 0 | 266 | 1173 |  |
| v1-asys-s0 | 4723_step_1_b948c4367820 |  | 1252 | 361 | 0 | 902 | 1115 | lineage |
| v1-asys-s0 | 2726_step_2_f5443550ee7b | yes | 3600 | 3366 | 0 | 2736 | 1172 |  |
| v1-asys-s0 | 2726_step_2_f65068ac6497 |  | 2984 | 2806 | 0 | 2202 | 1172 | lineage |
| v1-asys-s0 | 5042_step_3_4b6055e25189 |  | 3156 | 2944 | 0 | 2581 | 1172 |  |
| v1-asys-s0 | 5042_step_3_aa7033830b08 |  | 3001 | 2612 | 0 | 2194 | 1031 | lineage |
| v1-asys-s0 | 0436_step_4_0e0be9e0fbbe |  | 2052 | 1932 | 0 | 2184 | 1124 |  |
| v1-asys-s0 | 0436_step_4_13fda4081e2c | yes | 3600 | 3302 | 0 | 2280 | 1171 | lineage |
| v1-asys-s0 | 2450_step_5_cafba38a7fab |  | 2321 | 2072 | 0 | 1605 | 1170 | lineage |
| v1-asys-s0 | 2342_step_6_037618783538 |  | 2591 | 2095 | 0 | 1802 | 1040 | best |
| v1-asys-s0 | 2342_step_6_98a6774bc32e |  | 2823 | 2237 | 0 | 2280 | 1069 |  |
| v1-asys-s1 | 4932_step_1_fda6e07f9e62 |  | 1002 | 743 | 0 | 619 | 720 | lineage |
| v1-asys-s1 | 1923_step_2_18d74dd64105 | yes | 3600 | 2225 | 0 | 3069 | 660 |  |
| v1-asys-s1 | 1923_step_2_d003f130ea35 |  | 2127 | 1997 | 0 | 1728 | 1171 | lineage |
| v1-asys-s1 | 3139_step_3_23abb32dc375 | yes | 3600 | 319 | 0 | 2767 | 703 | lineage |
| v1-asys-s1 | 3139_step_3_ce49aaef801f | yes | 3600 | 3357 | 0 | 3005 | 796 |  |
| v1-asys-s1 | 4551_step_4_26929c55de9d | yes | 3600 | 0 | 0 | 2019 | 599 |  |
| v1-asys-s1 | 4551_step_4_32e246c4d26f |  | 508 | 0 | 0 | 176 | 477 | lineage |
| v1-asys-s1 | 5703_step_5_4ec7f84838d9 |  | 2740 | 2146 | 0 | 1203 | 1078 |  |
| v1-asys-s1 | 5703_step_5_6917200f9966 |  | 1980 | 1415 | 0 | 1264 | 542 |  |
| v1-asys-s1 | 0957_step_6_5329a4bbda6f |  | 2230 | 10 | 0 | 1797 | 834 | best |
| v1-asys-s2 | 5043_step_1_7782274e81f7 |  | 2655 | 2275 | 0 | 2222 | 1172 | lineage |
| v1-asys-s2 | 5514_step_2_2c9e6f155980 |  | 1422 | 1042 | 0 | 988 | 1081 |  |
| v1-asys-s2 | 5514_step_2_93da590af1ad |  | 3533 | 2839 | 0 | 2688 | 767 |  |
| v1-asys-s2 | 0226_step_3_d2161ed8abc0 | yes | 3600 | 3355 | 0 | 3736 | 1170 |  |
| v1-asys-s2 | 0226_step_3_e6e5b9a0dd0f |  | 3173 | 2296 | 0 | 2681 | 1116 | lineage |
| v1-asys-s2 | 2237_step_4_2ea158dad762 |  | 2223 | 1982 | 0 | 1599 | 883 | lineage |
| v1-asys-s2 | 2237_step_4_b9ddc1bbb23f |  | 2830 | 2553 | 0 | 2380 | 1170 |  |
| v1-asys-s2 | 2958_step_5_90d98f6eda00 | yes | 3600 | 0 | 0 | 2088 | 1165 |  |
| v1-asys-s2 | 2958_step_5_f63d6eff8c8a | yes | 3600 | 3195 | 0 | 3252 | 1164 | lineage |
| v1-asys-s2 | 5011_step_6_38e3ed0a2226 |  | 894 | 697 | 0 | 628 | 1115 | best |
| v1-symbolic-s0 | 4852_step_1_3db9cc8dba32 |  | 134 | 0 | 0 | 2 | 4074 | lineage |
| v1-symbolic-s0 | 0031_step_2_cd07a1df7e03 |  | 262 | 8 | 8 | 3 | 4065 | lineage |
| v1-symbolic-s0 | 1917_step_3_a163d60438b5 |  | 206 | 0 | 0 | 2 | 4080 | lineage |
| v1-symbolic-s0 | 5800_step_5_7997cffccb0b |  | 411 | 0 | 0 | 12 | 4055 | best |
| v1-symbolic-s1 | 4751_step_1_cb65b46435f5 |  | 130 | 0 | 0 | 2 | 4072 | lineage |
| v1-symbolic-s1 | 5924_step_2_08b8cc65ab7a |  | 427 | 0 | 0 | 4 | 4060 | lineage |
| v1-symbolic-s1 | 2059_step_3_af7493023f3c |  | 211 | 0 | 0 | 3 | 4037 | lineage |
| v1-symbolic-s1 | 3514_step_4_4e2e2ce50818 |  | 220 | 0 | 0 | 3 | 3940 | best |
| v1-symbolic-s2 | 4058_step_1_6c03413fc15e |  | 155 | 0 | 0 | 2 | 3775 | lineage |
| v1-symbolic-s2 | 0230_step_2_1eb4423afbef |  | 193 | 0 | 0 | 2 | 3744 | lineage |
| v1-symbolic-s2 | 1104_step_3_c8128ab8dc4f |  | 161 | 0 | 0 | 2 | 3664 | lineage |
| v1-symbolic-s2 | 1912_step_4_f809a8893897 |  | 110 | 0 | 0 | 1 | 3992 | best |

price fit for capped rollouts: {"usd_per_mtok": {"input_tokens": 40.458, "output_tokens": 19.794, "cache_read_tokens": 0.2, "cache_creation_tokens": 8.188}, "rollouts": 126, "max_rel_error": 0.13}
