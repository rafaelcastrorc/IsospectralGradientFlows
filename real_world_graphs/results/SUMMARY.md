# Real-world graphs: summary tables

## Datasets and symmetry (isomorphic pairs)

| set     |   positives |   n_min |   n_median |   n_max |   asymmetric_% |   median_log10_aut |   max_log10_aut |   vertices_in_nontrivial_orbits_% |   wl_discrete_% |   wl_merges_non_orbit_vertices_% |   simple_spectrum_% |
|:--------|------------:|--------:|-----------:|--------:|---------------:|-------------------:|----------------:|----------------------------------:|----------------:|---------------------------------:|--------------------:|
| nci     |         500 |       8 |         23 |      51 |           10   |                0.6 |             5.8 |                              52.3 |            10   |                                0 |                25.4 |
| polymer |         500 |      10 |         93 |     256 |           11.6 |                1.8 |            30   |                              26.7 |            11.6 |                                0 |                 4.6 |

## Clean (main's stored results, reference weights): % exact match, median ms per pair

| method                                        |   nci |   polymer |   nci_median_ms |   polymer_median_ms |
|:----------------------------------------------|------:|----------:|----------------:|--------------------:|
| proximal_coset_flow                           | 100   |     100   |            22   |               151.8 |
| individualizing_coset_flow                    | 100   |     100   |            24.3 |               143   |
| coset_projected_flow                          |  99.4 |     100   |            25.9 |               148.4 |
| spectral_two_start_learned_flow               |  95.4 |      71.2 |             3.4 |                20.1 |
| double_bracket_flow_matching                  |  91   |      76.6 |            10.6 |                41.4 |
| schrodinger_bridge_faq                        |  87.8 |      34.6 |            16.7 |               220.4 |
| learned_flow_with_recovery                    |  64.6 |      11   |             2.1 |                 6.6 |
| recovery_network                              |  28   |       4.2 |             0.1 |                 0.4 |
| spectral_score_network                        |  83.2 |      91.4 |             0.3 |                 1.9 |
| spectral_score_network_anchor_search          | 100   |     100   |             1.3 |                 3.7 |
| anchor_supervised_score_network_anchor_search | 100   |      99.6 |             1.3 |                 3.2 |
| brockett_fixed_flow                           |   0.2 |       0   |             0.4 |                 1.6 |
| spectral                                      |  49   |      77.8 |             0.3 |                 1.5 |
| spectral_anchor_search                        | 100   |      99.6 |             0.5 |                 2.6 |
| grampa                                        |  37.8 |      36   |             0.1 |                 0.9 |
| faq_10_starts                                 |  28.8 |       2.8 |             4.5 |                44.3 |
| faq_spectral                                  |  73.2 |      92.4 |             0.6 |                 2.5 |
| faq_convex                                    |  84.4 |      89   |            11.5 |               561.3 |
| klus_sahai_4096                               | 100   |      97.4 |             0.3 |                 6.3 |
| nauty                                         | 100   |     100   |             0.1 |                 0.4 |
| anchor_supervised_score_network               |  79.4 |      87.4 |             0.3 |                 1.7 |
| assignment_flow                               |  78.2 |      91.6 |             4.3 |                14.9 |
| assignment_support                            |  74.2 |      91.2 |             4   |                11.9 |
| bliss                                         | 100   |     100   |             0.1 |                 0.2 |
| faq_uniform                                   |  12.8 |       0.4 |             0.5 |                 4.5 |
| individualization_only                        | 100   |     100   |             1.3 |                 6.5 |
| klus_sahai_32                                 |  94.8 |      57.8 |             0.3 |                 5.4 |
| nonnegative_fixed_flow                        |   0.2 |       0   |             0.4 |                 1.5 |
| quadratic_cayley_flow                         |  58.6 |      34   |            23.3 |                77.3 |
| robust_cayley_flow                            |  77   |      50.2 |            30.6 |                83.1 |
| schrodinger_bridge                            |  87.2 |      34.4 |            16   |               220.3 |
| schrodinger_bridge_1_step                     |  43.2 |      14.2 |             0.3 |                 3   |
| schrodinger_bridge_1_step_faq                 |  71.2 |      26.2 |             1.2 |                 6.7 |
| spectral_any_spectra                          |  49   |      77.8 |             0.2 |                 1.5 |
| spectral_normalized                           |  50   |      79.6 |             0.3 |                 1.9 |
| spectral_scores                               |  50   |      79.6 |             0.3 |                 1.9 |

## Clean: % exact match by size

| method                                        |   ('nci', '<=32') |   ('nci', '33-64') |   ('polymer', '<=32') |   ('polymer', '33-64') |   ('polymer', '65-128') |   ('polymer', '129-256') |
|:----------------------------------------------|------------------:|-------------------:|----------------------:|-----------------------:|------------------------:|-------------------------:|
| proximal_coset_flow                           |             100   |              100   |                 100   |                  100   |                   100   |                    100   |
| individualizing_coset_flow                    |             100   |              100   |                 100   |                  100   |                   100   |                    100   |
| coset_projected_flow                          |              99.5 |               99.1 |                 100   |                  100   |                   100   |                    100   |
| spectral_two_start_learned_flow               |              97.4 |               88   |                  97.1 |                   96.9 |                    82.2 |                     32.5 |
| double_bracket_flow_matching                  |              93.6 |               81.5 |                  97.1 |                   93.8 |                    87.4 |                     45.6 |
| schrodinger_bridge_faq                        |              91.3 |               75   |                 100   |                   72.9 |                    19   |                      0   |
| learned_flow_with_recovery                    |              74   |               30.6 |                  64.3 |                    8.3 |                     1.1 |                      0   |
| recovery_network                              |              34.4 |                4.6 |                  30   |                    0   |                     0   |                      0   |
| spectral_score_network                        |              88.8 |               63   |                  95.7 |                   92.7 |                    94.3 |                     85.6 |
| spectral_score_network_anchor_search          |             100   |              100   |                 100   |                  100   |                   100   |                    100   |
| anchor_supervised_score_network_anchor_search |             100   |              100   |                 100   |                  100   |                   100   |                     98.8 |
| brockett_fixed_flow                           |               0.3 |                0   |                   0   |                    0   |                     0   |                      0   |
| spectral                                      |              50   |               45.4 |                  60   |                   71.9 |                    84.5 |                     81.9 |
| spectral_anchor_search                        |             100   |              100   |                 100   |                  100   |                   100   |                     98.8 |
| grampa                                        |              40.1 |               29.6 |                  70   |                   54.2 |                    31   |                     15.6 |
| faq_10_starts                                 |              36.5 |                0.9 |                  20   |                    0   |                     0   |                      0   |
| faq_spectral                                  |              75.5 |               64.8 |                  92.9 |                   86.5 |                    96.6 |                     91.2 |
| faq_convex                                    |              87.5 |               73.1 |                  92.9 |                   96.9 |                    98.9 |                     71.9 |
| klus_sahai_4096                               |             100   |              100   |                 100   |                  100   |                   100   |                     91.9 |
| nauty                                         |             100   |              100   |                 100   |                  100   |                   100   |                    100   |
| anchor_supervised_score_network               |              85.5 |               57.4 |                  91.4 |                   91.7 |                    93.7 |                     76.2 |
| assignment_flow                               |              79.8 |               72.2 |                  78.6 |                   90.6 |                    94.8 |                     94.4 |
| assignment_support                            |              75.3 |               70.4 |                  74.3 |                   89.6 |                    96.6 |                     93.8 |
| bliss                                         |             100   |              100   |                 100   |                  100   |                   100   |                    100   |
| faq_uniform                                   |              16.3 |                0   |                   2.9 |                    0   |                     0   |                      0   |
| individualization_only                        |             100   |              100   |                 100   |                  100   |                   100   |                    100   |
| klus_sahai_32                                 |              98   |               83.3 |                  92.9 |                   82.3 |                    53.4 |                     32.5 |
| nonnegative_fixed_flow                        |               0.3 |                0   |                   0   |                    0   |                     0   |                      0   |
| quadratic_cayley_flow                         |              61.2 |               49.1 |                  67.1 |                   62.5 |                    34.5 |                      1.9 |
| robust_cayley_flow                            |              81.4 |               61.1 |                  82.9 |                   81.2 |                    52.3 |                     15   |
| schrodinger_bridge                            |              90.8 |               74.1 |                 100   |                   72.9 |                    18.4 |                      0   |
| schrodinger_bridge_1_step                     |              46.9 |               29.6 |                  70   |                   20.8 |                     1.1 |                      0   |
| schrodinger_bridge_1_step_faq                 |              76.5 |               51.9 |                  82.9 |                   52.1 |                    13.2 |                      0   |
| spectral_any_spectra                          |              50   |               45.4 |                  60   |                   71.9 |                    84.5 |                     81.9 |
| spectral_normalized                           |              51   |               46.3 |                  68.6 |                   77.1 |                    85.1 |                     80   |
| spectral_scores                               |              51   |               46.3 |                  68.6 |                   77.1 |                    85.1 |                     80   |

## Clean: % exact match, asymmetric vs symmetric graphs

| method                                        |   ('nci', 'asymmetric') |   ('nci', 'symmetric') |   ('polymer', 'asymmetric') |   ('polymer', 'symmetric') |
|:----------------------------------------------|------------------------:|-----------------------:|----------------------------:|---------------------------:|
| proximal_coset_flow                           |                     100 |                  100   |                       100   |                      100   |
| individualizing_coset_flow                    |                     100 |                  100   |                       100   |                      100   |
| coset_projected_flow                          |                     100 |                   99.3 |                       100   |                      100   |
| spectral_two_start_learned_flow               |                     100 |                   94.9 |                       100   |                       67.4 |
| double_bracket_flow_matching                  |                     100 |                   90   |                       100   |                       73.5 |
| schrodinger_bridge_faq                        |                      94 |                   87.1 |                        62.1 |                       31   |
| learned_flow_with_recovery                    |                      56 |                   65.6 |                        24.1 |                        9.3 |
| recovery_network                              |                      48 |                   25.8 |                        17.2 |                        2.5 |
| spectral_score_network                        |                      98 |                   81.6 |                       100   |                       90.3 |
| spectral_score_network_anchor_search          |                     100 |                  100   |                       100   |                      100   |
| anchor_supervised_score_network_anchor_search |                     100 |                  100   |                       100   |                       99.5 |
| brockett_fixed_flow                           |                       0 |                    0.2 |                         0   |                        0   |
| spectral                                      |                      90 |                   44.4 |                        82.8 |                       77.1 |
| spectral_anchor_search                        |                     100 |                  100   |                       100   |                       99.5 |
| grampa                                        |                     100 |                   30.9 |                       100   |                       27.6 |
| faq_10_starts                                 |                      26 |                   29.1 |                         6.9 |                        2.3 |
| faq_spectral                                  |                      94 |                   70.9 |                        94.8 |                       92.1 |
| faq_convex                                    |                     100 |                   82.7 |                        98.3 |                       87.8 |
| klus_sahai_4096                               |                     100 |                  100   |                       100   |                       97.1 |
| nauty                                         |                     100 |                  100   |                       100   |                      100   |
| anchor_supervised_score_network               |                      94 |                   77.8 |                        98.3 |                       86   |
| assignment_flow                               |                      90 |                   76.9 |                        89.7 |                       91.9 |
| assignment_support                            |                      88 |                   72.7 |                        87.9 |                       91.6 |
| bliss                                         |                     100 |                  100   |                       100   |                      100   |
| faq_uniform                                   |                       8 |                   13.3 |                         1.7 |                        0.2 |
| individualization_only                        |                     100 |                  100   |                       100   |                      100   |
| klus_sahai_32                                 |                     100 |                   94.2 |                       100   |                       52.3 |
| nonnegative_fixed_flow                        |                       0 |                    0.2 |                         0   |                        0   |
| quadratic_cayley_flow                         |                      70 |                   57.3 |                        67.2 |                       29.6 |
| robust_cayley_flow                            |                      84 |                   76.2 |                        86.2 |                       45.5 |
| schrodinger_bridge                            |                      94 |                   86.4 |                        62.1 |                       30.8 |
| schrodinger_bridge_1_step                     |                      92 |                   37.8 |                        43.1 |                       10.4 |
| schrodinger_bridge_1_step_faq                 |                      94 |                   68.7 |                        56.9 |                       22.2 |
| spectral_any_spectra                          |                      90 |                   44.4 |                        82.8 |                       77.1 |
| spectral_normalized                           |                      82 |                   46.4 |                        89.7 |                       78.3 |
| spectral_scores                               |                      82 |                   46.4 |                        89.7 |                       78.3 |

## Known hard graphs (CFI, Latin square SRG) and larger NCI molecules: % exact match

| method                                        |   cfi |   latin_square |   molecular_nci |
|:----------------------------------------------|------:|---------------:|----------------:|
| proximal_coset_flow                           |  25   |            0   |           100   |
| individualizing_coset_flow                    | 100   |           37.5 |           100   |
| coset_projected_flow                          |   0   |            0   |           100   |
| spectral_two_start_learned_flow               |   0   |            0   |            97   |
| double_bracket_flow_matching                  |   0   |            0   |            89.9 |
| schrodinger_bridge_faq                        |   0   |            0   |            97   |
| learned_flow_with_recovery                    |   0   |            0   |            85.8 |
| recovery_network                              |   0   |            0   |            43.8 |
| spectral_score_network                        |   0   |            0   |            86.4 |
| spectral_score_network_anchor_search          |  75   |            0   |           100   |
| anchor_supervised_score_network_anchor_search |  75   |            0   |           100   |
| brockett_fixed_flow                           |   0   |            0   |             0.6 |
| spectral                                      |   0   |            0   |            49.7 |
| spectral_anchor_search                        |  62.5 |            0   |           100   |
| grampa                                        |   0   |            0   |            41.4 |
| faq_10_starts                                 |   0   |            0   |            56.2 |
| faq_spectral                                  |   0   |            0   |            73.4 |
| faq_convex                                    |   0   |            0   |            89.9 |
| klus_sahai_4096                               |  87.5 |           37.5 |           100   |
| nauty                                         | 100   |          100   |           100   |
| anchor_supervised_score_network               |   0   |            0   |            78.1 |
| assignment_flow                               |   0   |            0   |            78.7 |
| assignment_support                            |   0   |            0   |            74.6 |
| bliss                                         | 100   |          100   |           100   |
| faq_uniform                                   |   0   |            0   |            18.9 |
| individualization_only                        | 100   |            0   |           100   |
| klus_sahai_32                                 |   0   |            0   |            98.2 |
| nonnegative_fixed_flow                        |   0   |            0   |             0.6 |
| quadratic_cayley_flow                         |   0   |            0   |            55.6 |
| robust_cayley_flow                            |   0   |            0   |            76.3 |
| schrodinger_bridge                            |   0   |            0   |            97   |
| schrodinger_bridge_1_step                     |   0   |            0   |            50.3 |
| schrodinger_bridge_1_step_faq                 |   0   |            0   |            82.2 |
| spectral_any_spectra                          |   0   |            0   |            49.7 |
| spectral_normalized                           |   0   |            0   |            52.1 |
| spectral_scores                               |   0   |            0   |            52.1 |

## Known hard graphs: pairs and sizes

| family        |   size |   min |   max |
|:--------------|-------:|------:|------:|
| cfi           |      8 |   120 |   160 |
| latin_square  |      8 |    49 |    64 |
| molecular_nci |    169 |     5 |    51 |

## Noise: % correct

| method                                        |   ('polymer', '1 swap') |   ('polymer', '2%') |   ('polymer', '5%') |   ('polymer', '10%') |   ('polymer', '20%') |   ('nci', '1 swap') |   ('nci', '2%') |   ('nci', '5%') |   ('nci', '10%') |   ('nci', '20%') |
|:----------------------------------------------|------------------------:|--------------------:|--------------------:|---------------------:|---------------------:|--------------------:|----------------:|----------------:|-----------------:|-----------------:|
| anchor_supervised_score_network               |                     3.8 |                 2.2 |                 1   |                  0.2 |                  0   |                11.2 |            12.2 |            11.8 |              4.4 |              0.2 |
| anchor_supervised_score_network_anchor_search |                     3.8 |                 2.2 |                 1   |                  0.2 |                  0   |                11.2 |            12.2 |            11.8 |              4.4 |              0.2 |
| assignment_flow                               |                     6.8 |                 3.4 |                 1.4 |                  0.4 |                  0   |                10.6 |            16.2 |            11.4 |              4.8 |              0.6 |
| assignment_support                            |                     6.6 |                 3.4 |                 1.2 |                  0.2 |                  0   |                 8.2 |            10.8 |             7.2 |              3.4 |              0.6 |
| bliss                                         |                     0   |                 0   |                 0   |                  0   |                  0   |                 0   |             0   |             0   |              0   |              0   |
| brockett_fixed_flow                           |                     0   |                 0   |                 0   |                  0   |                  0   |                 0.2 |             0   |             0   |              0   |              0   |
| double_bracket_flow_matching                  |                     0   |                 0   |                 0   |                  0   |                  0   |                 0   |             0   |             0   |              0   |              0   |
| faq_10_starts                                 |                     1.2 |                 1.4 |                 2   |                  1.2 |                  0   |                14.2 |            14.6 |            14.4 |             12   |              1.2 |
| faq_convex                                    |                    66.2 |                40.8 |                10.4 |                  3   |                  0.4 |                51.8 |            54.4 |            42   |             14.8 |              1   |
| faq_spectral                                  |                    11.4 |                 5.2 |                 1   |                  0.8 |                  0.2 |                15.4 |            18.8 |            14.6 |              5   |              1   |
| faq_uniform                                   |                     0.4 |                 0.2 |                 0.4 |                  0.6 |                  0   |                 4.4 |             4   |             3.4 |              2.6 |              0.8 |
| grampa                                        |                     0   |                 0.2 |                 0   |                  0   |                  0   |                 0.2 |             0.2 |             0.8 |              0.6 |              0.2 |
| klus_sahai_32                                 |                     0   |                 0   |                 0   |                  0   |                  0   |                 0   |             0   |             0   |              0   |              0   |
| klus_sahai_4096                               |                     0   |                 0   |                 0   |                  0   |                  0   |                 0   |             0   |             0   |              0   |              0   |
| learned_flow_with_recovery                    |                     0.4 |                 0.4 |                 0.2 |                  0.2 |                  0   |                 2   |             3.4 |             2.2 |              2   |              0.2 |
| nauty                                         |                     0   |                 0   |                 0   |                  0   |                  0   |                 0   |             0   |             0   |              0   |              0   |
| nonnegative_fixed_flow                        |                     0   |                 0   |                 0   |                  0   |                  0   |                 0   |             0   |             0   |              0   |              0   |
| proximal_coset_flow                           |                    51.4 |                21.8 |                 4.6 |                  1.4 |                  0   |                52   |            54.4 |            38.4 |              9.6 |              1.2 |
| quadratic_cayley_flow                         |                     1.6 |                 2.6 |                 0.6 |                  0.8 |                  0   |                 8.2 |            11.6 |             8.2 |              3.8 |              1   |
| recovery_network                              |                     0   |                 0   |                 0.2 |                  0.4 |                  0   |                 0.8 |             0.6 |             0.4 |              1   |              0.2 |
| robust_cayley_flow                            |                     2.6 |                 3.4 |                 2.4 |                  0.8 |                  0.2 |                11.4 |            15.6 |            14.2 |              5   |              0.6 |
| spectral                                      |                     0   |                 0   |                 0   |                  0   |                  0   |                 0   |             0   |             0   |              0   |              0   |
| spectral_anchor_search                        |                     1   |                 0.6 |                 0.2 |                  0.2 |                  0   |                 1.8 |             3.6 |             3.2 |              1.4 |              0.4 |
| spectral_any_spectra                          |                     2   |                 1.2 |                 0.2 |                  0   |                  0   |                 3.8 |             2.8 |             2.4 |              1   |              0.4 |
| spectral_normalized                           |                     0   |                 0   |                 0   |                  0   |                  0   |                 0   |             0   |             0   |              0   |              0   |
| spectral_score_network                        |                     3.6 |                 2.8 |                 1   |                  0.2 |                  0   |                10.4 |            13.4 |             9.6 |              3.8 |              0.2 |
| spectral_score_network_anchor_search          |                     3.6 |                 2.8 |                 1   |                  0.2 |                  0   |                10.4 |            13.4 |             9.6 |              3.8 |              0.2 |
| spectral_scores                               |                     1   |                 0.6 |                 0.2 |                  0.2 |                  0   |                 1.8 |             3.6 |             3.2 |              1.4 |              0.4 |
| spectral_two_start_learned_flow               |                     0   |                 0.4 |                 0.2 |                  0.2 |                  0   |                 1   |             2.4 |             1.6 |              2.2 |              0.6 |

## Noise: % as_good_as_planted

| method                                        |   ('polymer', '1 swap') |   ('polymer', '2%') |   ('polymer', '5%') |   ('polymer', '10%') |   ('polymer', '20%') |   ('nci', '1 swap') |   ('nci', '2%') |   ('nci', '5%') |   ('nci', '10%') |   ('nci', '20%') |
|:----------------------------------------------|------------------------:|--------------------:|--------------------:|---------------------:|---------------------:|--------------------:|----------------:|----------------:|-----------------:|-----------------:|
| anchor_supervised_score_network               |                     4.8 |                 3.8 |                 2.6 |                  0.6 |                  1.4 |                18.6 |            17   |            17.6 |              8.4 |              8.8 |
| anchor_supervised_score_network_anchor_search |                     4.8 |                 3.8 |                 2.6 |                  0.6 |                  1.4 |                18.6 |            17   |            17.8 |              8.6 |              8.8 |
| assignment_flow                               |                     7.8 |                 4.8 |                 2.2 |                  0.6 |                  1.4 |                20   |            22   |            18.8 |              9.2 |             10   |
| assignment_support                            |                     7.4 |                 4.4 |                 1.4 |                  0.4 |                  1   |                15.8 |            14.8 |            13.4 |              6.8 |              8.6 |
| bliss                                         |                     0.2 |                 0   |                 0.2 |                  0   |                  0   |                 0.8 |             0.2 |             0.6 |              0.8 |              0.4 |
| brockett_fixed_flow                           |                     0   |                 0   |                 0   |                  0   |                  0   |                 0.2 |             0   |             0   |              0   |              0.2 |
| double_bracket_flow_matching                  |                     0.2 |                 0   |                 0.2 |                  0   |                  0   |                 0.8 |             0.2 |             0.6 |              0.8 |              0.4 |
| faq_10_starts                                 |                     2.4 |                 2.6 |                 3.8 |                  2.4 |                  6   |                25.6 |            23   |            24.4 |             24   |             39   |
| faq_convex                                    |                    76.6 |                51.6 |                23   |                  6.8 |                  8.4 |                72.4 |            69.6 |            62   |             36.2 |             33.6 |
| faq_spectral                                  |                    13.4 |                 7.4 |                 2.4 |                  1.2 |                  3.4 |                26.2 |            25.8 |            21.4 |             11.4 |             18   |
| faq_uniform                                   |                     0.6 |                 0.6 |                 0.8 |                  1   |                  1.6 |                 9.2 |             7   |             7   |              6.8 |             16.2 |
| grampa                                        |                     0   |                 0.2 |                 0.2 |                  0   |                  0   |                 0.8 |             0.8 |             1.8 |              1.2 |              1.2 |
| klus_sahai_32                                 |                     0   |                 0   |                 0.2 |                  0   |                  0   |                 0.8 |             0.2 |             0.6 |              0.8 |              0.4 |
| klus_sahai_4096                               |                     0.2 |                 0   |                 0.2 |                  0   |                  0   |                 0.8 |             0.2 |             0.6 |              0.8 |              0.4 |
| learned_flow_with_recovery                    |                     0.6 |                 0.6 |                 0.4 |                  0.2 |                  0   |                 3.4 |             5   |             5   |              4.4 |              2.2 |
| nauty                                         |                     0.2 |                 0   |                 0.2 |                  0   |                  0   |                 0.8 |             0.2 |             0.6 |              0.8 |              0.4 |
| nonnegative_fixed_flow                        |                     0   |                 0   |                 0   |                  0   |                  0   |                 0   |             0   |             0   |              0   |              0.4 |
| proximal_coset_flow                           |                    59.4 |                29   |                 8.8 |                  4.4 |                  5   |                70.6 |            70.2 |            59.2 |             25.6 |             21   |
| quadratic_cayley_flow                         |                     2.2 |                 3.4 |                 1.2 |                  1.6 |                  3.8 |                15   |            16.8 |            14   |              8   |             15   |
| recovery_network                              |                     0   |                 0.2 |                 0.6 |                  0.4 |                  0   |                 2.4 |             2   |             2.6 |              2.4 |              3.2 |
| robust_cayley_flow                            |                     4   |                 5.6 |                 3   |                  1.6 |                  3.4 |                19.4 |            23.2 |            22.6 |             10.2 |             14.4 |
| spectral                                      |                     0.2 |                 0   |                 0.2 |                  0   |                  0   |                 0.6 |             0.2 |             0.2 |              0.4 |              0.4 |
| spectral_anchor_search                        |                     1.8 |                 1.2 |                 0.4 |                  0.2 |                  0.2 |                 4.6 |             5   |             5.6 |              2.8 |              4.6 |
| spectral_any_spectra                          |                     2.4 |                 1.2 |                 1   |                  0   |                  0.6 |                 6.2 |             4.8 |             4.6 |              3.4 |              3.6 |
| spectral_normalized                           |                     0.2 |                 0   |                 0   |                  0   |                  0   |                 0.8 |             0   |             0.6 |              0.4 |              0.2 |
| spectral_score_network                        |                     4.8 |                 3.8 |                 2.8 |                  0.6 |                  1.2 |                17   |            18.2 |            14.8 |              7.6 |              5.6 |
| spectral_score_network_anchor_search          |                     4.8 |                 3.8 |                 2.8 |                  0.6 |                  1.2 |                17   |            18.2 |            15   |              7.6 |              5.6 |
| spectral_scores                               |                     1.8 |                 1.2 |                 0.2 |                  0.2 |                  0.2 |                 4.6 |             4.8 |             5.6 |              2.4 |              4.4 |
| spectral_two_start_learned_flow               |                     0.4 |                 0.6 |                 0.4 |                  0.2 |                  1   |                 4.2 |             4.4 |             4   |              4.8 |             10.4 |

## Noise: % edge_correctness

| method                                        |   ('polymer', '1 swap') |   ('polymer', '2%') |   ('polymer', '5%') |   ('polymer', '10%') |   ('polymer', '20%') |   ('nci', '1 swap') |   ('nci', '2%') |   ('nci', '5%') |   ('nci', '10%') |   ('nci', '20%') |
|:----------------------------------------------|------------------------:|--------------------:|--------------------:|---------------------:|---------------------:|--------------------:|----------------:|----------------:|-----------------:|-----------------:|
| anchor_supervised_score_network               |                    71.1 |                60.7 |                52   |                 46.9 |                 43.8 |                74.1 |            74.4 |            71   |             62   |             56.9 |
| anchor_supervised_score_network_anchor_search |                    71.1 |                60.7 |                52   |                 46.9 |                 43.8 |                74.1 |            74.4 |            71.1 |             62   |             56.9 |
| assignment_flow                               |                    81.8 |                70.6 |                61.1 |                 56.4 |                 53.6 |                77.9 |            78.4 |            73.9 |             67   |             61.3 |
| assignment_support                            |                    80.3 |                68.5 |                58.3 |                 54   |                 51.3 |                75.4 |            76.1 |            71   |             63.9 |             58.9 |
| bliss                                         |                     0.2 |                 0   |                 0.2 |                  0   |                  0   |                 0.8 |             0.2 |             0.6 |              0.8 |              0.4 |
| brockett_fixed_flow                           |                    15.4 |                15.6 |                15.4 |                 15.3 |                 15   |                28.1 |            28   |            28.7 |             28.1 |             27.9 |
| double_bracket_flow_matching                  |                     4.2 |                 4   |                 4.3 |                  4.1 |                  4   |                14.1 |            13.6 |            13.8 |             14.3 |             14   |
| faq_10_starts                                 |                    77.7 |                77.5 |                76.2 |                 74   |                 71.5 |                84.8 |            84.7 |            83.9 |             81.3 |             76.7 |
| faq_convex                                    |                    97.3 |                94.7 |                87.8 |                 78.4 |                 72.1 |                92.2 |            91.9 |            90.2 |             83   |             74.9 |
| faq_spectral                                  |                    89.5 |                81.7 |                75   |                 70.9 |                 67.7 |                84.5 |            84.2 |            81.2 |             75.5 |             70.9 |
| faq_uniform                                   |                    72.7 |                72.2 |                71.3 |                 69.4 |                 67.2 |                75   |            74.7 |            73.7 |             71.8 |             70   |
| grampa                                        |                    31.1 |                25   |                21.8 |                 19.9 |                 18.1 |                38.3 |            38.3 |            35.8 |             30.7 |             29.2 |
| klus_sahai_32                                 |                     4   |                 3.6 |                 3.8 |                  3.7 |                  3.7 |                12.7 |            12.4 |            12.4 |             12.6 |             12.7 |
| klus_sahai_4096                               |                     4   |                 3.6 |                 3.8 |                  3.7 |                  3.7 |                12.7 |            12.4 |            12.4 |             12.6 |             12.7 |
| learned_flow_with_recovery                    |                    53.9 |                48.4 |                35.2 |                 24.4 |                 18.1 |                60   |            61.2 |            55.7 |             42   |             32.6 |
| nauty                                         |                     0.2 |                 0   |                 0.2 |                  0   |                  0   |                 0.8 |             0.2 |             0.6 |              0.8 |              0.4 |
| nonnegative_fixed_flow                        |                    16.3 |                16.5 |                16.1 |                 16.3 |                 16.1 |                29.8 |            28.7 |            29.9 |             29.1 |             28.8 |
| proximal_coset_flow                           |                    94.8 |                82.3 |                67.4 |                 59.1 |                 54.6 |                91.8 |            91.5 |            89.1 |             79   |             71.5 |
| quadratic_cayley_flow                         |                    73.7 |                67.5 |                61.6 |                 57.1 |                 53.9 |                82.2 |            82   |            79.9 |             74.1 |             69.9 |
| recovery_network                              |                    41.5 |                37.2 |                27.3 |                 21   |                 15.9 |                54.2 |            53.4 |            50.7 |             41.3 |             33.7 |
| robust_cayley_flow                            |                    71.5 |                64.6 |                59.1 |                 55.5 |                 53.1 |                83.2 |            83.7 |            81.6 |             74.5 |             69.5 |
| spectral                                      |                     0.2 |                 0   |                 0.2 |                  0   |                  0   |                 0.7 |             0.2 |             0.5 |              0.5 |              0.4 |
| spectral_anchor_search                        |                    58.4 |                38.4 |                27.6 |                 24.1 |                 22.2 |                55   |            56.9 |            49.8 |             42.7 |             39.9 |
| spectral_any_spectra                          |                    59.3 |                38.5 |                27.4 |                 23.3 |                 22.5 |                55.6 |            55.5 |            50.1 |             43.5 |             39.3 |
| spectral_normalized                           |                     0.2 |                 0   |                 0.2 |                  0   |                  0   |                 0.8 |             0   |             0.6 |              0.7 |              0.2 |
| spectral_score_network                        |                    72.5 |                61.3 |                51.9 |                 46.2 |                 43   |                72.8 |            74.4 |            69.6 |             61.1 |             54.7 |
| spectral_score_network_anchor_search          |                    72.5 |                61.2 |                51.9 |                 46.2 |                 43   |                72.8 |            74.4 |            69.7 |             61.1 |             54.8 |
| spectral_scores                               |                    58.4 |                38.4 |                27.6 |                 24.1 |                 22.2 |                55   |            56.8 |            49.8 |             42.6 |             39.7 |
| spectral_two_start_learned_flow               |                    55.3 |                56   |                55.1 |                 54.3 |                 52.6 |                70.2 |            69.8 |            69.2 |             68.4 |             65.4 |

## Non-isomorphic pairs: what cheap invariants reject, and exact certificate time

|                                  |   pairs |   median_n |   degree_sequence_rejects_% |   1WL_rejects_% |   spectrum_rejects_% |   nauty_median_ms |   bliss_median_ms |
|:---------------------------------|--------:|-----------:|----------------------------:|----------------:|---------------------:|------------------:|------------------:|
| ('nci', 'degree')                |     490 |         23 |                         0   |             100 |                100   |              0.18 |              0.08 |
| ('nci', 'transfer_negative')     |     500 |         23 |                        79.4 |             100 |                100   |              0.25 |              0.08 |
| ('nci', 'wl')                    |     115 |         30 |                         0   |               0 |                100   |              0.23 |              0.1  |
| ('polymer', 'degree')            |     500 |         93 |                         0   |             100 |                 99.8 |              0.69 |              0.25 |
| ('polymer', 'transfer_negative') |     500 |         93 |                        95.6 |             100 |                100   |              0.76 |              0.2  |
| ('polymer', 'wl')                |      13 |         86 |                         0   |               0 |                100   |              0.62 |              0.22 |
