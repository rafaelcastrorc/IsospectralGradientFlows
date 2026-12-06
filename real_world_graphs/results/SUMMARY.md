# Real-world graphs: summary tables

## Datasets and symmetry (isomorphic pairs)

| set     |   positives |   n_min |   n_median |   n_max |   asymmetric_% |   median_log10_aut |   max_log10_aut |   vertices_in_nontrivial_orbits_% |   wl_discrete_% |   wl_merges_non_orbit_vertices_% |   simple_spectrum_% |
|:--------|------------:|--------:|-----------:|--------:|---------------:|-------------------:|----------------:|----------------------------------:|----------------:|---------------------------------:|--------------------:|
| nci     |         500 |       8 |         23 |      51 |           10   |                0.6 |             5.8 |                              52.3 |            10   |                                0 |                25.4 |
| polymer |         500 |      10 |         93 |     256 |           11.6 |                1.8 |            30   |                              26.7 |            11.6 |                                0 |                 4.6 |

## Clean: % exact match, median ms per pair

| method                                     |   nci |   polymer |   nci_median_ms |   polymer_median_ms |
|:-------------------------------------------|------:|----------:|----------------:|--------------------:|
| learned_flow                               |  59.4 |      11   |             5.9 |                29.5 |
| score_only                                 |  29   |       4.4 |             0.2 |                 1.9 |
| spectral_score_network                     |  78.2 |      88   |             4.4 |                64.4 |
| spectral_score_network_anchor_search       | 100   |      99.4 |             7.1 |                67   |
| hf_learned_flow                            |  22   |       2.4 |             5.6 |                26.2 |
| hf_spectral_score_network_anchor_search    | 100   |      99.6 |             7.2 |                63.5 |
| hf_anchor_supervised_network_anchor_search | 100   |      99.8 |             7.7 |                62.8 |
| fixed_brockett                             |   0.2 |       0   |             1   |                 7.5 |
| spectral                                   |  53.8 |      79.8 |             4.9 |                58.2 |
| spectral_scores                            |  53   |      76.4 |             4.9 |                60.5 |
| spectral_anchor_search                     | 100   |      99.6 |             6.3 |                67.9 |
| grampa                                     |  38   |      34.8 |             0.1 |                 4.7 |
| faq_uniform                                |  12.8 |       0.4 |             0.8 |                11.7 |
| faq_10_starts                              |  28.8 |       2.8 |             7.1 |               122.9 |
| faq_spectral                               |  77.2 |      90.2 |             5.2 |                61.8 |
| faq_convex                                 |  85.2 |      90   |            16.5 |              1193.1 |
| klus_sahai_32                              |  94.6 |      58.4 |             0.5 |                18   |
| nauty                                      | 100   |     100   |             0.2 |                 1.1 |
| bliss                                      | 100   |     100   |             0.2 |                 0.7 |
| fixed_nonnegative                          |   0.2 |       0   |             1   |                 8.2 |
| hf_anchor_supervised_network               |  79.2 |      88.8 |             4.4 |                61.7 |
| hf_score_only                              |  21.4 |       3   |             0.3 |                 1.7 |
| hf_spectral_score_network                  |  81.4 |      75   |             4.2 |                60.7 |
| spectral_any_spectra                       |  53.8 |      79.8 |             4.8 |                60.9 |
| spectral_normalized                        |  53   |      76.4 |             4.9 |                60.5 |

## Clean: % exact match by size

| method                                     |   ('nci', '<=32') |   ('nci', '33-64') |   ('polymer', '<=32') |   ('polymer', '33-64') |   ('polymer', '65-128') |   ('polymer', '129-256') |
|:-------------------------------------------|------------------:|-------------------:|----------------------:|-----------------------:|------------------------:|-------------------------:|
| learned_flow                               |              65.8 |               36.1 |                  52.9 |                   16.7 |                     1.1 |                      0   |
| score_only                                 |              35.7 |                4.6 |                  31.4 |                    0   |                     0   |                      0   |
| spectral_score_network                     |              83.2 |               60.2 |                  87.1 |                   93.8 |                    90.8 |                     81.9 |
| spectral_score_network_anchor_search       |             100   |              100   |                 100   |                  100   |                   100   |                     98.1 |
| hf_learned_flow                            |              27   |                3.7 |                  17.1 |                    0   |                     0   |                      0   |
| hf_spectral_score_network_anchor_search    |             100   |              100   |                 100   |                  100   |                   100   |                     98.8 |
| hf_anchor_supervised_network_anchor_search |             100   |              100   |                 100   |                  100   |                   100   |                     99.4 |
| fixed_brockett                             |               0.3 |                0   |                   0   |                    0   |                     0   |                      0   |
| spectral                                   |              56.6 |               43.5 |                  61.4 |                   77.1 |                    83.9 |                     85   |
| spectral_scores                            |              55.4 |               44.4 |                  54.3 |                   71.9 |                    81.6 |                     83.1 |
| spectral_anchor_search                     |             100   |              100   |                 100   |                  100   |                   100   |                     98.8 |
| grampa                                     |              40.8 |               27.8 |                  71.4 |                   45.8 |                    31.6 |                     15.6 |
| faq_uniform                                |              16.3 |                0   |                   2.9 |                    0   |                     0   |                      0   |
| faq_10_starts                              |              36.5 |                0.9 |                  20   |                    0   |                     0   |                      0   |
| faq_spectral                               |              79.3 |               69.4 |                  78.6 |                   90.6 |                    92.5 |                     92.5 |
| faq_convex                                 |              89   |               71.3 |                  92.9 |                   96.9 |                    97.1 |                     76.9 |
| klus_sahai_32                              |              98.2 |               81.5 |                  98.6 |                   76   |                    57.5 |                     31.2 |
| nauty                                      |             100   |              100   |                 100   |                  100   |                   100   |                    100   |
| bliss                                      |             100   |              100   |                 100   |                  100   |                   100   |                    100   |
| fixed_nonnegative                          |               0.3 |                0   |                   0   |                    0   |                     0   |                      0   |
| hf_anchor_supervised_network               |              82.4 |               67.6 |                  92.9 |                   99   |                    89.7 |                     80   |
| hf_score_only                              |              26.3 |                3.7 |                  21.4 |                    0   |                     0   |                      0   |
| hf_spectral_score_network                  |              84.7 |               69.4 |                  91.4 |                   97.9 |                    90.8 |                     36.9 |
| spectral_any_spectra                       |              56.6 |               43.5 |                  61.4 |                   77.1 |                    83.9 |                     85   |
| spectral_normalized                        |              55.4 |               44.4 |                  54.3 |                   71.9 |                    81.6 |                     83.1 |

## Clean: % exact match, asymmetric vs symmetric graphs

| method                                     |   ('nci', 'asymmetric') |   ('nci', 'symmetric') |   ('polymer', 'asymmetric') |   ('polymer', 'symmetric') |
|:-------------------------------------------|------------------------:|-----------------------:|----------------------------:|---------------------------:|
| learned_flow                               |                      46 |                   60.9 |                        25.9 |                        9   |
| score_only                                 |                      46 |                   27.1 |                        19   |                        2.5 |
| spectral_score_network                     |                      90 |                   76.9 |                        93.1 |                       87.3 |
| spectral_score_network_anchor_search       |                     100 |                  100   |                       100   |                       99.3 |
| hf_learned_flow                            |                      28 |                   21.3 |                         6.9 |                        1.8 |
| hf_spectral_score_network_anchor_search    |                     100 |                  100   |                       100   |                       99.5 |
| hf_anchor_supervised_network_anchor_search |                     100 |                  100   |                       100   |                       99.8 |
| fixed_brockett                             |                       0 |                    0.2 |                         0   |                        0   |
| spectral                                   |                      86 |                   50.2 |                        84.5 |                       79.2 |
| spectral_scores                            |                      80 |                   50   |                        84.5 |                       75.3 |
| spectral_anchor_search                     |                     100 |                  100   |                       100   |                       99.5 |
| grampa                                     |                     100 |                   31.1 |                       100   |                       26.2 |
| faq_uniform                                |                       8 |                   13.3 |                         1.7 |                        0.2 |
| faq_10_starts                              |                      26 |                   29.1 |                         6.9 |                        2.3 |
| faq_spectral                               |                      94 |                   75.3 |                        87.9 |                       90.5 |
| faq_convex                                 |                     100 |                   83.6 |                        98.3 |                       88.9 |
| klus_sahai_32                              |                     100 |                   94   |                       100   |                       52.9 |
| nauty                                      |                     100 |                  100   |                       100   |                      100   |
| bliss                                      |                     100 |                  100   |                       100   |                      100   |
| fixed_nonnegative                          |                       0 |                    0.2 |                         0   |                        0   |
| hf_anchor_supervised_network               |                      96 |                   77.3 |                        96.6 |                       87.8 |
| hf_score_only                              |                      40 |                   19.3 |                        10.3 |                        2   |
| hf_spectral_score_network                  |                      94 |                   80   |                        94.8 |                       72.4 |
| spectral_any_spectra                       |                      86 |                   50.2 |                        84.5 |                       79.2 |
| spectral_normalized                        |                      80 |                   50   |                        84.5 |                       75.3 |

## Known hard graphs (CFI, Latin square SRG) and larger NCI molecules: % exact match

| method                                     |   cfi |   latin_square |   molecular_nci |
|:-------------------------------------------|------:|---------------:|----------------:|
| learned_flow                               |   0   |              0 |            74   |
| score_only                                 |   0   |              0 |            42.6 |
| spectral_score_network                     |   0   |              0 |            84.6 |
| spectral_score_network_anchor_search       |  50   |              0 |           100   |
| hf_learned_flow                            |   0   |              0 |            39.6 |
| hf_spectral_score_network_anchor_search    | 100   |              0 |           100   |
| hf_anchor_supervised_network_anchor_search |  87.5 |              0 |           100   |
| fixed_brockett                             |   0   |              0 |             0.6 |
| spectral                                   |   0   |              0 |            49.1 |
| spectral_scores                            |   0   |              0 |            45.6 |
| spectral_anchor_search                     |  50   |              0 |           100   |
| grampa                                     |   0   |              0 |            42   |
| faq_uniform                                |   0   |              0 |            18.9 |
| faq_10_starts                              |   0   |              0 |            56.2 |
| faq_spectral                               |   0   |              0 |            74.6 |
| faq_convex                                 |   0   |              0 |            89.3 |
| klus_sahai_32                              |   0   |              0 |            97.6 |
| nauty                                      | 100   |            100 |           100   |
| bliss                                      | 100   |            100 |           100   |
| fixed_nonnegative                          |   0   |              0 |             0.6 |
| hf_anchor_supervised_network               |   0   |              0 |            77.5 |
| hf_score_only                              |   0   |              0 |            30.8 |
| hf_spectral_score_network                  |   0   |              0 |            83.4 |
| spectral_any_spectra                       |   0   |              0 |            49.1 |
| spectral_normalized                        |   0   |              0 |            45.6 |

## Known hard graphs: pairs and sizes

| family        |   size |   min |   max |
|:--------------|-------:|------:|------:|
| cfi           |      8 |   120 |   160 |
| latin_square  |      8 |    49 |    64 |
| molecular_nci |    169 |     5 |    51 |

## Noise: % correct

| method                                     |   ('polymer', '1 swap') |   ('polymer', '2%') |   ('polymer', '5%') |   ('polymer', '10%') |   ('nci', '1 swap') |   ('nci', '2%') |   ('nci', '5%') |   ('nci', '10%') |
|:-------------------------------------------|------------------------:|--------------------:|--------------------:|---------------------:|--------------------:|----------------:|----------------:|-----------------:|
| faq_spectral                               |                    11   |                 3.4 |                 1.4 |                  0.2 |                17.4 |            17   |            10.4 |              3.8 |
| faq_uniform                                |                     0.6 |                 0   |                 0.4 |                  0   |                 3.8 |             3   |             4   |              2.8 |
| fixed_brockett                             |                     0   |                 0   |                 0   |                  0   |                 0   |             0   |             0   |              0   |
| fixed_nonnegative                          |                     0   |                 0   |                 0   |                  0   |                 0   |             0   |             0   |              0   |
| grampa                                     |                     0.2 |                 0   |                 0   |                  0   |                 0.6 |             0.6 |             0.2 |              0.2 |
| hf_anchor_supervised_network               |                     4.8 |                 2.2 |                 0.6 |                  0   |                13   |            12   |             8.2 |              3.2 |
| hf_anchor_supervised_network_anchor_search |                     4.8 |                 2.2 |                 0.6 |                  0   |                13   |            12   |             8.2 |              3.2 |
| hf_learned_flow                            |                     0   |                 0.2 |                 0.2 |                  0   |                 2.2 |             1.2 |             1.6 |              0.8 |
| hf_score_only                              |                     0   |                 0   |                 0   |                  0   |                 0.8 |             0.8 |             0.4 |              0.2 |
| hf_spectral_score_network                  |                     3.8 |                 2.2 |                 0.2 |                  0   |                13.6 |            13.6 |             8.2 |              3.4 |
| hf_spectral_score_network_anchor_search    |                     3.8 |                 2.2 |                 0.2 |                  0   |                13.6 |            13.6 |             8.2 |              3.4 |
| learned_flow                               |                     0.2 |                 0.4 |                 0.4 |                  0.2 |                 6   |             3.8 |             3.8 |              1.8 |
| score_only                                 |                     0   |                 0   |                 0   |                  0   |                 1   |             0.8 |             1.2 |              0.4 |
| spectral_any_spectra                       |                     1.4 |                 0.2 |                 0.2 |                  0   |                 4.2 |             3.2 |             2   |              1.8 |
| spectral_score_network                     |                     2   |                 1   |                 0.2 |                  0   |                10.6 |            12   |             5.6 |              2.6 |
| spectral_score_network_anchor_search       |                     2   |                 1   |                 0.2 |                  0   |                10.6 |            12   |             5.6 |              2.6 |
| spectral_scores                            |                     0.4 |                 0   |                 0   |                  0   |                 3.6 |             2.8 |             3.2 |              1.4 |

## Noise: % as_good_as_planted

| method                                     |   ('polymer', '1 swap') |   ('polymer', '2%') |   ('polymer', '5%') |   ('polymer', '10%') |   ('nci', '1 swap') |   ('nci', '2%') |   ('nci', '5%') |   ('nci', '10%') |
|:-------------------------------------------|------------------------:|--------------------:|--------------------:|---------------------:|--------------------:|----------------:|----------------:|-----------------:|
| faq_spectral                               |                    13.6 |                 5.6 |                 3   |                  1.6 |                25.8 |            24   |            18.6 |              9.2 |
| faq_uniform                                |                     1   |                 0.6 |                 1   |                  0.6 |                 7   |             6.2 |             6.4 |              6   |
| fixed_brockett                             |                     0   |                 0   |                 0   |                  0   |                 0   |             0.2 |             0   |              0   |
| fixed_nonnegative                          |                     0   |                 0   |                 0   |                  0   |                 0   |             0.2 |             0   |              0   |
| grampa                                     |                     0.4 |                 0.8 |                 0   |                  0.4 |                 1.2 |             1.2 |             1   |              1.4 |
| hf_anchor_supervised_network               |                     6.8 |                 3.4 |                 1.2 |                  1   |                18   |            18.4 |            13.2 |              8.8 |
| hf_anchor_supervised_network_anchor_search |                     6.8 |                 3.4 |                 1.2 |                  1   |                18   |            18.6 |            13.4 |              9   |
| hf_learned_flow                            |                     0   |                 0.6 |                 0.2 |                  0.2 |                 3.4 |             3.2 |             3.2 |              1.6 |
| hf_score_only                              |                     0   |                 0.2 |                 0.2 |                  0.2 |                 1.4 |             2.2 |             0.8 |              1   |
| hf_spectral_score_network                  |                     5.4 |                 3.6 |                 0.4 |                  1   |                18.2 |            20.2 |            14.8 |              8.6 |
| hf_spectral_score_network_anchor_search    |                     5.4 |                 3.6 |                 0.4 |                  1   |                18.2 |            20.4 |            15   |              8.8 |
| learned_flow                               |                     0.4 |                 0.8 |                 0.4 |                  0.4 |                 7.6 |             7   |             6   |              4.2 |
| score_only                                 |                     0.2 |                 0.4 |                 0   |                  0.2 |                 1.2 |             2   |             2.2 |              2   |
| spectral_any_spectra                       |                     1.4 |                 0.6 |                 0.4 |                  0.2 |                 6.6 |             6   |             3.6 |              3.8 |
| spectral_score_network                     |                     2.8 |                 2.4 |                 0.6 |                  1   |                16.8 |            17.8 |            12.6 |              7.4 |
| spectral_score_network_anchor_search       |                     2.8 |                 2.4 |                 0.6 |                  1   |                16.8 |            17.8 |            12.8 |              7.6 |
| spectral_scores                            |                     0.6 |                 0.2 |                 0   |                  0   |                 4.4 |             4.4 |             5   |              2   |

## Noise: % edge_correctness

| method                                     |   ('polymer', '1 swap') |   ('polymer', '2%') |   ('polymer', '5%') |   ('polymer', '10%') |   ('nci', '1 swap') |   ('nci', '2%') |   ('nci', '5%') |   ('nci', '10%') |
|:-------------------------------------------|------------------------:|--------------------:|--------------------:|---------------------:|--------------------:|----------------:|----------------:|-----------------:|
| faq_spectral                               |                    89.6 |                81.8 |                74.7 |                 71   |                84.2 |            84.2 |            81.5 |             74.9 |
| faq_uniform                                |                    72.8 |                72.2 |                71.1 |                 69.8 |                73.5 |            73.9 |            73.3 |             72.6 |
| fixed_brockett                             |                    15.4 |                15.1 |                15.4 |                 15.2 |                28.6 |            27.9 |            28.3 |             28   |
| fixed_nonnegative                          |                    16.4 |                16.3 |                16.2 |                 16.1 |                29.8 |            29.5 |            29.2 |             29.3 |
| grampa                                     |                    30.4 |                26.4 |                21.7 |                 20.1 |                38.8 |            38.5 |            35.2 |             31.1 |
| hf_anchor_supervised_network               |                    76   |                60.5 |                49.3 |                 44.2 |                74.4 |            74.6 |            68.8 |             61.4 |
| hf_anchor_supervised_network_anchor_search |                    76   |                60.5 |                49.3 |                 44.2 |                74.4 |            74.6 |            68.9 |             61.5 |
| hf_learned_flow                            |                    33.1 |                30.5 |                25   |                 20.9 |                48.8 |            49.8 |            46.2 |             39.1 |
| hf_score_only                              |                    37.6 |                33.7 |                25.2 |                 20.1 |                49.8 |            50.4 |            44.4 |             38.6 |
| hf_spectral_score_network                  |                    74.6 |                60.3 |                49.8 |                 44.8 |                75.8 |            75.8 |            70   |             62.5 |
| hf_spectral_score_network_anchor_search    |                    74.6 |                60.3 |                49.8 |                 44.8 |                75.8 |            75.8 |            70   |             62.5 |
| learned_flow                               |                    54.8 |                49.2 |                35.8 |                 24.7 |                64.6 |            65.5 |            58.5 |             44.8 |
| score_only                                 |                    39.4 |                35.2 |                26.2 |                 20   |                52.2 |            52.6 |            47.9 |             40.3 |
| spectral_any_spectra                       |                    58   |                38.2 |                26.6 |                 23.9 |                55.8 |            55.2 |            49.3 |             42.2 |
| spectral_score_network                     |                    69.6 |                58.4 |                49.6 |                 45.4 |                73.5 |            74   |            68.1 |             61.5 |
| spectral_score_network_anchor_search       |                    69.6 |                58.4 |                49.6 |                 45.5 |                73.5 |            74   |            68.2 |             61.6 |
| spectral_scores                            |                    58.5 |                37.5 |                26.8 |                 23.6 |                55.3 |            54.4 |            49.8 |             41.2 |

## Non-isomorphic pairs: what cheap invariants reject, and exact certificate time

|                                  |   pairs |   median_n |   degree_sequence_rejects_% |   1WL_rejects_% |   spectrum_rejects_% |   nauty_median_ms |   bliss_median_ms |
|:---------------------------------|--------:|-----------:|----------------------------:|----------------:|---------------------:|------------------:|------------------:|
| ('nci', 'degree')                |     490 |         23 |                         0   |             100 |                100   |              0.26 |              0.15 |
| ('nci', 'transfer_negative')     |     500 |         23 |                        79.4 |             100 |                100   |              0.28 |              0.13 |
| ('nci', 'wl')                    |     115 |         30 |                         0   |               0 |                100   |              0.34 |              0.19 |
| ('polymer', 'degree')            |     500 |         93 |                         0   |             100 |                 99.8 |              1.06 |              0.4  |
| ('polymer', 'transfer_negative') |     500 |         93 |                        95.6 |             100 |                100   |              1.08 |              0.35 |
| ('polymer', 'wl')                |      13 |         86 |                         0   |               0 |                100   |              1.19 |              0.37 |
