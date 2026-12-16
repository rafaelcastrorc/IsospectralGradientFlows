# PIR on main's molecular panel

`molecular_pir.csv.gz` holds one row per pair for PIR on the noisy NCI and polymer
pairs of main's molecular panel: 500 pairs at each of the levels 1 swap, 2%, 5%, 10%
and 20% for each collection, draw 0. Rows are scored with main's `result_row`, so
they compare directly with `benchmark_results/comparison/molecular.csv` on main.

| Collection | 1 swap | 2% | 5% | 10% | 20% |
|:--|--:|--:|--:|--:|--:|
| NCI | 74.8 | 74.4 | 61.2 | 28.4 | 2.4 |
| Polymer | 84.6 | 55.6 | 16.8 | 4.2 | 0.0 |

The mean over the ten conditions is 40.24% exact recovery.

`check_molecular_faq_convex.csv.gz` runs FAQ with the convex start on NCI at one swap
through the same pipeline. It reaches 51.8%, the value of `faq_convex` in main's
`molecular.csv`, which confirms that the pairs and the scoring match.

`pir_main_panels.py` is the script that produced both files. It reads main's code and
data from a local checkout and PIR from `src/graph_matching/solvers/proximal_ir.py` of
this branch; adjust the paths at its top before running it.
