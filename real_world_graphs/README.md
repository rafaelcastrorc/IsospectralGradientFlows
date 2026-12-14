# Person 2: real-world graphs (polymers, molecules, harder negatives)

This folder uses main's `graph_matching` package, its trained weights (reference
dataset, latest round) and `datasets/transfer_pairs.zip`, which holds Ronghan's OPC
polymer pairs and the NCI molecule pairs. main already stores every method's clean rows
on these pair sets (`benchmark_results/<dataset>/transfer_*`); this folder reads those
and adds what they don't cover:

1. **Harder negatives** (`data/hard_negatives.json.gz`). In the transfer sets, a
   negative only shares the vertex count with its base graph, so a degree count rejects
   most of them (see the negatives table). For every positive base graph we build:
   - `degree`: a connected graph with the same degree sequence, from random double-edge
     swaps, that 1-WL still tells apart from the base;
   - `wl`: a connected graph that **1-WL cannot tell apart** from the base. Each step is
     a color-respecting edge swap, (a,b),(c,d) → (a,d),(c,b) with col(a)=col(c) and
     col(b)=col(d). Every vertex keeps its multiset of neighbor colors, so the stable
     coloring stays equitable and the 1-WL histograms are equal.

   Every partner is verified: connected, non-isomorphic (canonical certificate), and in
   the intended tier (1-WL on the disjoint union). Cospectrality is recorded.
   The file stores only edge lists; `rwg.data.hard_negative_cases(key)` rebuilds full
   pairs in the shared format (A, B, A_raw, B_raw, P=None, T0, ids) with fixed seeds.
2. **Symmetry statistics** for every positive graph (`results/graph_symmetry.csv`):
   |Aut|, orbits, the fraction of vertices in nontrivial orbits, whether 1-WL alone
   individualizes every vertex, `wl_gap` (orbits minus 1-WL classes), and whether the
   spectrum is simple. The clean results are split by size and by symmetry with them.
3. **Noise on the real-world positives.** main's noise benchmark runs on its synthetic
   pairs only. Here the same methods (`baseline_evaluations(..., noise=True)`) run on the
   polymer and NCI positives with `make_noisy_cases` at main's levels (1 swap, 2%, 5%,
   10%, 20%) and seed (20261203), draw 0.
4. **A decision table for the negatives**: what the cheap invariants (degree sequence,
   1-WL, spectrum) reject, and how long nauty and bliss take to certify each pair.

No setting was chosen on these pairs: the methods run with the package defaults
(ANCHOR_STATES=32, Hungarian recovery, latest weight round).

## Run

```bash
python real_world_graphs/build_hard_negatives.py   # ~20 min, writes data/ and results/graph_symmetry.csv
python real_world_graphs/run_benchmark.py          # noise + negatives; --limit 5 for a smoke test
python real_world_graphs/analyze.py                # results/SUMMARY.md, table_*.csv, *.png
```

## Files

| Path | What |
|---|---|
| `rwg/invariants.py` | 1-WL, WL equivalence, cospectrality, symmetry statistics |
| `rwg/hard_negatives.py` | degree and 1-WL-equivalent partner construction |
| `rwg/data.py` | loading the transfer sets and rebuilding hard negatives |
| `results/*_noise_rows.csv.gz` | per pair × method × noise level rows (`result_row` columns, `level`, `removed_edges`, ...) |
| `results/*_negative_decisions.csv` | per negative pair: invariant rejections, certificate time |
| `results/graph_symmetry.csv` | symmetry statistics of every positive graph |
| `results/SUMMARY.md`, `results/table_*.csv` | all summary tables |

## Findings

All tables are in `results/SUMMARY.md`. Percentages are exact matches of A onto B
(clean) or `as_good_as_planted` (noise: the match keeps at least as many edges as the
planted one). Polymer graphs have 10–256 vertices (median 93); NCI molecules have 8–51
(median 23). Every model was trained on graphs of 16–64 vertices.

**Size and symmetry.** About 10% of graphs in both sets are asymmetric. Polymers are
far more symmetric: |Aut| reaches 10^30 (median 10^1.8), and only 4.6% have a simple
spectrum, against 25% of the NCI molecules. On every graph, the 1-WL color classes are
exactly the automorphism orbits, so 1-WL alone separates every vertex that symmetry
does not tie.

**Clean positives** (main's stored results, reference weights):

| method | NCI | polymer | polymer 129–256 vertices | polymer, symmetric graphs |
|---|---|---|---|---|
| nauty / bliss | 100 | 100 | 100 | 100 |
| proximal / individualizing coset flow | 100 | 100 | 100 | 100 |
| spectral score network + anchor search | 100 | 100 | 100 | 100 |
| Klus–Sahai (4,096 states) | 100 | 97.4 | 91.9 | 97.1 |
| spectral two-start learned flow | 95.4 | 71.2 | 32.5 | 67.4 |
| double-bracket flow matching | 91.0 | 76.6 | 45.6 | 73.5 |
| Schrödinger bridge (50 steps) | 87.2 | 34.4 | 0 | 30.8 |
| spectral score network (no search) | 83.2 | 91.4 | 85.6 | 90.3 |
| FAQ, convex start | 84.4 | 89.0 | 71.9 | 87.8 |
| GRAMPA | 37.8 | 36.0 | 15.6 | 27.6 |
| learned flow + recovery | 64.6 | 11.0 | 0 | 9.3 |
| Brockett (fixed) | 0.2 | 0 | 0 | 0 |

- The methods with a search or a verified decoding (coset flows, anchor search,
  Klus–Sahai 4,096) transfer to polymers four times larger than the training graphs.
- The learned flows without search lose accuracy with size: the two-start flow goes
  from 97% (≤64 vertices) to 33% (129–256), the bridge from 100% to 0%.
- Symmetry hurts most: the two-start flow, double-bracket flow matching and GRAMPA get
  100% on asymmetric graphs of both sets, and lose only on symmetric ones (GRAMPA falls
  to 28–31%). The bridge and the original learned flow lose on both.

**Noise** (`as_good_as_planted`). Real molecules are sparse (edges ≈ vertices), so one
swap is already a large change.

| method | polymer 1 swap | 2% | 5% | 10% | NCI 1 swap | 2% | 5% | 10% |
|---|---|---|---|---|---|---|---|---|
| FAQ, convex start | **76.6** | **51.6** | **23.0** | **6.8** | **72.4** | 69.6 | **62.0** | **36.2** |
| proximal coset flow | 59.4 | 29.0 | 8.8 | 4.4 | 70.6 | **70.2** | 59.2 | 25.6 |
| FAQ, spectral start | 13.4 | 7.4 | 2.4 | 1.2 | 26.2 | 25.8 | 21.4 | 11.4 |
| assignment flow | 7.8 | 4.8 | 2.2 | 0.6 | 20.0 | 22.0 | 18.8 | 9.2 |
| spectral score network | 4.8 | 3.8 | 2.8 | 0.6 | 17.0 | 18.2 | 14.8 | 7.6 |
| spectral two-start learned flow | 0.4 | 0.6 | 0.4 | 0.2 | 4.2 | 4.4 | 4.0 | 4.8 |
| double-bracket flow matching | 0.2 | 0 | 0.2 | 0 | 0.8 | 0.2 | 0.6 | 0.8 |
| nauty / bliss | 0.2 | 0 | 0.2 | 0 | 0.8 | 0.2 | 0.6 | 0.8 |

- Two methods survive small noise on real molecules: FAQ from its convex start and the
  proximal coset flow, 59–77% at one swap on both sets. This matches main's synthetic
  noise results.
- Polymers are much harder than NCI molecules under noise (23% vs 62% for the best
  method at 5%), in line with their larger size and symmetry.
- The learned flows that do well on clean pairs (two-start, double-bracket) fall below
  5% at any noise level; their decoding expects an exact match.
- Exact solvers score only where the swaps happen to leave the graphs isomorphic.

**Negatives.** A method that verifies its permutation cannot accept a non-isomorphic
pair, so decision accuracy on negatives is 100% for every matching method here. What
these pairs test is the cheap pre-screen:

| negatives | degree sequence rejects | 1-WL rejects | spectrum rejects |
|---|---|---|---|
| transfer set (polymer / NCI) | 95.6% / 79.4% | 100% | 100% |
| `degree` tier (500 / 490 pairs) | 0% | 100% | 99.8% / 100% |
| `wl` tier (13 / 115 pairs) | 0% | 0% | 100% |

Building 1-WL-equivalent molecules is hard: only 13 of 500 polymers yielded one. That
fits the finding that 1-WL resolves these graphs up to symmetry. Nauty and bliss
certify every negative in under 1 ms.

**Known hard graphs** (`larger_hard_graphs_and_molecules`: 8 CFI pairs with
120–160 vertices, 8 Latin-square SRG pairs with 49–64, 169 larger NCI molecules):
nauty and bliss solve all of them. Every spectral, relaxation and flow method without
search scores 0% on CFI and Latin squares. Methods with search solve part of them:
individualizing coset flow 100% CFI / 37.5% Latin square, Klus–Sahai (4,096 states)
87.5% / 37.5%, anchor search 62.5–75% / 0%, proximal coset flow 25% / 0%.
