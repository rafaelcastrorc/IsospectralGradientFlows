# Person 2: real-world graphs (polymers, molecules, harder negatives)

This folder builds on `feature/package-and-graph-matching-methods` (PR #7). It uses that
branch's `graph_matching` package, its trained weights and `gi_transfer_pairs.zip`,
which contains Ronghan's OPC polymer pairs and the NCI molecule pairs. It adds three
things those pair sets don't have:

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
   spectrum is simple.
3. **Every method on the real-world positives, clean and noisy**, with the existing
   weights of both frozen datasets: reference models, plus hard-families models with the
   prefix `hf_`. Noise is `make_noisy_cases` at 1 swap, 2%, 5% and 10% (draw 0). The
   negatives get a decision table: what the cheap invariants (degree sequence, 1-WL,
   spectrum) reject, and how long nauty and bliss take to certify each pair.

No setting was chosen on these pairs: the methods run with the package defaults
(ANCHOR_STATES=32, Hungarian recovery, latest weight round).

## Run

```bash
python real_world_graphs/build_hard_negatives.py   # ~20 min, writes data/ and results/graph_symmetry.csv
python real_world_graphs/run_benchmark.py          # clean + noise + negatives; --limit 20 for a smoke test
python real_world_graphs/analyze.py                # results/SUMMARY.md, table_*.csv, *.png
```

Requirements: the PR #7 environment (torch, numpy, scipy, pandas, networkx, pynauty,
igraph, matplotlib), plus `tabulate` for the markdown summary. On Windows, pynauty does
not build. The results here came from a Windows machine that used a local pynauty
stand-in backed by igraph's bliss (an exact canonical labeling too), so the `nauty`
rows on this machine are bliss underneath.

## Files

| Path | What |
|---|---|
| `rwg/invariants.py` | 1-WL, WL equivalence, cospectrality, symmetry statistics |
| `rwg/hard_negatives.py` | degree and 1-WL-equivalent partner construction |
| `rwg/data.py` | loading the transfer sets and rebuilding hard negatives |
| `results/*_clean_rows.csv.gz` | per pair × method rows (`result_row` columns + set) |
| `results/*_noise_rows.csv.gz` | the same under noise (`level`, `removed_edges`, ...) |
| `results/*_negative_decisions.csv` | per negative pair: invariant rejections, certificate time |
| `results/SUMMARY.md` | all summary tables |

## Findings

All tables are in `results/SUMMARY.md`. Percentages are exact matches of A onto B.
Polymer graphs have 10–256 vertices (median 93); NCI molecules have 8–51 (median 23).

**Size and symmetry.** About 10% of graphs in both sets are asymmetric. Polymers are
far more symmetric: |Aut| reaches 10^30 (median 10^1.8), and only 4.6% have a simple
spectrum, against 25% of the NCI molecules. On every graph, the 1-WL color classes are
exactly the automorphism orbits, so 1-WL alone separates every vertex that symmetry
does not tie.

**Clean positives** (reference weights; `hf_` = hard-families weights):

| method | NCI | polymer | polymer 129–256 vertices |
|---|---|---|---|
| nauty / bliss | 100 | 100 | 100 |
| spectral score network + anchor search | 100 | 99.4 | 98.1 |
| spectral anchor search | 100 | 99.6 | 98.8 |
| spectral score network (no search) | 78.2 | 88.0 | 81.9 |
| FAQ, convex start | 85.2 | 90.0 | 76.9 (1.2 s per pair) |
| FAQ, spectral start | 77.2 | 90.2 | 92.5 |
| Klus–Sahai (32 states) | 94.6 | 58.4 | 31.2 |
| spectral | 53.8 | 79.8 | 85.0 |
| GRAMPA | 38.0 | 34.8 | 15.6 |
| learned flow + recovery | 59.4 | 11.0 | 0 |
| recovery only | 29.0 | 4.4 | 0 |
| Brockett | 0.2 | 0 | 0 |

- The learned flow does not transfer to larger graphs. Training used 16–48 vertices;
  on polymers above 64 vertices it matches about 1% of pairs.
- Symmetry hurts the relaxation methods most. GRAMPA gets 100% on asymmetric graphs
  but 26–31% on symmetric ones, and Klus–Sahai 100% vs 53% on polymers.

**Noise** (`as_good_as_planted`, B with edges swapped). Real molecules are sparse
(edges ≈ vertices), so one swap is a large change. With 1 swap on polymers, the best
method is FAQ with a spectral start at 13.6%; the spectral score networks reach 3–7%,
and the learned flow 0.4%. On NCI, the best methods reach 17–26% at 1 swap and
7–9% at 10%.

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
certify every negative in about 1 ms.

**Known hard graphs** (`larger_hard_graphs_and_molecules`: 8 CFI pairs with
120–160 vertices, 8 Latin-square SRG pairs with 49–64): nauty and bliss solve all of
them. Every spectral, relaxation and flow method scores 0%. Anchor search solves CFI
(50% with reference weights, 87.5–100% with hard-families weights) but no Latin-square
pair. The hard-families models were trained on smaller CFI and Latin-square graphs, so
these pairs are larger graphs of families those models have seen, not new families.
