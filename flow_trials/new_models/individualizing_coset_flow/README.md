# Individualizing coset flow

This model is the coset-projected flow with one addition to its decoder: when no matrix of the flow verifies, a depth-first search individualizes one vertex pair at a time, refines colors after each choice, and stops at a verified isomorphism or at its budget of states. It has no new parameter. A checkpoint of the coset-projected flow loads into it.

Status on 12 December 2026: the code runs and its 11 tests pass on a CPU. The numbers below use the stored weights of the two-start flow and an untrained coset stage. The test splits were not opened.

The result to keep in mind before reading further: on the hard-families validation pairs the search raises macro accuracy from 78.21% to 97.18%, and the search alone, with no model at all, reaches 99.23%. On these families the gain belongs to the search. The flow's scores do not yet order the search's candidates better than chance.

| File | Contents |
| --- | --- |
| `individualizing_coset_flow.py` | The search and the model |
| `evaluate.py` | Evaluation beside the coset-projected flow, the search in index order and the search alone |
| `test_individualizing_coset_flow.py` | CPU tests |
| `evaluations/` | The validation rows behind the table in this file |

The model imports `coset_projected_flow.py` and `workspace.py` from the sibling folder `coset_projected_flow`.

## What the flows cannot do

The coset-projected flow leaves strongly regular and Latin square graphs at 0 of 13 validation pairs, and the spectral two-start flow, the Schrödinger bridge and double-bracket flow matching are at 0 there too. Three facts say this is not a matter of training.

On a strongly regular graph every closed-walk count is the same at every vertex, and color refinement gives all vertices one color. The theory review states the consequence for this project in Theorem 16 and Problem 8: a direction outside the Krylov space of the equivariant anchor vectors is a fair coin for any dynamics of this type, and on walk-regular graphs no closed-walk feature anchors anything.

The set the flow moves in is large and rugged. For a strongly regular graph with parameters (40, 12, 2, 4) the coset S(A, B) has dimension 381. Eight sharpening rules from 16 random starts each solved none of five strongly regular pairs, and the energy stalled near 0.55 of its maximum.

A deterministic equivariant model cannot output one permutation for an instance with symmetries (literature review, records E02 and E04, Kaba and Ravanbakhsh 2023 and Xie and Smidt 2025). It can output only something every automorphism fixes. Record E04 names the remedy: hand the model an explicit object that breaks the symmetry.

Individualization is that object. Fixing that vertex i of A maps to vertex j of B removes every isomorphism that disagrees, and color refinement spreads the choice through both graphs.

## The search

`individualization_search` works on the two graphs as a disjoint union.

1. Refine the colors of both graphs together. If a color has different sizes in A and in B, the choices so far are wrong; go back.
2. If every color holds one vertex, the coloring is a permutation. Verify it against A and B.
3. Otherwise take the smallest color with several vertices. Take in it the vertex of A whose best score is largest, and try its candidates in B in the order of their scores.

Each refinement after a choice counts as one state. The scores are the entrywise largest of the four matrices the model returns. A returned permutation is always verified, so the hashing inside the refinement can waste a state and can never return a wrong answer. Two graphs that are not isomorphic, such as the 4 × 4 rook's graph and the Shrikhande graph, exhaust the search and return nothing; a test checks this.

One state costs one color refinement of 2n vertices. That is much cheaper than a state of the repository's anchor search, which computes anchored spectral scores and a Hungarian assignment, so budgets in states are not comparable between the two. Seconds per pair are.

## Measured so far

Hard-families validation, this Mac's CPU, coset stage untrained. Each cell is pairs solved.

| Family | Coset flow | This model, 32 states | This model, 256 states | Index order, 256 states | Search alone, 256 states |
| --- | --- | --- | --- | --- | --- |
| random, regular, sbm, tree | 256 / 256 | 256 / 256 | 256 / 256 | 256 / 256 | 256 / 256 |
| structured | 20 / 20 | 20 / 20 | 20 / 20 | 20 / 20 | 20 / 20 |
| cfi | 1 / 3 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |
| hard_srg | 0 / 11 | 4 / 11 | 8 / 11 | 10 / 11 | 10 / 11 |
| latin_square | 0 / 2 | 0 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |
| Macro accuracy | 78.21% | 89.23% | 97.18% | 99.23% | 99.23% |

For comparison, the repository's stored results on the same pairs have the spectral two-start learned flow at 75.38% and the best learned method, the spectral score network with anchor search, at 90.51%, with 4 of 11 strongly regular pairs and 1 of 2 Latin square pairs.

"Index order" is this model with its candidates tried in the order of B's vertex numbers. "Search alone" is the search run on the two graphs with no model, and it took 0.013 s per pair.

The model's scored order solved two fewer strongly regular pairs than index order. Index order has no special standing either: with five random candidate orders the search alone solved 9 to 11 of the 11 strongly regular pairs at 256 states and 4 to 6 at 32 states. The scored order's 8 and 4 are at or below the bottom of those ranges. The honest reading is that the flow's matrices carry no usable information about which vertex pairs extend to an isomorphism on these graphs, which is what Theorem 16 predicts for a flow with no anchor.

## Why build it

The benchmark's hard families measure two different things, and this model separates them. Symmetric graphs with many isomorphisms (the structured family) are solved by the flow: the coset stage reaches 20 of 20 with no search. Walk-regular graphs with few isomorphisms are solved by individualization and by nothing continuous tried so far. A flow-based method no longer has to score zero on 5 of the 26 validation groups to be compared on the rest.

The search also gives the flow a training target it did not have. With every choice right, the search needs one state per level, which is at most 4 states on the strongly regular validation pairs and at most 7 on the CFI pairs. In index order it needed a median of 142 states at n = 26 and 182 at n = 40. The gap between those is what a learned ordering could close, and states-to-solution measures it directly. The natural label is the orbit matrix of each training graph, with entry (i, j) positive when some isomorphism maps i to j; nauty computes it, and it is defined for the symmetric graphs whose planted permutation the current objective has to mask. That objective is not implemented here. Whether the flow's network can predict orbits on strongly regular graphs is open, and Theorem 16 is a reason for doubt unless individualized features are fed back to it.

## What it does not fix

One strongly regular pair on 40 vertices needs more than 256 states in index order; the search solved all 11 pairs within 4,096 states in a separate run. An exact solver does not have this problem: nauty and bliss solve every pair of the benchmark.

Noisy pairs are untouched. Their colors disagree at the first refinement, so the search returns nothing at once and the model's answer is the coset-projected flow's.

The learned part of this model is the ordering, and today it adds nothing. A reader who wants the best number on the hard families should take the search with index order, or nauty.

## How to run

```bash
cd /lambda/nfs/p1-isospectral/new_models/individualizing_coset_flow
PYTHONPATH=../../P1_Isospectral_Gradient_Flows/src:../coset_projected_flow python -m pytest -q
python evaluate.py --dataset hard_families --split validation
python evaluate.py --dataset hard_families --split validation \
    --weights ../coset_projected_flow/runs/weights/9acf8ebd677608dde3fd9517/coset_projected_flow/coset_stage/best.pt
```

There is no training script: the weights are those of the coset-projected flow, trained with its `train.py`. `--search-states` sets the budgets to report, and `--split test` needs `--confirm-test`.
