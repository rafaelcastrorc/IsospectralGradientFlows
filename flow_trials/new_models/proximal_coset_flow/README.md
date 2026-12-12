# Proximal coset flow

This model is the coset-projected flow for pairs whose spectra differ. Its second stage no longer needs a matrix that carries B exactly onto A. Each step solves a small least-squares problem that pulls the current matrix toward one that nearly does, and the stage runs two tracks of such steps, one over orthogonal matrices and one over doubly stochastic matrices.

Status on 12 December 2026: the code runs and its 10 tests pass on a CPU. Nothing in this model has been trained. Every number below uses the stored weights of the two-start flow in the flow stage and both tracks at their initialization. The test splits were not opened.

The result so far, on the 272 reference validation pairs of the repository's noise benchmark: the untrained model is correct on 89.0% of pairs after one swap, 84.2% at 2% of edges swapped and 69.1% at 5%. The two-start flow is at 0.4%, 0.0% and 0.4% on the same pairs, and the best of the repository's 24 stored methods at each of those levels is at 68.4%, 63.2% and 55.9%. At 10% the model reaches 20.6%, below the 35.7% of the convex relaxation `faq_convex`.

| File | Contents |
| --- | --- |
| `proximal_coset_flow.py` | The proximal step, the two tracks, the model, its decoder and its objective |
| `train.py` | Training with the repository's `fit`, with noisy pairs in training and validation |
| `evaluate_noise.py` | Evaluation on noisy copies of a validation split, beside the two-start flow |
| `test_proximal_coset_flow.py` | CPU tests |
| `evaluations/` | The rows behind the tables in this file |

The model imports `coset_projected_flow.py` and `workspace.py` from the sibling folder `coset_projected_flow`.

## Why the flows fail after one swap

The repository's noise benchmark removes edges of B and adds as many nonedges, then counts a pair as correct when the returned permutation maps A exactly onto the clean graph. On the 272 frozen reference validation pairs its stored results put the spectral two-start learned flow at 99.3% on clean pairs and at 0.4% after a single swap. Double-bracket flow matching is at 0% at every noisy level.

A drop that sharp at the smallest possible change is not the behaviour of a method that degrades with noise. It has two causes in the code, and neither is the flow's dynamics.

The first is a gate. The flow reads `isospectral_scores`, which are zero by construction when the spectra of A and B differ, and one swap makes them differ. The trained network then sees a pair with no spectral input. In a check outside this model, replacing that input by the ungated `spectral_scores`, with the same trained weights and nothing else changed, took the two-start flow on 56 noisy validation pairs from 0.0% to 28.6% correct at one swap and from 7.8% to 80.4% of vertices mapped as planted. At 2% of edges swapped the same change gave 16.1% correct and 68.8% of vertices. Most of the flow's ability is still there; the gate hides it.

The second is the decoder. It rounds inside the color classes that both graphs share and tries anchor guesses. After a swap the two graphs no longer share their refined colors, so the decoder falls back to one plain rounding of one matrix.

The coset-projected flow adds a third: its coset S(A, B) is empty when the spectra differ, and its second stage is skipped.

## The model

For any matrix M and bandwidth η > 0, the proximal step is

    prox_η(M) = argmin over X of |A X − X B|² + η² |X − M|²
              = U [ K ∘ (Uᵀ M V) ] Vᵀ,    K_ij = η² / ((λ_i − μ_j)² + η²),

where A = U diag(λ) Uᵀ and B = V diag(μ) Vᵀ. The closed form holds because the objective separates over the entries of Uᵀ X V. Three facts place it among methods the repository already has.

1. It is one implicit Euler step, of size 1/η² and started at M, of the gradient flow of the commutator energy |A X − X B|². For orthogonal X that energy equals |A − X B Xᵀ|², the energy the isospectral flows descend.
2. With equal spectra and η → 0 the kernel K becomes the indicator of equal eigenvalues, and the orthogonal polar factor of the step is the projection onto the coset S(A, B). The coset-projected flow is this model's limit.
3. Applied to the all-ones matrix, the step is the GRAMPA similarity of Fan, Mao, Wu and Xu up to the factor η², which is the repository's `grampa` baseline.

The second stage runs two tracks. Both use the proposal M_k of the coset-projected flow (a multiple of the current matrix, a normalized power of its positive entries, and a correction from a small equivariant network), and both have one learned bandwidth per step on a schedule that starts at 0.2 and ends at 0.02 in units of the spectral radius.

| Track | Step | Starts from |
| --- | --- | --- |
| Orthogonal | Q ← polar(prox_η(M_k(Q))) | The flow's two final matrices |
| Doubly stochastic | X ← Sinkhorn(prox_η(M_k(X)) / τ_k) | The all-ones matrix, and the spectral scores |

A pair with equal spectra takes the exact coset projection in the orthogonal track at every step, so the four matrices the coset-projected flow returns are unchanged for it; a test checks that they are equal entry for entry.

Three further changes follow from the causes above. The flow stage reads the ungated spectral scores when the spectra differ. The color mask is dropped for such a pair. The decoder first tries the matrices as the coset-projected flow does, and when nothing verifies it rounds each of the six matrices with Hungarian and keeps the permutation that leaves the fewest vertex pairs adjacent in one graph and not in the other. That count needs no label.

In training the model swaps edges of B in half of each batch, at levels drawn from one swap, 2%, 5% and 10%, and the objective still asks for the planted permutation of the clean graph. The repository's trainer samples isomorphic pairs only, so without this the bandwidths receive no gradient at all; a test checks both statements.

The doubly stochastic track adds 16,499 parameters to the coset-projected flow's 32,698, and the orthogonal track adds 13 bandwidths.

## Why I expect it to work

The stored flows lose nearly everything to a gate and to a decoder, as measured above, so the first gains do not depend on training.

The proximal step tolerates a perturbation that is small beside its bandwidth. One swap changes the adjacency matrix by a matrix of spectral norm at most 2, so by Weyl's inequality no eigenvalue of the raw graph moves by more than 2, and no normalized eigenvalue by more than 2 divided by the spectral radius. On the random validation graphs the median radius is 13.3 and on the block-model graphs 11.2, which puts that worst case near 0.15; typical shifts are far smaller. The kernel K gives a pair of eigenvectors a weight near 1 when their eigenvalues are within η and a weight that falls like η²/gap² beyond, so the eigenvector pairs that matched before the swap still dominate, where the gate gave them zero. The bound is weakest on trees, whose radius lies between 2.1 and 2.8. A single swap is a large change there: it disconnects the tree and closes a cycle.

The two tracks fail on different graphs. In a NumPy prototype of the two iterations, on the 272 reference validation pairs at 5% noise, the orthogonal iteration from the spectral scores solved 55% of regular pairs and 23% of random pairs; the doubly stochastic iteration from the all-ones matrix solved 6% and 89%. A regular graph's all-ones vector is an eigenvector, which leaves the GRAMPA start with almost no information, and the spectral scores are what separates its vertices. Decoding the two together by mismatch count solved 62% of all pairs at that level, against 30% and 48% for each alone.

Training has specific things to learn that the unlearned iteration cannot set per graph: the bandwidth of each step, the temperature of each Sinkhorn step, how hard to sharpen, and a correction that sees both graphs. The joint mode also lets the flow stage adapt to the ungated scores, which it never saw in training.

## Measured so far

All rows are one draw of the benchmark's noisy pairs (draw 0) on the frozen validation pairs, in percent of pairs for which the returned permutation maps A exactly onto the clean graph. The first two rows ran on this Mac's CPU; the rest are the repository's stored results for the same pairs and draw. Complete graphs have no nonedge to swap and are left out by the benchmark, which leaves 272 of the 276 reference pairs and 288 of the 292 hard-families pairs.

Reference validation, 272 pairs:

| Method | clean | 1 swap | 2% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- | --- | --- |
| Spectral two-start learned flow, this CPU | 97.4 | 0.4 | 0.0 | 0.4 | 0.0 | 0.0 |
| Proximal coset flow, second stage untrained | 100.0 | 89.0 | 84.2 | 69.1 | 20.6 | 0.0 |
| Stored: spectral two-start learned flow | 99.3 | 0.4 | 0.0 | 0.4 | 0.0 | 0.0 |
| Stored: double-bracket flow matching | 93.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Stored: spectral score network | 97.1 | 59.6 | 26.8 | 4.4 | 0.4 | 0.0 |
| Stored: `spectral_scores` | 85.7 | 51.8 | 23.5 | 2.2 | 0.0 | 0.0 |
| Stored: `grampa` | 66.2 | 36.4 | 13.2 | 0.7 | 0.0 | 0.0 |
| Stored: `faq_spectral` | 93.4 | 68.4 | 63.2 | 32.7 | 8.8 | 0.0 |
| Stored: `faq_convex` | 71.3 | 62.1 | 59.6 | 55.9 | 35.7 | 2.2 |

The same run by family, as pairs solved by this model:

| Family | clean | 1 swap | 2% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- | --- | --- |
| random | 64 / 64 | 64 / 64 | 64 / 64 | 57 / 64 | 22 / 64 | 0 / 64 |
| sbm | 64 / 64 | 63 / 64 | 62 / 64 | 58 / 64 | 25 / 64 | 0 / 64 |
| regular | 64 / 64 | 62 / 64 | 60 / 64 | 47 / 64 | 6 / 64 | 0 / 64 |
| structured | 16 / 16 | 15 / 16 | 12 / 16 | 10 / 16 | 3 / 16 | 0 / 16 |
| tree | 64 / 64 | 38 / 64 | 31 / 64 | 16 / 64 | 0 / 64 | 0 / 64 |

Two other measures of the same run:

| Measure | clean | 1 swap | 2% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- | --- | --- |
| No more mismatched vertex pairs than the planted permutation leaves (%) | 100.0 | 94.9 | 91.9 | 76.5 | 26.1 | 9.2 |
| Vertices mapped as planted, asymmetric graphs (%) | 100.0 | 98.7 | 96.8 | 89.3 | 46.3 | 8.0 |

The gap between the first of these rows and the table above is pairs where the model returned a permutation that fits the noisy pair at least as well as the planted one and is not the clean graph's isomorphism. A decoder that ranks by mismatches cannot prefer the planted one in those cases.

Hard-families validation, 288 pairs, levels up to 5% only:

| Method | clean | 1 swap | 2% | 5% |
| --- | --- | --- | --- | --- |
| Spectral two-start learned flow, this CPU | 92.7 | 0.0 | 0.0 | 0.0 |
| Proximal coset flow, second stage untrained | 95.1 | 82.6 | 77.8 | 64.2 |
| Stored: spectral two-start learned flow | 93.8 | 0.0 | 0.0 | 0.0 |
| Stored: double-bracket flow matching | 88.9 | 0.0 | 0.0 | 0.0 |
| Stored: spectral score network | 91.3 | 61.5 | 37.8 | 9.7 |
| Stored: `faq_spectral` | 88.2 | 64.6 | 59.7 | 30.9 |
| Stored: `faq_convex` | 67.4 | 58.7 | 56.2 | 52.8 |

The best of the 24 stored methods on these pairs is at 64.6%, 59.7% and 52.8% at the three noisy levels.

On the hard families the 16 strongly regular, Latin square and CFI pairs stay at 0 of 16 at every noisy level; the rest of the gain comes from the five families of the reference dataset.

Where these numbers come from matters for reading them. Nothing was trained, so they measure the ungated input, the two unlearned iterations with a small random correction, and the decoder. A NumPy prototype of the two iterations alone, outside the model and decoded the same way, reached 84.9%, 79.4%, 62.1% and 17.6% at one swap, 2%, 5% and 10% on the reference pairs. With a second start for each iteration the prototype reached 87.9%, 83.8%, 70.6% and 20.6%, within a point and a half of the model at every level.

The model took 0.52 s per pair on the reference pairs and the two-start flow 0.29 s, with other jobs sharing the CPU.

A four-update run of `train.py` on the CPU completed in 95 s and wrote its weights. It shows that the script runs, and nothing about what training gains.

## What it does not fix

Above 5% of edges swapped the convex relaxation is ahead: 35.7% against 20.6% at 10%. At 20% only the three FAQ variants solve any pair, 2.2% at most.

Trees are the weak family from the first swap: 38 of 64 at one swap, 16 of 64 at 5%, none at 10%. One swap disconnects a tree, and the bound on the shift of its normalized eigenvalues, 2 divided by a radius of 2.1 to 2.8, is several times the starting bandwidth.

Noisy strongly regular, Latin square and CFI pairs are not helped. The individualizing coset flow solves most of the clean ones by search, and that search stops at the first refinement of a noisy pair.

The learned parts have not been shown to add anything, because none has been trained. The prototype, which has no network at all, comes within a point and a half of the model.

Coverage is partial. This is one draw of three, on validation pairs only; the benchmark's sets of 96, 128 and 256 vertices and the hard families above 5% were not run. `evaluate_noise.py --draws 3` runs all three draws.

## How to run

```bash
cd /lambda/nfs/p1-isospectral/new_models/proximal_coset_flow
PYTHONPATH=../../P1_Isospectral_Gradient_Flows/src:../coset_projected_flow python -m pytest -q
python evaluate_noise.py --dataset reference                      # untrained second stage
python train.py --dataset reference --mode second_stage --device cuda
python evaluate_noise.py --dataset reference --draws 3 \
    --weights runs/weights/9624d142d7f6d6f3f1ba5aff/proximal_coset_flow/second_stage/best.pt
```

`train.py --mode joint` also trains the flow stage, and `--coset-weights` starts from a trained coset-projected flow. Validation during training runs on the clean validation pairs and on their noisy copies at one swap, 2% and 5%, so the selected weights are the best on both together.
