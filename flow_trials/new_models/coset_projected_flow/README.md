# Coset-projected flow

This model adds a second stage to the spectral two-start learned flow. After the flow's 45 Cayley steps, 12 learned steps move inside the set of orthogonal matrices that carry B exactly onto A, toward the points of that set with no negative entry. Those points are the isomorphisms.

Status on 12 December 2026: the code runs and its 14 tests pass on a CPU. The coset stage has not been trained, and no GPU run has been made. Every "untrained" number below uses the stored weights of the two-start flow with the coset stage at its initialization. The test splits were not opened.

| File | Contents |
| --- | --- |
| `coset_projected_flow.py` | The model, its decoder and its training objective |
| `train.py` | Training with the repository's `fit` |
| `evaluate.py` | Evaluation with the repository's `evaluate_model`, beside the two-start flow |
| `workspace.py` | Finds the checkout, its datasets and its trained weights |
| `test_coset_projected_flow.py` | CPU tests |
| `evaluations/` | The validation rows behind the tables in this file |

## Where the current flows lose

The repository's stored results (`benchmark_results/`), as percent of pairs solved per graph family. Each cell is validation / test.

Hard-families dataset (292 validation pairs, 1,318 test pairs):

| Method | random | regular | sbm | tree | structured | cfi | hard_srg | latin_square | Macro |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Spectral two-start learned flow | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 90 / 64 | 0 / 0 | 0 / 0 | 0 / 0 | 75.38 / 74.90 |
| Schrödinger bridge | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 65 / 45 | 0 / 0 | 0 / 0 | 0 / 0 | 71.54 / 71.94 |
| Double-bracket flow matching | 100 / 100 | 97 / 100 | 100 / 100 | 100 / 100 | 30 / 23 | 0 / 0 | 0 / 0 | 0 / 0 | 65.67 / 68.23 |
| Spectral score network with anchor search (not a flow) | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 36 / 18 | 50 / 50 | 90.51 / 86.77 |

Reference dataset (276 validation pairs, 1,302 test pairs):

| Method | random | regular | sbm | tree | structured | Macro |
| --- | --- | --- | --- | --- | --- | --- |
| Spectral two-start learned flow | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 90 / 64 | 98.00 / 92.80 |
| Schrödinger bridge | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 65 / 55 | 93.00 / 91.00 |
| Double-bracket flow matching | 100 / 100 | 98 / 99 | 100 / 100 | 98 / 100 | 25 / 23 | 84.38 / 84.29 |

The learned flows solve nearly every random, regular, block-model and tree pair. What they miss sits in four families: structured (circulants, complete graphs, cocktail party graphs, Möbius ladders), CFI, strongly regular and Latin square graphs. All four have repeated eigenvalues. On the reference test split the structured family alone accounts for the whole 7.2 points the two-start flow is short of 100.

## Why the flows stall on those graphs

For an isomorphic pair A = P B Pᵀ, the orthogonal matrices Q with Q B Qᵀ = A form the coset S(A, B) = P · C_O(B), where C_O(B) is the group of orthogonal matrices that commute with B. The double-bracket flow converges to S, and its generator vanishes there (theory review, Theorems 2 and 3). When B has n distinct eigenvalues, S is the 2ⁿ sign patterns in the eigenbasis of B; a Haar start lands on each with equal probability (Theorem 4), and no velocity field that sees Θ only through Θᵀ A Θ does better (Corollary 4b). The two-start flow gets past this by reading the isospectral scores, and that is why it reaches 100% on the families with simple spectra.

With repeated eigenvalues S is a manifold: a product of orthogonal groups O(μ_k), one per eigenvalue of multiplicity μ_k, of dimension Σ μ_k (μ_k − 1) / 2 (Klus and Gelss 2025, Remark 3.6). That is 16 for the Petersen graph, 529 for the cocktail party graph on 48 vertices and 381 for a strongly regular graph with parameters (40, 12, 2, 4). On this manifold the alignment energy and its gradient are zero. Eigenvectors are defined only up to a rotation inside each eigenspace, so scores built from them do not say where on S the permutations are. A flow that arrives at S has nothing left to follow.

Record T03 of the literature review (Klus and Gelss) makes the same diagnosis and proposes the remedy this model implements: reach S first, then move inside S along an energy that is extremal only at the isomorphisms. The review left one step open, whether that energy has other local optima on S. The measurements below answer it for the benchmark's graphs.

## The model

Stage 1 is the spectral two-start learned flow without changes, so its trained weights load into it (16,225 parameters).

Stage 2 works on S directly. With eigenvectors A = U diag(λ) Uᵀ and B = V diag(λ) Vᵀ,

    S(A, B) = { U W Vᵀ : W orthogonal and block diagonal over the equal eigenvalues },

so S is known in closed form before any flow runs. The point of S with the largest inner product with a matrix M is U · polar(blocks of Uᵀ M V) · Vᵀ, which costs one singular value decomposition; for a one-by-one block the polar factor is a sign. Write Π_S for this projection and s = √n · Q. The stage projects the flow's final matrix onto S and then takes 12 steps

    M_k = ρ_k · s + g_k · relu(s)³ / rms + F(A, B, Q, k, spectral scores, color mask)
    Q ← Π_S(M_k)

The middle term is the gradient of Σ relu(Q_ij)⁴. For an orthogonal Q that sum is at most n, with equality only at permutation matrices, and a permutation matrix inside S is an isomorphism. F is a correction network with the architecture of the flow's (16,473 parameters with the per-step scalars ρ_k and g_k), and its last layer starts near zero. The color mask marks the vertex pairs that color refinement allows; the stage zeroes the other entries of M_k.

Four properties follow from the construction. The tests check the first three.

1. Every matrix of the stage satisfies Q B Qᵀ = A to rounding error. The stage cannot leave S.
2. With F = 0 a step never lowers Σ relu(Q_ij)⁴. The function is convex and the step maximizes its linearization over S, which is the Frank–Wolfe argument. Over 40 steps on five graphs the largest decrease was 1.2e-13.
3. The projection has a derivative that divides only by sums of singular values, so training does not fail when two blocks share a singular value. It matches finite differences in float64.
4. A projection can flip the sign of a one-dimensional block or the determinant of a larger one. A Cayley step cannot, which is why the two-start flow needs two starts and supervises each only where it can arrive. Here either start can reach the planted permutation, and the objective supervises both.

A pair whose spectra differ, such as a noisy pair, has no coset. Its matrices skip the stage and the model returns the flow's.

The decoder is the two-start flow's (color classes, then up to four anchor guesses per matrix). It tries the stage's two matrices and then the flow's two.

The training objective adds to the flow's own objective, for each start's final stage matrix, the same three terms (supervision on pairs with one correct permutation, reconstruction, 0.05 times the entropy) and the permutation deficit 1 − Σ relu(Q_ij)⁴ / n along the stage's path. The deficit needs no label. In the hard-families training pool none of the 28 structured graphs, none of the 12 CFI graphs and none of the 6 Latin square graphs has a single correct permutation, so the supervision term is masked on all of them and the deficit is the only term that tells the stage which matrices are answers.

## Why I expect it to work

The constraint is exact and costs nothing to learn. The 45-step flow has to learn to approach S and reaches it only approximately. The stage starts on S and stays there, so all of its capacity goes into choosing a point of S.

Inside S the answer is marked by sign alone. A matrix of S with no negative entry is an isomorphism, so the stage needs only a one-sided energy, and that energy has an ascent step with a guarantee. The untrained stage already does useful work, and training has to learn corrections only where plain ascent stalls.

The untrained stage closes the structured gap on validation. The tables in the next section show 20 of 20 structured pairs on both datasets, against 15 of 20 for the flow on the same machine.

The model starts at the level of the trained flow and cannot fall below it on a pair the flow solves, because the decoder still tries the flow's matrices. To separate the stage's effect from the extra decoding, `evaluate.py` also reports the model with its decoder limited to the stage's two matrices, which is the decoding effort of the two-start flow. The gain is the same in that row.

## Measured so far

Validation pairs, this Mac's CPU, coset stage untrained. Each cell is pairs solved.

Hard-families validation:

| Family | Two-start flow | Coset flow, equal decoding | Coset flow |
| --- | --- | --- | --- |
| random, regular, sbm, tree | 256 / 256 | 256 / 256 | 256 / 256 |
| structured | 15 / 20 | 20 / 20 | 20 / 20 |
| cfi | 0 / 3 | 1 / 3 | 1 / 3 |
| hard_srg | 0 / 11 | 0 / 11 | 0 / 11 |
| latin_square | 0 / 2 | 0 / 2 | 0 / 2 |
| Macro accuracy | 73.08% | 78.21% | 78.21% |

Reference validation:

| Family | Two-start flow | Coset flow, equal decoding | Coset flow |
| --- | --- | --- | --- |
| random, sbm | 128 / 128 | 128 / 128 | 128 / 128 |
| regular | 63 / 64 | 64 / 64 | 64 / 64 |
| tree | 63 / 64 | 64 / 64 | 64 / 64 |
| structured | 15 / 20 | 20 / 20 | 20 / 20 |
| Macro accuracy | 94.38% | 100.00% | 100.00% |

The baseline column is lower than the stored results (75.38% and 98.00%), which come from a GPU. The pairs that differ are in the structured, regular and tree families; I did not trace the cause. The comparison inside each table is on one device with one set of weights. Running `evaluate.py` on the GPU gives the same comparison against the stored baseline.

The stage alone, from random starts and without the flow, is less reliable. In 16 Haar starts per graph the untrained iteration reached a permutation 16 times on the circulant C48(1, 2), 15 times on the cocktail party graph on 48 vertices and on the 24-vertex prism, 4 times on the Petersen graph and on the circulant C24(1, 5), and once on a random tree with 24 vertices. Running 300 steps instead of 12 changed none of these counts. So the energy does have fixed points on S that are not permutations, which answers the review's open question in the negative for these graphs. In the full model the flow's matrix is a better start than a random one and the decoder finishes near misses. The correction network exists to learn the way out of the remaining fixed points, and whether it does is what training will show.

## What it does not fix

Strongly regular and Latin square graphs stay at 0 of 13 on validation. In a separate prototype, eight sharpening rules (cube, one-sided cube, one-sided square, annealed powers, added noise and others) from 16 random starts on each of five strongly regular pairs solved none, and the energy stalled near 0.55 of its maximum. The coset of these graphs has dimension of order n², and the theory review says the approach degenerates on them, as every spectral method does. They need individualization, which pins a vertex pair and shrinks the coset. That is the subject of the next model.

Noisy pairs are untouched by construction. The stored noise benchmark has the two-start flow near 0% from one edge swap onward, and this model returns the same matrices there. A third model is planned for noise.

CFI is at 1 of 3. The stored score network with anchor search solves all three, so a deeper search than four anchor guesses is known to be enough; the stage alone is not.

The effect of training is unknown. The smoke test ran 6 updates on the CPU, enough to show that the objective, the gradients, the checkpoints and the resume path work, and nothing more.

The stage adds one n × n decomposition per step and start, computed in float64 on the CPU. On this machine a hard-families validation pair took 0.30 s against 0.23 s for the flow alone.

## How to run

On the `p1-isospectral` filesystem this folder is `new_models/coset_projected_flow`, and `workspace.py` finds the checkout at `/lambda/nfs/p1-isospectral/P1_Isospectral_Gradient_Flows`. Elsewhere pass `--repo`. Nothing is written into the checkout; datasets are extracted into `work/` here. The scripts need the checkout's Python environment (on the Lambda image, torch from the cu128 wheel index).

```bash
cd /lambda/nfs/p1-isospectral/new_models/coset_projected_flow
PYTHONPATH=../../P1_Isospectral_Gradient_Flows/src python -m pytest -q
python evaluate.py --dataset hard_families --split validation
python evaluate.py --dataset reference --split validation
python train.py --dataset hard_families --mode coset_stage
python evaluate.py --dataset hard_families --split validation \
    --weights runs/weights/9acf8ebd677608dde3fd9517/coset_projected_flow/coset_stage/best.pt
```

A suggested order:

1. Run `evaluate.py` on the GPU for both datasets. That reproduces the tables above against the stored baseline.
2. Train with `--mode coset_stage`. The flow stays frozen with its stored weights, so each update needs no backward pass through the 45 Cayley steps. The settings are the repository's reference settings (40,000 updates). The stored hard-families round of the two-start flow was selected at update 2,000, so the validation line printed every 1,000 updates is worth watching; the same command resumes an interrupted run.
3. If the stage plateaus with structured or CFI pairs unsolved, train with `--mode joint`, which also trains the flow from its stored weights.

`--split test` needs `--confirm-test`. The repository keeps the test splits for a final report of a model whose settings are fixed on validation, and these scripts follow that rule.

Training time is measured only on a CPU: 6 updates took 79 s, most of it the frozen flow's forward pass. There is no GPU measurement yet.
