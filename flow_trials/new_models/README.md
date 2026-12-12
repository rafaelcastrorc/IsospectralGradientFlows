# New models for the learned flow

Three models built on the spectral two-start learned flow of `P1_Isospectral_Gradient_Flows` (main at `cdeb78d`). Each folder holds the code, CPU tests, an evaluation script, the validation rows it produced, and a `README.md` that explains why the model should work and what was measured.

| Folder | What it adds | What it targets |
| --- | --- | --- |
| `coset_projected_flow` | A second stage of learned steps inside the set of orthogonal matrices that carry B exactly onto A | Symmetric graphs with repeated eigenvalues: the structured family and CFI |
| `individualizing_coset_flow` | A depth-first individualization search in the decoder, ordered by the flow's matrices | Strongly regular and Latin square graphs |
| `proximal_coset_flow` | A proximal step that replaces the exact set by a soft one, two tracks, and noise in training | Pairs with swapped edges, where the stored flows are at 0% |

The second and third models import `coset_projected_flow/coset_projected_flow.py` and `coset_projected_flow/workspace.py`, so the three folders must stay side by side.

State on 12 December 2026. Every number in the three files comes from this Mac's CPU, with the stored weights of the two-start flow and every new stage untrained. No GPU run was made, no model was trained beyond checks of the two training scripts of six and four updates, and the test splits were not opened.

Validation results so far. The clean rows are macro accuracy over family and size, the repository's validation score; the noisy rows are percent of pairs for which the returned permutation maps A exactly onto the clean graph.

| Benchmark | Spectral two-start learned flow | New model, untrained second stage |
| --- | --- | --- |
| Hard families, clean (292 pairs) | 73.08 on this CPU, 75.38 stored | 78.21 coset-projected; 97.18 individualizing, 256 states |
| Reference, clean (276 pairs) | 94.38 on this CPU, 98.00 stored | 100.00 coset-projected |
| Reference, one swap / 2% / 5% of edges (272 pairs, one draw) | 0.4 / 0.0 / 0.4 | 89.0 / 84.2 / 69.1 proximal |
| Hard families, one swap / 2% / 5% of edges (288 pairs, one draw) | 0.0 / 0.0 / 0.0 | 82.6 / 77.8 / 64.2 proximal |

Two cautions for reading the table. On the hard families the second model's gain belongs to its search: the search with no model reaches 99.23%. And the third model's noisy numbers come from an ungated input, two unlearned iterations and a decoder, with nothing trained. The best of the repository's 24 stored methods on the same noisy pairs is at 68.4 / 63.2 / 55.9 on the reference pairs and 64.6 / 59.7 / 52.8 on the hard families; at 10% of edges swapped the convex relaxation `faq_convex` is ahead of the third model, 35.7 against 20.6.

The folders expect the checkout at `../P1_Isospectral_Gradient_Flows` relative to this folder, which is where it is on the `p1-isospectral` storage; `--repo` points elsewhere. The image needs PyTorch, NumPy, SciPy, pandas, NetworkX, pynauty, joblib and pytest.
