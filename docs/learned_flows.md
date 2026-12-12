# Can learned flow recover a graph after a few edges change?

**Start with RobustCayleyFlow.** It can reuse the strongest saved learned flow's weights, so we can separate three possible causes of failure before spending anything on fitting a new network. AssignmentFlow is a different bet. It lets the model keep multiple plausible correspondences open and revise them as surrounding matches improve.

Both are proposals. Neither variant has been trained or benchmarked. [Mermaid diagram](learned_flows.mmd) · [Robust Cayley code](../src/graph_matching/models/robust_cayley.py) · [Assignment code](../src/graph_matching/models/assignment_flow.py) · [Tests](../tests/test_learned_flow_variants.py)

## Where the current flow loses

The project's saved hard-family clean test summary gives 74.90% macro accuracy for the spectral two-start learned flow and 68.23% for double-bracket flow matching. Exact solvers already get 100% on that clean test. A clean win over those solvers would have to come from cost at the same quality.

The noisy results suggest a more promising place to look. I grouped the saved [validation outputs](../benchmark_results/9acf8ebd677608dde3fd9517/noise_validation) by the amount of damage that the true correspondence would leave in the observed graphs. These are **all 2,040 rows with planted_mismatched_edges equal to 2** per method. This pools settings and repeated draws. It is a different denominator from the 1,476 rows for the named one-swap setting.

| Existing method | Exact clean graph recovered | Median observed edge errors | At most two edge errors |
|---|---:|---:|---:|
| Spectral two-start learned flow | 0 / 2,040 | 87 | 3 |
| Spectral FAQ | 1,246 / 2,040 | 2 | 1,290 |
| Anchor-supervised score network with anchor search | 1,185 / 2,040 | 2 | 1,224 |

Each row had at least one finite score matrix. The [evaluation code](../src/graph_matching/benchmarks/evaluation.py) checks exact recovery against the hidden clean graph, including equivalent matches under symmetries. It measures edge errors against the graph we actually see. The difference between 1,290 and 1,246 for FAQ matters. A permutation can fit the noisy observation and still fail to recover the original graph. Neither proposed decoder sees the clean graph or the planted permutation.

These numbers identify a failure, without establishing its cause. The [spectral input](../src/graph_matching/solvers/spectral.py) goes to zero if the spectra fail a tolerance check. The [original decoder](../src/graph_matching/models/spectral_two_start_flow.py) tries joint colors and anchor guesses. If no candidate verifies exactly, it takes the first finite start's rounding. When joint colors are incompatible, that rounding is already unconstrained. A change to one edge can disable the spectral input and make exact verification impossible.

## 1. Robust Cayley flow

**Hypothesis.** Near a good match, a handful of wrong edges can pull the trajectory away from otherwise consistent evidence. Reduce that pull while retaining the learned correction and both determinant signs.

For symmetric, spectral-radius-normalized adjacencies A and B and orthogonal state T, let R = AT − TB. A correct clean permutation makes R zero. The proposed energy sums the following penalty over entries.

    ρδ(r) = δ² (sqrt(1 + (r/δ)²) − 1)
    ψδ(r) = dρδ/dr = r / sqrt(1 + (r/δ)²)
    F(T)  = (ψδ(R) B − A ψδ(R)) / 2

F is the negative half-gradient of that energy. Each residual contributes at most δ in magnitude before multiplication by A and B. The default δ is the pooled root-mean-square entry of A and B, floored at machine epsilon. The threshold is a hypothesis worth varying. It is fixed per pair. The model adds the original neural correction at every step and applies the repository's Cayley update. It keeps 45 steps at step size 0.5 and two starts of opposite determinant.

**Connection to the baseline.** As δ grows, F approaches ATB − (A²T + TB²)/2. Left multiplication by Tᵀ makes both added terms symmetric, so the skew projection in the Cayley update cancels them. This recovers the baseline analytic rotation at fixed network input. The new prior uses spectral_scores even for unequal spectra. The default decoder rounds both outputs independently and selects the smaller observed edge error, keeping the first on a tie.

**Grounding.** [Stochastic Iterative Graph Matching](https://proceedings.mlr.press/v139/liu21i.html) reports noisy yeast PPI node correctness of 83.1% before refinement, 84.7% at four iterations and 85.0% at nine. Its matchability weights depend on unmatched mass. Our full permutations have no unmatched mass. Local residuals give us a way to estimate disagreement that still varies. The bounded penalty is our proposal. The paper studied partial matching and node correctness, so it gives no estimate of whole-graph recovery here.

**Failure mode.** Early in a dense orthogonal trajectory, an edge edit can affect many residuals. Clipping can suppress useful corrections. Spectral vectors can also be unstable near repeated eigenvalues, and dropping anchor search could cost clean accuracy. Test these effects independently.

## 2. Assignment flow

**Hypothesis.** A model can delay a close decision until its neighbors give it better information. For example, a row split 50/50 between two candidates and one split 99/1 both sum to one. Entropy distinguishes them. The learned field sees uncertainty from both sides, so it can also tell when two vertices want the same destination.

The state Z contains match logits. C removes row and column means and adds back the grand mean. S is the ungated spectral alignment. The initial prior H bounds extreme scores. Each step of the shared vector field computes

    H = 3 tanh(sqrt(n) S / 3)                  Z₀ = C(H)
    P = exp(log_sinkhorn(Z, temperature, iterations))
    U = unit_rms(C(A P B))
    dZ/dt = U + C(MLP(P, H, U, |unit_rms(AP − PB)|, row entropy, column entropy, t))

The MLP shares weights across candidate pairs. Both entropies use renormalized probabilities and are scaled by log n for n ≥ 2. APB measures how well the neighbors support each match. The default uses eight Euler steps over unit time, twelve normalization rounds per step and temperature one. The feedback is recomputed after each step. One final Hungarian solve maximizes the sum of selected logits. Row and column offsets contribute the same total to every permutation, so centering cannot change the ranking.

**Grounding.** [Learning Permutations with Exponential Weights](https://jmlr.org/papers/v10/helmbold09a.html) updates assignment weights multiplicatively and rescales rows and columns. An additive step in logits multiplies positive weights by the exponential of the velocity times the step size at unit temperature. We borrow that update. Its online regret result does not apply to learned graph feedback. [Learning Unbiased Permutations via Flow Matching](https://arxiv.org/abs/2605.16755v2) motivates a projected velocity and discrete rounding. Here we project logits and use approximately normalized probabilities inside the field. We make no calibration claim. The project's empirical check on that paper remains unverified.

**Failure mode.** Soft assignments can average incompatible solutions. A symmetric graph may leave several equally plausible answers. Finite Sinkhorn iterations can leave marginal errors. A confidently wrong prior may persist, and eight steps may cost more than a direct network. The deterministic spectral start ignores the benchmark's random T0. Repeating it with different T0 values gives no extra coverage.

## What would count as a win?

1. **Isolate the decoder.** Apply decode_by_disagreement to the saved baseline's two score matrices on the same pairs. Compare with the original decoder. If most of the gain appears here, credit the decoder.
2. **Isolate the dynamics.** With identical weights and starts, change the spectrum switch, then the force. Cross both with the two decoders. For the assignment model compare the initial logits alone, graph support alone with learned=False, one learned step and eight learned steps. A one-step tie would undermine the case for repeated refinement.
3. **Compare fairly.** Include spectral FAQ, the anchor-supervised network with and without search, exact solvers on clean cases, the original two-start flow and double-bracket flow. Give a direct score model the same prior, inputs and decoding budget. [Learning Graph Matching](https://arxiv.org/abs/0806.2890) reported a roughly thousandfold inference cost gap favoring linear assignment in a 30-landmark House comparison at separation 90. That small comparison excluded learning costs. That result justifies keeping a cheap baseline. Its speed ratio cannot predict performance on our graphs.
4. **Select on validation, then freeze.** Compare clean, one-swap and heavier noise separately. Hold out graph families and larger sizes. Report family-by-size macro exact recovery, observed edge errors, vertex accuracy on asymmetric graphs, and paired uncertainty intervals clustered by original graph. Measure end-to-end latency and throughput separately on the same hardware, including spectral preprocessing, transfers, starts, normalization, search and rounding. The historical timing columns mix batching and hardware. They cannot support a speed claim.
5. **Reject a weak result.** Require an improvement over the strongest competing method at matched time, or lower total time at matched quality. Report any clean regression. Keep exact recovery primary. [Reflected diffusion on ranks](https://proceedings.mlr.press/v306/he26ax.html) illustrates how far metrics can diverge on another task, with 66.07% item correctness and 1.37% exact matches at length 200.

## How to use the code

These are importable models for [P1 at cdeb78d](https://github.com/rafaelcastrorc/P1_Isospectral_Gradient_Flows/tree/cdeb78d42a16bb2e826bda89ce31722c8e361403). They use the repository's DecodingModel interface. Existing benchmark registrations, saved results and weights are untouched. From the repo root with src on PYTHONPATH, the following constructs both models without fitting anything.

~~~python
from graph_matching.models.robust_cayley import RobustCayleyFlow
from graph_matching.models.assignment_flow import AssignmentFlow
from graph_matching.training.checkpoints import load_checkpoint

robust, metadata = load_checkpoint(
    RobustCayleyFlow(), "tests/data/spectral_two_start_flow_original.pt",
    device="cpu", expected_step=29000, freeze=True,
)
assignment = AssignmentFlow().eval()  # New weights are untrained.
~~~

Supply normalized A, B and orthogonal T0 of shape [n,n] or [batch,n,n]. Use evaluate_model_with_recovery with the repository's frozen cases for the decoder interface. The compatibility test uses the bundled original checkpoint, which need not be the checkpoint used for every saved benchmark. To reproduce the baseline configuration in RobustCayleyFlow set cutoff=None, strict_spectrum=True and original_decoder=True together.

For future fitting, the existing two_start_loss and reference_score_loss accept the respective outputs on clean cases. For noisy supervision, compute symmetry and reachable starts from the clean training target. The existing two_start_loss infers odd automorphisms from batch B, which can give a different answer after corruption. Keep clean targets out of all model and decoder inputs. No noisy training pipeline is included.

Run only the synthetic and compatibility checks with

~~~sh
PYTHONPATH=src python -m pytest -q tests/test_learned_flow_variants.py
~~~

## Saved evidence

Isospectral Gradient Flows, project afebc6f8-29a1-4644-b229-af8174415797, revision 20. These are the saved literature records used for the design. The model equations and proposed comparisons above are new hypotheses.

| Paper | Saved review ID | Revision | Evidence used |
|---|---|---:|---|
| Stochastic Iterative Graph Matching | dacf63eb-9468-56f0-90bd-c5fd09ffafb6 | 2 | Noisy ablation and the limitation of matchability weights |
| Learning Permutations with Exponential Weights | 9c832a33-217c-5f7b-a48b-8565730cf344 | 3 | Matrix scaling and limitations of the sampling procedure |
| Learning Unbiased Permutations via Flow Matching | c42b073a-59f4-5d9c-8df5-cef52d6b350c | 3 | Geometry, rounding and calibration caveats |
| Learning Graph Matching | 52f84eb4-4061-501b-9958-10a9c39016d4 | 2 | House inference comparison and timing boundaries |
| Learning Permutation Distributions via Reflected Diffusion on Ranks | 2ec09c92-fc74-5458-ad0c-84a975352323 | 2 | Exact and per-item metrics |
