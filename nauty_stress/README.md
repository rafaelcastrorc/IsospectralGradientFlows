# Testing nauty and the frozen learned flow

Each pair consists of a simple undirected graph and a random relabeling. The runner first verifies the planted permutation on the raw adjacency matrices. It then gives each method one attempt. A successful output can be any permutation preserving every edge and nonedge.

## Observed results

With a 10-second nauty deadline, 18 of 22 pairs produced verified matches. Four timed out, comprising both relabelings of the 128-vertex rook–Shrikhande union and both relabelings of the 384-vertex augmented Miyazaki graph. Separate 60-second retries of seed 7301 from each family also timed out. Stack snapshots taken after 30 seconds in both retries showed the native canonical-label call on the relabeled graph A. A random 6-regular graph with the same 128 vertices and 384 edges as the union took approximately 11 milliseconds per pair.

The frozen flow recovered 2 of 22 pairs. Both were 32-vertex Erdős–Rényi controls. The completed assignments on the four nauty timeouts all had edge mismatches. Full primary measurements are in [results.csv](results.csv), with longer-limit measurements in [rook_retry.csv](rook_retry.csv) and [miyazaki_retry.csv](miyazaki_retry.csv). The 384-vertex Miyazaki pair with seed 7302 was rerun because of a worker-launch error during the first attempt. The primary table counts only its completed rerun.

### 180-second follow-up

The four previously timed-out pairs were rerun with the same inputs and a 180-second deadline per call. The two 384-vertex augmented Miyazaki pairs finished in 92.3 and 92.8 seconds. Both 128-vertex rook–Shrikhande pairs reached the deadline. At 90 seconds, those two calls were still computing the first graph's canonical labeling. The four retries ran concurrently on separate physical CPU cores of the same machine. [Retry results](nauty_retry_180.csv) · [Runtime chart for all 22 pairs](nauty_runtime.png)

### Nauty runtime by graph pair

Each seed column is a separate pair. The table uses the original timings for the 18 calls that completed within 10 seconds and the 180-second retry timings for the other four. Across both stages, nauty returned verified matches for 20 of 22 pairs. A timeout gives a lower bound on solve time.

| Graph | Vertices | Edges | Seed 7301 | Seed 7302 |
|---|---:|---:|---:|---:|
| Rook–Shrikhande union | 32 | 96 | 0.59 ms | 0.58 ms |
| Rook–Shrikhande union | 64 | 192 | 2.27 ms | 1.32 ms |
| Rook–Shrikhande union | 96 | 288 | 3.31 s | 5.51 s |
| Rook–Shrikhande union | 128 | 384 | ≥180 s (timeout) | ≥180 s (timeout) |
| Augmented Miyazaki | 96 | 152 | 2.33 ms | 2.15 ms |
| Augmented Miyazaki | 288 | 456 | 1.41 s | 1.46 s |
| Augmented Miyazaki | 384 | 608 | 92.28 s | 92.76 s |
| Erdős–Rényi control | 32 | 206 | 0.83 ms | 0.73 ms |
| Erdős–Rényi control | 128 | 3,245 | 3.04 ms | 4.99 ms |
| Erdős–Rényi control | 384 | 29,233 | 26.78 ms | 28.30 ms |
| Random 6-regular control | 128 | 384 | 11.08 ms | 11.43 ms |

The 128-vertex rook–Shrikhande union and the random 6-regular control have the same vertex count, edge count, and degree at each vertex. Their timings differed by over four orders of magnitude, illustrating the effect of graph structure on this canonical-labeling implementation.

## Fixed 128-vertex regression case

Run the standalone test from the workspace root. It loads the exact seed-7301 fixture, checks its hash, and verifies the planted isomorphism before running any solver. The assertion enabled by `--expect-timeout` applies to the uncolored call. Each whole-graph call gets its own deadline.

```bash
.venv/bin/python P1_Isospectral_Gradient_Flows/nauty_stress/rook_shrikhande_case.py \
  --timeout 10 --expect-timeout --trace
```

### Where the search spends its time

The fixture consists of four 16-vertex rook graphs and four 16-vertex Shrikhande graphs. Every vertex has degree six, so ordinary neighbor-count refinement starts with one cell containing all 128 vertices and cannot split it on its own. Within either component, any two distinct vertices have two common neighbors. The component types differ in their four-vertex cliques. Each rook graph has eight and each Shrikhande graph has zero. Nauty's individualization-refinement search can split the initial cell by singling out vertices, but the first path still had a target cell of 112 vertices after resolving one component. [McKay and Piperno, *Practical graph isomorphism, II*](https://arxiv.org/abs/1301.1493)

A native diagnostic linked against the same nauty 2.8.8 build used its search-node callback and stopped searches at one million nodes. Both uncolored inputs hit that cap. With the rook color class first, native search completed in 667 and 758 nodes for the two inputs. With the same classes in reverse order, both searches again hit one million nodes. The standalone Python test reproduced the runtime difference. Rook-first coloring recovered an exact match in about 16 ms, and Shrikhande-first coloring reached the 10-second deadline. Matching the eight connected components independently took about 7 ms, including exact verification. Both approaches infer their structure from each input graph. [Nauty user guide](https://users.cecs.anu.edu.au/~bdm/nauty/nug28.pdf)

### Additional reproducible cases

The benchmark runner includes these cases with `--extended`. Each result uses seed 7301 and the same uncolored matcher as the original suite.

| Graph | Runner family | Vertices | Edges | Result |
|---|---|---:|---:|---:|
| Eight disjoint Shrikhande graphs | `shrikhande_only` | 128 | 384 | ≥10 s (timeout) |
| Rook–Shrikhande union plus a vertex joined to every other vertex | `rook_shrikhande_cone` | 129 | 512 | ≥20 s (timeout) |
| Connected augmented Miyazaki graph | `mz_aug2` | 576 | 912 | ≥45 s (timeout) |
| Eight disjoint rook graphs | `rook_only` | 128 | 384 | 5.82 ms (verified) |
| Random 3-regular control | `random_cubic` | 576 | 864 | 1.50 s (verified) |

The eight-Shrikhande case shows that a union made from a single component type can also be hard. The two connected examples show that this matcher can time out on connected inputs as well. The 576-vertex fixture was extracted from the pinned augmented Miyazaki collection. [Extended results](nauty_extended_results.csv) · [Pinned Sparse6 collection](https://github.com/digraphs/digraphs-lib/blob/ba29bdd20a6fc44a01a9109dba865fc40b74c907/mz-aug2.s6.gz)

```bash
.venv/bin/python P1_Isospectral_Gradient_Flows/nauty_stress/run.py \
  --extended --family mz_aug2 --size 576 --seed 7301 --timeout 45 --nauty-only
```

## Which rook–Shrikhande mixtures are hard?

The composition sweep starts with one 16-vertex component and goes up to eight. At each size it replaces rook components with Shrikhande components one at a time. Every vertex has degree six throughout. Each mixture is measured in its original vertex order and under five random relabelings (seeds 7301–7305). The native probe uses uncolored dense nauty 2.8.8 with the same search settings as the original matcher. It stops each canonical-labeling call at one million search nodes and checks that completed canonical forms agree across labelings.

At 128 vertices, the all-rook control completed in 670–829 search nodes. All six mixtures with two through seven Shrikhande components reached the node cap under all six labelings. The one-Shrikhande and all-Shrikhande cases each reached the cap under three of six labelings. The smallest tested size at which any labeling reached the cap was 80 vertices. Counts from capped runs are lower bounds, and this cap applies to one labeling rather than the wall-clock time for an isomorphism pair. [Sweep results](nauty_composition_results.csv)

The original pynauty matcher also checked all nine 128-vertex mixtures against their original vertex order with seeds 7301 and 7302, using a ten-second deadline per pair. Both all-rook pairs verified, and both pairs for each mixture containing Shrikhande components timed out. Two follow-ups used relabelings for both inputs and verified exactly. Seven rook plus one Shrikhande took 17 ms with seeds 7301 and 7303. Eight Shrikhande took 0.89 seconds with seeds 7302 and 7304. The follow-up seeds were selected from labelings that completed in the node sweep. [Pair results](nauty_composition_pair_results.csv)

To reproduce with a configured nauty 2.8.8 source tree, build the probe and run the sweep from the workspace root.

```bash
nauty_src=/absolute/path/to/nauty2_8_8
(cd "$nauty_src" && ./configure)
make -C "$nauty_src" nauty.o nautil.o naugraph.o schreier.o naurng.o
cc -O3 -I "$nauty_src" P1_Isospectral_Gradient_Flows/nauty_stress/nauty_dense_probe.c \
  "$nauty_src"/{nauty,nautil,naugraph,schreier,naurng}.o \
  -o .venv/bin/nauty_dense_probe
.venv/bin/python P1_Isospectral_Gradient_Flows/nauty_stress/composition_sweep.py \
  --probe .venv/bin/nauty_dense_probe --output composition_repeat.csv
```

## Reproduce the experiment

From the workspace root, run the following command to print the nauty runtimes and statuses for all 22 pairs.

```bash
.venv/bin/python P1_Isospectral_Gradient_Flows/nauty_stress/run.py --nauty-only --timeout 180
```

`--timeout` sets the wall-clock limit in seconds for each nauty call. It defaults to 10 seconds and also accepts the earlier spelling `--budget`. Add `--output repeat.csv` to save the printed run's measurements to a new CSV.

## Sparse Enron benchmark

Run from the workspace root. Enron mode runs native sparse nauty on CPU and uses two relabelings per graph by default. Use `--size` to select one vertex count, with or without thousands separators. Use `--dataset-sizes` to select several integer counts or `full`. With no size flag, the runner selects `1005 5000 10000 full`. Use `--seed 7301` for a single relabeling.

Run the full graph by itself with a 300-second limit per pair.

```bash
.venv/bin/python P1_Isospectral_Gradient_Flows/nauty_stress/run.py \
  --dataset enron --size 36,692 --timeout 300
```

```bash
.venv/bin/python P1_Isospectral_Gradient_Flows/nauty_stress/run.py \
  --dataset enron --dataset-sizes 1005 5000 10000 full --timeout 60 \
  --output enron_repeat.csv
```

All sizes come from the [SNAP Enron email network](https://snap.stanford.edu/data/email-Enron.html), bundled as `data/email-Enron.txt.gz`. The loader collapses duplicate edge directions into single undirected edges. For a selected size it takes an induced subgraph on a deterministic breadth-first prefix. Traversal starts at the smallest vertex ID of the largest component and visits neighbors in increasing ID order. If the prefix extends beyond that component, traversal continues through smaller components in decreasing size order, breaking ties by lowest vertex ID. The `full` option includes all **36,692 vertices and 183,831 edges**, including all components. Use `--enron-path` to select a different local copy of the SNAP edge list.

The runner canonicalizes both graphs with `sparsenauty` and checks the recovered vertex mapping using adjacency lists. The pair time includes both helper calls and verification, with relabeling and input serialization recorded separately. The CSV also reports completed native labeling times, search-node counts, and helper peak RSS on Linux. A timeout is a lower bound on completion time. [Recorded results](nauty_enron_results.csv)

At a 60-second deadline, both 1,005-vertex and both 5,000-vertex pairs verified, and both relabelings at each larger size timed out. The 180-second follow-ups used seed 7301. The 10,000-vertex pair verified in 160.41 seconds, and the full graph again reached the time limit. The follow-ups ran concurrently on separate CPU cores and overlapped part of the initial run. [180-second results](nauty_enron_retry_180.csv)

### Build the sparse helper on Linux

The local `.venv` already has the compiled helper. On another machine, use an unpacked nauty source tree with the sparse API. The recorded run used nauty 2.8.8. [Nauty downloads](https://pallini.di.uniroma1.it/) · [Sparse API guide](https://users.cecs.anu.edu.au/~bdm/nauty/nug28.pdf#page=51)

```bash
nauty_src=/absolute/path/to/nauty2_8_8
(cd "$nauty_src" && ./configure)
make -C "$nauty_src" nauty.o nautil.o naugraph.o nausparse.o schreier.o naurng.o
cc -O3 -I "$nauty_src" P1_Isospectral_Gradient_Flows/nauty_stress/nauty_sparse_label.c \
  "$nauty_src"/{nauty,nautil,naugraph,nausparse,schreier,naurng}.o \
  -o .venv/bin/nauty_sparse_label
```

By default the runner looks for the helper next to the Python executable. `--sparse-nauty /path/to/nauty_sparse_label` overrides that path.

## Compare CPU and GPU inference

On a Linux host with an NVIDIA GPU visible to CUDA-enabled PyTorch, run both commands from the workspace root. Each command uses the same graph pairs, relabelings, orthogonal starts, and checkpoint.

```bash
.venv/bin/python P1_Isospectral_Gradient_Flows/nauty_stress/run.py \
  --device cpu --warmup --timeout 180 --output flow_cpu_180.csv
.venv/bin/python P1_Isospectral_Gradient_Flows/nauty_stress/run.py \
  --device cuda --warmup --timeout 180 --output flow_cuda_180.csv
```

`--device cuda:N` selects a specific visible GPU. `--device auto` uses CUDA when PyTorch can access it and otherwise uses CPU. An explicit CUDA request exits before creating a results file if the GPU is unavailable.

Compare `flow_seconds` on matching `pair_sha256` rows and check `flow_status` and `flow_edge_mismatches` alongside the timings. The notebook synchronizes CUDA work before and after the timed inference. The timer includes transfers, Hungarian assignment and exact verification on the CPU. `--warmup` runs one untimed pass at each graph size on either device. Each row records the actual device, GPU name when applicable, and whether warm-up was enabled.

The `pynauty` canonical-labeling call always runs on CPU under the same wall-clock deadline. GPU selection applies to the learned flow.

## Retry an individual pair

To retry the 128-vertex example alone with a 60-second deadline, run

```bash
.venv/bin/python P1_Isospectral_Gradient_Flows/nauty_stress/run.py \
  --family rook_shrikhande --size 128 --seed 7301 --timeout 60 \
  --nauty-only --trace --output retry.csv
```

The two NPZ files each contain raw binary adjacency matrices `A` and `B` and a planted index vector `order`. For an independent check, load either file in NumPy and evaluate `np.array_equal(A, B[np.ix_(order, order)])`. The runner regenerates both these pairs, plus the other relabelings and Haar starts, from the recorded seeds. The CSV hash covers the two raw adjacency matrices in A, B order as C-contiguous float32 arrays.

## Cases and measurement

- **Rook–Shrikhande unions.** For each multiple of 32, combine equal numbers of 16-vertex rook and Shrikhande components. Both component types have degree six. At 128 vertices there are four copies of each type and 384 edges. The 128-vertex random 6-regular control has the same size, degree and edge count.
- **Augmented Miyazaki graphs.** The three lines of `miyazaki.s6` are uncolored adjacency graphs of orders 96, 288 and 384 from the published `mz-aug2` collection. The runner uses the adjacency representation that the project accepts. [Sparse6 source, pinned revision](https://github.com/digraphs/digraphs-lib/blob/ba29bdd20a6fc44a01a9109dba865fc40b74c907/mz-aug2.s6.gz)
- **Random controls.** Erdős–Rényi graphs use edge probability 0.4 and sizes 32, 128 and 384. All controls use graph seed 9000 plus the vertex count. Every graph gets relabeling seeds 7301 and 7302. These targeted cases constitute a stress test and do not estimate performance on a general graph population.

`run.py` loads the original definitions from the project notebook. Nauty runs both canonical labelings and the notebook's permutation verification inside a fresh process. Its wall-clock deadline starts after worker setup. A timeout row records the limit as a lower bound. During a diagnostic retry, `--trace` prints a stack snapshot halfway to the deadline.

The reference learned flow uses its 30 steps, scoring network, and Hungarian recovery. Its frozen checkpoint is update 16,000, SHA-256 `8b4a54aa1f07783cd89aed800eac84bea443976d6d5a7a856b0064e5fb9c142e`. Model inference ran to completion for every case to record the number of disagreeing unordered vertex pairs. Flow timings include the notebook's single-pair inference, rounding, and verification. Both methods exclude shared case generation. All graph sizes above 48 exceed the checkpoint's training sizes.

The local workspace environment uses Python 3.14.10, PyTorch 2.11.0 on CPU, NumPy 2.3.5, SciPy 1.16.2, pandas 2.3.3, NetworkX 3.6.1, pynauty 2.8.8.1 and the project's notebook-runtime 0.3.3 wheel. PyTorch used four CPU threads on an Intel Core i7-10750H. The environment inherits the host's scientific packages. A locally built pynauty wheel is available in `.venv/wheelhouse/`. The C sources used to build it came from the upstream pynauty repository. [Source revision](https://github.com/pdobsan/pynauty/tree/6bd9e8813c3ef460a0dae036241a2cbb46ad18a1)
