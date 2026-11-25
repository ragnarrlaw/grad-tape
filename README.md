# Hosea - CURRENT STATUS

## Test status

![tests](https://github.com/ragnarrlaw/grad-tape/actions/workflows/tests.yml/badge.svg)

A from-scratch tensor and autodiff library in C, built to learn deep learning end to end,
and to power two research projects: **zoom-out distillation** and **Arthur, a curious agent in the browser**.
CPU only until v2.0.0 (CUDA), then WebGPU.

Legend: `[x]` done · `[ ]` to do · *(verify)* = changed recently, confirm with a test

---

## The plan at a glance

| Version | Goal | Target |
|---|---|---|
| **v1.0.0** | MNIST MLP on CPU, trained by Hosea's own tape | **Dec 1, 2026** |
| v1.1.0 | CNN + CPU speed (tiling, SIMD, OpenMP) + Adam/AdamW + save/load | early 2027 |
| v1.2.0 | **Research release**: zoom-out distillation + Arthur (WASM build, RND curiosity) | mid 2027 |
| v1.3.0 | Graphs (GCN, GAT) | 2027 |
| v1.4.0 | Mini-GPT | 2027–2028 |
| v1.5.0 | Image generation (small diffusion model / DCGAN for emoji) | 2028 |
| v2.0.0 | CUDA backend (own kernels first, then optional cuBLAS) | 2028 |
| v2.1.0 | WebGPU backend (Arthur on the GPU, in the browser) | 2028 |

Research milestones (in parallel, mostly PyTorch first):

| Milestone | Target |
|---|---|
| Zoom-out distillation: first result (best σ vs student size, MNIST) | end of Feb 2027 |
| Arthur: "fake it first" toy (dark island, torch, scripted curiosity) | end of Mar 2027 |
| Zoom-out distillation: arXiv preprint | Jun 2027 |
| Arthur: RND-curious agent trained on Hosea, running in the browser | Aug 2027 |

Fast isn't done: the dates are targets, not walls. The project only counts when it's fully executed.

---

## Current milestone: v1.0.0 — MNIST MLP on CPU (target: Dec 1, 2026)

### 0. Building blocks

#### Storage

- [x] `storage_init` with 32-byte aligned blocks (`align_size` fixed)
- [x] `storage_wrap` for borrowed memory
- [x] Reference counting: `storage_retain` / `storage_release` (NULL-safe release)
- [x] `storage_init`: element-count overflow check, including the alignment rounding
- [x] `storage_release`: internal assert that the previous count was >= 1

#### Error handling

- [x] `enum tensor_status` (ARGUMENT, SHAPE, LAYOUT, OVERFLOW, ALLOC, IO, NOT_IMPLEMENTED, INTERNAL)
- [x] Thread-local last-error record, `tensor_last_error`, `tensor_clear_error`, `tensor_status_name`
- [x] Optional error handler (silent by default) + `tensor_error_handler_print`
- [x] Macros: `CHECK_OR_RETURN_NULL`, `CHECK_OR_RETURN_STATUS`, `CHECK_OR_RETURN_VALUE`, `CHECK_OR_GOTO`, `INTERNAL_ASSERT`, `SET_ERROR_*`
- [x] `tensor_error_report` calls the handler only when it is set
- [x] `INTERNAL_ASSERT` prints to stderr (through `tensor_error_handler_print`) before `abort()`
- [x] `tensor_set_error_handler(NULL)` allowed (turns printing off)

#### Headers

- [x] Public `include/lib.h` / private `src/internal.h` split
- [x] `struct tensor` opaque to users, with accessors + `tensor_info` snapshot
- [x] Accessors take `const struct tensor *` and pointer accessors return `NULL` on error

#### Tensor creation

- [x] `tensor_init`, `tensor_init_fill`, `tensor_init_zero`, `tensor_init_one`, `tensor_init_eye`
- [x] `tensor_init_bias` (zeros, `[1, n]`)
- [x] `tensor_init_rand_uniform`, `tensor_init_rand_normal`
- [x] Kaiming / Glorot (uniform + normal), `calculate_fans` with overflow checks
- [x] `tensor_clone` (deep, always contiguous), `tensor_copy` (shallow), `tensor_copy_to`, `tensor_free`
- [x] `tensor_fill_in_place` (refuses expanded views with LAYOUT)
- [x] `tensor_wrap`: computes `n_elements` from dims, computes the contiguous flag

#### Index tensors

- [x] `struct tensor_indices` (contiguous, `size_t` data, sole owner, no views) — until a dtype system exists
- [x] `tensor_indices_init`, `tensor_indices_free`, `tensor_indices_info`

#### Shape helpers

- [x] `calculate_strides`, `calculate_total_elements` (zero-dim + overflow checks)
- [x] `unroll_flat_index` (for splitting work across threads later)
- [x] `compute_broadcast_shape`, `compute_expanded_strides` (array versions) + tensor wrappers
- [x] Shared odometer helpers `index_advance` + `index_to_offset` (use these for every new walk)
- [x] Direct test: walk a `[2, 3, 4]` — all 24 cells in row-major order (23 advances return true, the 24th returns false and wraps to [0, 0, 0])
- [ ] Replace the remaining hand-written walks with the odometer helpers
- [ ] Shared check helpers: `check_same_dims`, `check_output_writable`, `check_single_value`
- [ ] "Lines along an axis" iterator (odometer with the axis collapsed to 1)

#### Views

- [x] `tensor_view` (storage bounds check, contiguous flag computed)
- [x] `tensor_reshape` (contiguous-only; returns a view)
- [x] `tensor_flatten` (start dim; pads to 2 dims when needed)
- [x] `tensor_slice` (`struct tensor_slice_range`, rounding-up count, overflow-safe)
- [x] `tensor_slice_dim`
- [x] `tensor_transpose` (swap last two dims and strides)
- [x] `tensor_expand` (stride-0 broadcasting view, reuses `compute_expanded_strides`)
- [x] `tensor_permutate` (any axis order, duplicate check) + `tensor_swapaxes`

#### Operations (forward)

- [x] Elementwise `add`, `sub`, `mul`, `div`, `maximum`, `minimum` with broadcasting + contiguous fast path
- [x] `tensor_unary_op`, `tensor_scalar_op` (+ add/sub/mul/div/maximum/minimum scalar)
- [x] NaN-aware `maximum` / `minimum` (NaN propagates)
- [x] `tensor_sum_along_axis`, `tensor_sum_along_axis_and_add_to`, `tensor_sum_all` (`[1, 1]`), `tensor_item`
- [x] `tensor_matmul` with batch broadcasting + strided GEMM kernel (alpha, beta)
- [x] `tensor_relu`, `tensor_tanh`
- [x] `tensor_mse` (mean, `[1, 1]`)
- [x] Fused softmax + cross-entropy: hard labels (`size_t` indices) and soft labels (`[N, C]` targets, rows sum to 1)
- [x] `tensor_one_hot_encode`
- [x] `tensor_argmax_along_axis` (into `tensor_indices`), `tensor_argmax_global`
- [x] `tensor_sgd_update` (fused, in place)
- [x] Row helpers: `row_softmax_statistics` (online max + sum), `row_write_probabilities`, `row_soft_cross_entropy`
- [ ] Remove the unused `mm_2d_kernel` — stays until tiling works, then ported into `gemm_2d_kernel`
- [ ] `tensor_matmul`: implement tiling

#### Operations (backward kernels — always accumulate, `_add_to`)

- [x] `tensor_matmul_add_to` (beta = 1)
- [x] `tensor_sum_over_broadcast_axes_add_to` (reverse of broadcasting, decided by shapes)
- [x] `tensor_relu_backward_add_to`, `tensor_tanh_backward_add_to`
- [x] `tensor_mse_backward_add_to`
- [x] Softmax-CE backward: hard labels and soft labels (`(p − t) / N`)

#### Tests

- [x] `test.h` / `test.c` framework (in-file tests under `TENSOR_CORE_TEST`, `test/main.c` runner)
- [x] Makefile `test` target with `-Wall -Wextra -Wpedantic -fsanitize=address,undefined`
- [x] CI runs `make test` (gcc + clang)
- [x] Error and storage tests green
- [x] Shape-helper tests (strides, totals, broadcasting, odometer, contiguity, GEMM kernel)
- [ ] Tensor tests from `TESTS.md`: creation, copies, views, ops, matmul
- [ ] Tests for every new forward op and backward kernel (hand-checked values)
- [ ] One bad-input test per check (error codes)
- [ ] `make test` green under sanitizers

### 1. Tape (autograd) — stage by stage

**Stage 1: the skeleton**

- [ ] Node: `value`, `gradient`, `inputs` + `input_count`, `op`, `requires_grad` (OR of the inputs), `saved`
- [ ] Tape: `tape_init`, `tape_add_node`, `tape_reset` (free the step's nodes, keep capacity), `tape_free`
- [ ] Leaves: `node_init_param` (requires grad, not on the tape, owned by the model) and `node_init_input` (on the tape, no grad)
- [ ] Ops: `add` (same shape), `mul`, `sum_all`
- [ ] `tape_backward`: loss gradient = 1, walk the tape in reverse
- [ ] Gradient checker (nudge inputs, compare against the tape)
- [ ] Example test: loss = sum(a × b + a), a = [1, 2, 3], b = [4, 5, 6] → loss 38, ∂a = [5, 6, 7], ∂b = [1, 2, 3]

**Stage 2: XOR (the gate for Arthur's frontend)**

- [ ] `add` with broadcasting (backward through `tensor_sum_over_broadcast_axes_add_to`)
- [ ] `matmul`, `tanh`, `mse` nodes
- [ ] `node_zero_grad`, `node_sgd_step`
- [ ] XOR trains: 2 → 4 → 1, tanh, MSE, SGD — loss < 0.01, all four outputs correct, gradient checks pass

**Stage 3: MNIST nodes**

- [ ] `relu` and `softmax_cross_entropy` nodes (the node always passes a `probabilities_saved` buffer)
- [ ] Every backward rule gradient-checked

### 2. Model + training pieces

- [ ] Linear layer: owns `W [in, out]` (Kaiming) + `b [1, out]`; `forward(tape, x)` records matmul + add
- [ ] MLP: linear(784→128) → ReLU → linear(128→10)
- [ ] Parameter list (for zero_grad and updates)

### 3. Data

- [ ] IDX loader: big-endian header, magic numbers, pixels / 255
- [ ] Labels loader (`size_t` / `tensor_indices`)
- [ ] Sanity check: print one digit as ASCII art + its label
- [ ] Batching with `tensor_slice_dim` (views, no copies)

### 4. Training

- [ ] Overfit one batch (loss → ~0)
- [ ] Full training loop (epochs × batches, loss printed, `isfinite` check on the loss every step)
- [ ] Test accuracy ≥ 97%

### 5. Release

- [ ] Builds clean with `-Wall -Wextra` (consider `-Werror`)
- [ ] Tests clean under sanitizers
- [ ] README: build, test, train MNIST, results
- [ ] Tag **v1.0.0**

---

## Roadmap (1–2 years)

### v1.1.0 — CNN + speed on CPU

- [ ] Release build (`-O2 -march=native`), profiling with `perf`, GFLOPS benchmark
- [ ] GEMM: i, k, j order → contiguous fast path → tiling → SIMD (AVX2/FMA) → OpenMP
- [ ] Platform-specific code (SIMD, OpenMP) in separate files with a plain-C fallback
- [ ] Elementwise ops take an op code instead of a function pointer (GPU-ready)
- [ ] Conv2D: direct reference version, then im2col + GEMM, backward via col2im
- [ ] Max-pooling (saves argmax for backward)
- [ ] Adam / AdamW (fused update)
- [ ] `.npy` writer + reader (golden values; NumPy/PyTorch round-trip tests)
- [ ] safetensors writer + reader (checkpoints, with optimizer + RNG state for exact resume)
- [ ] Conversion script: Hosea ⇄ PyTorch weights (transpose Linear weights: Hosea `[in, out]` vs PyTorch `[out, in]`)
- [ ] PyTorch parity tests for every op and backward rule
- [ ] Small CNN on MNIST / CIFAR-10

### v1.2.0 — Research release

**Zoom-out distillation**

- [ ] Distillation loss: soft-target cross-entropy with a temperature (the Hinton baseline)
- [ ] `no_grad` / `detach` (frozen teacher)
- [ ] Gaussian noise on inputs; K noisy copies per example through the teacher, averaged (the heat-smoothed teacher)
- [ ] Reproduce the PyTorch experiment in Hosea

**Arthur**

- [ ] WebAssembly build (Emscripten) + a small JavaScript bridge to the game
- [ ] RND curiosity module (MLP + MSE + Adam + `detach` for the frozen target)
- [ ] Later: PPO (log_softmax, picking the taken action's probability, clamp, minimum, entropy, categorical sampling)

### v1.3.0 — Graphs

- [ ] Index ops: `index_select` / `index_add` (gather / scatter-add), segment sum / segment softmax
- [ ] GCN on Cora
- [ ] GAT (LeakyReLU, softmax over each node's neighbors)

### v1.4.0 — Mini-GPT

- [ ] Embedding (gather), LayerNorm (two-pass / Welford), GELU
- [ ] Attention: permute into heads, Q·Kᵀ / √D, causal mask, softmax along the last axis, weights · V
- [ ] AdamW, gradient-norm clipping, learning-rate schedule
- [ ] Character-level tokenizer, training on a small text corpus; sampling with temperature

### v1.5.0 — Image generation

- [ ] Small diffusion model (UNet: conv, group norm, SiLU, upsampling, skip concat, timestep embedding) — or a DCGAN
- [ ] Emoji / small 32 × 32 pictures; prove it on the CPU, full training runs after CUDA

### v2.0.0 — CUDA backend

- [ ] Device field on storage, an allocator per device, explicit transfers (`tensor_to`)
- [ ] Check-and-plan (shared) vs compute kernels (per device); a backend table
- [ ] Own kernels first: elementwise, reductions, matmul (naive → tiled, shared memory), softmax
- [ ] Every CUDA kernel tested against the CPU version
- [ ] GPU caching allocator, fusion of elementwise chains
- [ ] Optional fast path: cuBLAS for matmul (own kernels stay as the reference)
- [ ] MNIST, CNN, mini-GPT and the diffusion model on the GPU

### v2.1.0 — WebGPU backend

- [ ] WGSL kernels through `webgpu.h` (browser via Emscripten, native via Dawn / wgpu-native)
- [ ] Arthur on the GPU, in the browser

### Later

- [ ] dtype system (int64, float16): storage in bytes, typed kernels; retire `tensor_indices`
- [ ] YOLO-like detector (BatchNorm, box losses, NMS)
- [ ] Run an open 7B model (int8/int4 weights, tokenizer, KV cache) — inference only

---

## Research track 1: Zoom-out distillation (heat-smoothed teacher)

Idea: smooth the teacher's output landscape with the heat equation — equivalently, average the
teacher's outputs over Gaussian-noised inputs — so a small student learns the coarse structure
("landmarks") instead of model-specific detail. Noise size σ = zoom level; σ = 0 is ordinary distillation.
**This is not temperature scaling**: temperature softens the distribution at one input; zooming out
blurs the teacher across nearby inputs.

### Learn to read the field

- [ ] Hinton, Vinyals & Dean (2015), "Distilling the Knowledge in a Neural Network" — section by section, every equation on paper
- [ ] Capacity gap: Mirzadeh et al. (2020, teacher assistant); Cho & Hariharan (2019, early-stopped teachers); Stanton et al. (2021, "Does Knowledge Distillation Really Work?")
- [ ] Randomized smoothing (Cohen, Rosenfeld & Kolter, 2019): the classifier averaged under Gaussian noise
- [ ] Scale-space theory (Witkin; Lindeberg): which features survive Gaussian smoothing

### Literature review

- [ ] Search: noise-smoothed / Gaussian-smoothed teacher distillation; scale-space or multi-scale distillation; noise injection in distillation
- [ ] One-paragraph summary of each related paper, and how this idea differs
- [ ] Decide: novel, partly done (build on it), or done (learn from it)

### First experiment (PyTorch first) — target: end of Feb 2027

- [ ] Teacher: MLP or small CNN on MNIST; students of several sizes
- [ ] Smoothed teacher: average over K noisy copies of each input, noise size σ (try averaging probabilities and logits)
- [ ] Sweep σ for each student size
- [ ] Baselines: plain distillation, Hinton's temperature, label smoothing
- [ ] Hypothesis: the smaller the student, the larger its best σ
- [ ] Write up the results, positive or negative
- [ ] arXiv preprint — target: Jun 2027 (sort out the arXiv endorsement early)

### Later

- [ ] Apply zooming out to output embeddings (where does the reasoning information live?)
- [ ] Combine with the adaptive / interactive teacher idea

---

## Research track 2: Arthur — a curious agent in the browser

A character on a procedurally generated island in total darkness, carrying a torch. Light reveals
the world; curiosity drives him toward what he hasn't seen; building (placing torches, bridges)
extends what he can see. Version 0 fakes it with scripted curiosity; learned parts (curiosity
network, then a policy) replace scripted ones one at a time, trained with Hosea compiled to WebAssembly.

### Version 0: "fake it first" (separate frontend project) — target: end of Mar 2027

- [x] M1–M3: scene, seeded island grid, darkness + torch light, pathfinding
- [ ] M4: scripted curiosity (visit counts, novelty, boredom)
- [ ] M5: torch fuel (smooth fading, no flicker), sticks, pouch, craft and place torches
- [ ] M6: metrics panel (coverage, novelty over time, things built), headless mode, JSON export
- [ ] M7: polish + deploy (GitHub Pages)

Architecture rules: seeded randomness everywhere; world logic separate from rendering;
a swappable brain interface (observe → decide); built-in metrics; one config object.

### On Hosea — target: Aug 2027

- [ ] RND curiosity trained on Hosea, compiled to WASM, running in a tab
- [ ] PPO for learned behavior; scripted skills (e.g. "craft torch") the policy decides when to use

### Research questions (check the literature before writing)

- [ ] **Build to see:** does a purely curious agent learn to place lights that permanently extend what it can observe?
- [ ] **Torch upkeep:** does a curious agent learn to keep its own light alive with no reward for torches?
- [ ] **Teaching in the dark:** does an experienced agent help a newcomer explore faster by showing simplified, "zoomed-out" examples? (links to zoom-out distillation)
- [ ] The environment itself as a testbed paper (tasks + baselines: random, count-based, RND)
- [ ] Venues: ML workshops (open-endedness, intrinsic motivation), ALIFE, IEEE CoG / AIIDE

---

## Design decisions (for future me or any collaborator)

- `size_t` everywhere
- **count down with `for (size_t i = n; i-- > 0;)`**
- **compute second indices (`j = i - missing`), never decrement two counters**
- **Every tensor has at least 2 dims** - explicit dimensions preferred, dim 0 is the batch, row vectors are `[1, n]`
- `data_ptr` points at the view's own first element and views retain storage
- `tensor_init_*` creates, **plain verbs (`fill`, `add`, `copy_to`) act on existing tensors** and outputs come last in signatures
- Core ops fill a caller-provided `out` - no hidden allocation
- Broadcasting via expanded strides (stride 0) - backward of a broadcast is a sum, decided by **shapes**, not strides
- Reshape/flatten are **contiguous-only** - clone first otherwise
- Weights `[in, out]`, fan_in = `dims[0]`, biases start at zero
- Never write through a zero stride: every output is checked (LAYOUT)
- Error policy: caller misuse -> `CHECK_OR_*` (status / NULL); library bugs -> `INTERNAL_ASSERT` and report once at the lowest level, propagate unchanged
- Checks state what must be true - explicit comparisons (`!= NULL`, `> 0`)
- **Gradient naming:** `grad_out` = gradient of the node's output (arrives), `grad_in` = gradient of the node's input (computed, sent back). Name lists by what they mean (`axis_order`, `op_strides`), never `tmp`
- **Backward kernels always accumulate** (`_add_to`) and live in the tensor layer; the tensor layer never knows about nodes or tapes
- Losses are the **mean**, returned as `[1, 1]`; their backward uses the arriving `grad_out`, never an assumed 1
- NaN policy: comparison-based ops let NaN through (keep problems visible); check `isfinite(loss)` every step
- Hard labels are `size_t` (or `tensor_indices`), always range-checked; soft targets are float `[N, C]` rows summing to 1
- Split every op into **check-and-plan** and **compute** (kernel-style), so GPU backends only rewrite the compute half
- Formats are NumPy/PyTorch-compatible (`.npy`, safetensors); never pickle-based `.pt`
- Single project: one repository, one library; internal folders only for organization
- Write the test table before the function (see `TESTS.md`)
- **Do not use any internal code when writing test code** -> reimplement if needed, make everything explicit
  - For any variable name inside of a macro, it must end with an underscore to avoid naming clashes
  - An internal variable must not start or end with an underscore
  - Inside of macros, use parenthesis when assigning or using variables and use type checks through re-assignment to temporary variables
