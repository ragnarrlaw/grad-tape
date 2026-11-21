# Hosea - CURRENT STATUS

## Test status

![tests](https://github.com/ragnarrlaw/grad-tape/actions/workflows/tests.yml/badge.svg)

A from-scratch tensor library in C (CUDA later), built to learn deep learning end to end.
CPU only until v1.0.0 is released properly.

Legend: `[x]` done · `[ ]` to do · *(verify)* = changed recently, confirm with a test

---

## Current milestone: v1.0.0 — MNIST MLP on CPU

### 0. Building Blocks

#### Storage

- [x] `storage_init` with 32-byte aligned blocks (`align_size` fixed)
- [x] `storage_wrap` for borrowed memory
- [x] Reference counting: `storage_retain` / `storage_release` (NULL-safe release)
- [x] `storage_init`: element-count overflow check *(verify the condition isn't inverted)*
- [x] `storage_release`: internal assert that the previous count was >= 1

#### Error handling

- [x] `enum tensor_status` (ARGUMENT, SHAPE, LAYOUT, OVERFLOW, ALLOC, IO, NOT_IMPLEMENTED, INTERNAL)
- [x] Thread-local last-error record, `tensor_last_error`, `tensor_clear_error`, `tensor_status_name`
- [x] Optional error handler (silent by default) + `tensor_error_handler_print`
- [x] Macros: `CHECK_OR_RETURN_NULL`, `CHECK_OR_RETURN_STATUS`, `CHECK_OR_RETURN_VALUE`, `CHECK_OR_GOTO`, `INTERNAL_ASSERT`, `SET_ERROR_*`
- [x] `tensor_error_report` calls the handler only when it is set *(verify: `!= NULL`, not inverted)*
- [x] `INTERNAL_ASSERT` prints to stderr itself before `abort()` - handled through a call to `tensor_error_handler_print`, which by default prints to stderr
- [x] `tensor_set_error_handler(NULL)` allowed (turns printing off) - `NULL` handler in place for resetting
- [x] `error.c` includes `internal.h`

#### Headers

- [x] Public `include/lib.h` / private `src/internal.h` split
- [x] `struct tensor` opaque to users, with accessors
- [x] Accessors take `const struct tensor *` and pointer accessors return `NULL` on error

#### Tensor creation

- [x] `tensor_init`, `tensor_init_fill`, `tensor_init_zero`, `tensor_init_one`, `tensor_init_eye`
- [x] `tensor_init_bias` (zeros, `[1, n]`)
- [x] `tensor_init_rand_uniform`, `tensor_init_rand_normal`
- [x] Kaiming / Glorot (uniform + normal), `calculate_fans` with overflow checks
- [x] `tensor_clone` (deep, always contiguous), `tensor_copy` (shallow), `tensor_copy_to`, `tensor_free`
- [x] `tensor_fill_in_place`
- [x] `tensor_fill_in_place`: refuse expanded views (zero strides) with LAYOUT - writing to expanded views either overwrites or over accumulate, hence prohibited
- [x] `tensor_copy`, `tensor_wrap`: report `calloc` failures
- [x] `tensor_wrap`: compute `n_elements` from dims, bounds-check custom strides, compute the contiguous flag

#### Shape helpers

- [x] `calculate_strides`, `calculate_total_elements` (zero-dim + overflow checks)
- [x] `unroll_flat_index` (for splitting work across threads later)
- [x] `compute_broadcast_shape`, `compute_expanded_strides` (array versions) + tensor wrappers
- [x] Shared odometer helpers `index_advance` + `index_to_offset`, current places aren't replaced - the 9 hand-written walks; for any new case use these functions
- [x] Direct test: walk a `[2, 3, 4]` — all 24 cells in row-major order (23 advances return true, the 24th returns false and wraps to [0, 0, 0])

#### Views

- [x] `tensor_view` (storage bounds check, contiguous flag computed)
- [x] `tensor_reshape` (contiguous-only; returns a view)
- [x] `tensor_flatten` (start dim; pads to 2 dims when needed)
- [x] `tensor_slice` (`struct tensor_slice_range`, rounding-up count, overflow-safe)
- [x] `tensor_slice_dim`
- [x] `tensor_transpose` (swap last two dims and strides)
- [x] `tensor_expand` (stride-0 broadcasting view)
- [x] `tensor_expand`: reuse `compute_expanded_strides`

#### Operations

- [x] Elementwise `add`, `sub`, `mul`, `div` with broadcasting + contiguous fast path
- [x] `tensor_unary_op`, `tensor_scalar_op` (+ add/sub/mul/div scalar)
- [x] `tensor_sum_along_axis` (keeps the axis as size 1)
- [x] `tensor_sum_along_axis_and_add_to`
- [x] `tensor_sum_along_axis_and_add_to`: index `dst` with **dst's** strides (currently src's)
- [x] `tensor_matmul` with batch broadcasting + strided GEMM kernel (alpha, beta)
- [x] `tensor_matmul`: check `out->ndims` equals the result ndims
- [ ] Remove the unused `mm_2d_kernel` - this guy stays for the time being until tiling works, and then be ported directly to gemm_2d_kernel
- [ ] `tensor_matmul`: implement tiling

#### Tests

- [x] Makefile `test` target with `-Wall -Wextra -Wpedantic -fsanitize=address,undefined`
- [x] `test_check.h` (`CHECK`, `CHECK_EQ_SIZE`, `CHECK_NEAR`, `test_report`)
- [ ] Tests: init, fill, eye, random init (mean / std)
- [ ] Tests: view, slice (cases 1–18), slice_dim, reshape, flatten, expand, transpose
- [ ] Tests: broadcast ops, unary, scalar, both sums
- [ ] Tests: matmul table (58/64/139/154, batched, shared W, transposed view, garbage-filled out, `[4,1,4,6,5] × [2,1,5,8]`, errors)
- [ ] One bad-input test per check (error codes)
- [ ] `make test` green under sanitizers

### 1. Remaining forward ops

- [ ] ReLU
- [ ] Softmax + cross-entropy, fused, with row-max subtraction
- [ ] Argmax per row (accuracy)
- [ ] Tests for each

### 2. Tape (autograd)

- [x] Scalar autodiff prototype **(side quest)**: nodes, tape, reverse walk, `+=` grads
- [ ] Node: value, grad, `inputs[MAX_PARENTS_PER_NODE]` + `input_count`, op, needs_grad
- [ ] Leaves: input batch, labels, parameters (needs_grad on parameters only)
- [ ] Op nodes record themselves: matmul, add, relu, softmax_ce
- [ ] Backward: matmul (transposed views, beta = 1)
- [ ] Backward: add (sum the grad back over broadcast dims)
- [ ] Backward: relu (mask)
- [ ] Backward: softmax_ce ((probs − one_hot) / batch)
- [ ] `tape_backward`: loss grad = 1, walk in reverse
- [ ] `zero_grad` for parameters; tape reset per step (keep capacity)
- [ ] Gradient check (nudging) for every backward rule

### 3. Model + training pieces

- [ ] Linear layer: owns `W [in, out]` (Kaiming) + `b [1, out]`; `forward(tape, x)` records matmul + add
- [ ] MLP: linear(784→128) → ReLU → linear(128→10)
- [ ] Parameter list (for zero_grad and updates)
- [ ] SGD step: `W -= lr × grad`
- [ ] `.npy` writer + reader (golden values; NumPy/PyTorch round-trip tests)
- [ ] safetensors writer + reader (checkpoints; loadable from PyTorch and NumPy)
- [ ] Conversion script: Rupert ⇄ PyTorch weights (transpose Linear weights: Rupert [in, out] vs PyTorch [out, in])

### 4. Data

- [ ] IDX loader: big-endian header, magic numbers, pixels / 255
- [ ] Labels loader
- [ ] Sanity check: print one digit as ASCII art + its label
- [ ] Batching with `tensor_slice_dim`

### 5. Training

- [ ] Overfit one batch (loss → ~0)
- [ ] Full training loop (epochs × batches, loss printed)
- [ ] Test accuracy ≈ 97%

### 6. Release

- [ ] Builds clean with `-Wall -Wextra` (consider `-Werror`)
- [ ] Tests clean under sanitizers
- [ ] CI runs `make test`
- [ ] README: build, test, train MNIST
- [ ] Tag **v1.0.0**

---

## Roadmap/Up Hill Battle (tentative)

### v1.1.0 — CNN + speed on CPU

- [ ] Release build (`-O2 -march=native`), profiling with `perf`, GFLOPS benchmark
- [ ] GEMM: i, k, j order -> contiguous fast path -> tiling -> SIMD (AVX2/FMA) -> OpenMP
- [ ] Function pointers out of hot loops (op enum + switch outside the loop)
- [ ] Conv2D: direct reference version, then im2col + GEMM and backward via col2im
- [ ] Max-pooling (saves argmax for backward)
- [ ] AdamW
- [ ] Layout decided: NCHW data, conv weight layout consistent with `calculate_fans`
- [ ] Small CNN on MNIST / CIFAR-10
- [ ] Softmax-CE with soft targets + temperature (for distillation)

### v1.2.0 — Graphs

- [ ] Gather / scatter-add, sparse adjacency
- [ ] GCN on Cora
- [ ] Edge softmax -> GAT

### v1.3.0 — Mini-GPT

- [ ] Embedding, LayerNorm (two-pass / Welford), GELU
- [ ] Attention with causal mask (batched matmul already supported)
- [ ] Character-level tokenizer, training on a small text corpus

### v2.0.0 — CUDA backend

- [ ] Device field in tensors; every CUDA kernel tested against the CPU version
- [ ] Elementwise, reductions, matmul (naive -> tiled), softmax
- [ ] MNIST and mini-GPT on GPU

### v3.0.0 and beyond

- [ ] Emoji generator (U-Net + diffusion)
- [ ] YOLO-like detector (BatchNorm, box losses, NMS)
- [ ] Run an open 7B model (int8/int4 weights, tokenizer, KV cache) — inference only

---

## Research track: Zoom-out distillation (heat-smoothed teacher)

Idea: smooth the teacher's output landscape (Gaussian / heat-equation smoothing,
approximated by averaging the teacher's outputs over noisy inputs) so a small
student learns the coarse structure ("landmarks") instead of model-specific detail.
Noise size = zoom level; zero noise = ordinary distillation.

### Learn to read the field

- [ ] Read Hinton, Vinyals & Dean (2015), "Distilling the Knowledge in a Neural Network", section by section, every equation worked on paper
- [ ] Read the capacity-gap work: Mirzadeh et al. (2020, teacher assistant); Cho & Hariharan (2019, early-stopped teachers); Stanton et al. (2021, "Does Knowledge Distillation Really Work?")
- [ ] Get the core idea of randomized smoothing (Cohen, Rosenfeld & Kolter, 2019): the classifier averaged under Gaussian noise
- [ ] Get the core idea of scale-space theory (Witkin; Lindeberg): which features survive Gaussian smoothing

### Literature review

- [ ] Search for: distillation from a noise-smoothed / Gaussian-smoothed teacher; scale-space or multi-scale distillation; noise injection in distillation
- [ ] One-paragraph plain-English summary of each related paper, and how my idea differs
- [ ] Decide: novel, partly done (build on it), or done (learn from it)

### First experiment (PyTorch first)

- [ ] Teacher: MLP or small CNN on MNIST; students of several sizes
- [ ] Smoothed teacher: average the teacher's outputs over K noisy copies of each input, noise size σ
- [ ] Sweep σ for each student size
- [ ] Baselines: plain distillation, Hinton's temperature, label smoothing
- [ ] Test the hypothesis: the smaller the student, the larger its best σ
- [ ] Write up the results, positive or negative

### In Rupert (after v1.0.0)

- [ ] Softmax-CE accepts soft targets (any probability distribution), plus a temperature
- [ ] Reproduce the MNIST experiment in Rupert, fully transparent

### Later

- [ ] Apply zooming out to output embeddings (where does the reasoning information live?)
- [ ] Combine with the adaptive / interactive teacher idea

---

## Design decisions (for future me or any collaborator)

- `size_t` everywhere
- **count down with `for (size_t i = n; i-- > 0;)`**
- **compute second indices (`j = i - missing`), never decrement two counters**
- **Every tensor has at least 2 dims** - explicit dimensions preferred, dim 0 is the batch, row vectors are `[1, n]`
- `data_ptr` points at the view's own first element and views retain storage
- `tensor_init_*` creates, **plain verbs (`fill`, `add`, `copy_to`) act on existing tensors** and outputs come last in signatures
- Core ops fill a caller-provided `out` - no hidden allocation
- Broadcasting via expanded strides (stride 0) - backward of a broadcast is a sum
- Reshape/flatten are **contiguous-only** - clone first otherwise
- Weights `[in, out]`, fan_in = `dims[0]`, biases start at zero
- Error policy: caller misuse -> `CHECK_OR_*` (status / NULL); library bugs -> `INTERNAL_ASSERT` and report once at the lowest level, propagate unchanged
- Checks state what must be true - explicit comparisons (`!= NULL`, `> 0`)
- Write the test table before the function
- **Do not use any internal code when writing test code** -> reimpelement if needed, make everything explicit
  - For any variable name inside of a macro, it must end with an underscore to avoid naming clashes
  - An internal variable must not start or end with an underscore
  - Inside of macros, use parenthesis when assigning or using variables and use type checks through re-assignment to temporary variables
