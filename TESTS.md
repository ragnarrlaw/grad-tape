# Tests

Synced to **v0.1.0**. Every test has an ID. The ID goes in the test function's comment
(e.g. `/* VIEW-02 */`), so this file and the code can be matched up. The tables also give the
function name.

**Status:** `[ ]` not written · `[x]` written and passing under `make test`

## Running

```sh
make test
```

Each `src/*.c` file holds its own tests under `#ifdef TENSOR_CORE_TEST`, and `test/main.c` calls
each file's runner. The whole suite runs under `-fsanitize=address,undefined,float-cast-overflow`
with leak checking on.

| Runner | File | Tests |
|---|---|---|
| `error_run_tests` | `error.c` | 5 |
| `storage_run_tests` | `storage.c` | 12 |
| `tensor_run_tests` | `tensor.c` | 73 |
| `grad_tape_run_tests` | `tape.c` | 32 |
| `node_ops_run_tests` | `tape.c` | 6 |
| `grad_checker_run_tests` | `grad_checker.c` | 13 |
| `model_run_tests` | `model.c` | 13 |
| `layer_run_tests` | `layer.c` | 8 |
| `safetensors_run_tests` | `safetensor.c` | 11 |

## Conventions

- Error cases: call `tensor_clear_error()` first, wrap the call in `test_silence_errors()` / `test_restore_errors()`, then check the return value **and** `ASSERT_LAST_ERROR(...)`.
- Don't silence errors in a test that is expected to pass: if it fails, you want to see the message.
- Always check `tape_backward`'s status: `ASSERT_STATUS(tape_backward(t, loss), TENSOR_OK);`.
- Exact values (copies, views, fills, small integer arithmetic): tolerance 0.
- Computed values (transcendental functions, losses, random statistics): the tolerance given in the row.
- Every test frees everything it creates.
- Inputs to an objective for the gradient checker are fresh copies on every call (`node_init_input` on a clone): the tape frees them on reset.

---

## Error system (`error.c`)

| ID | Function | Test | Checks | Status |
|---|---|---|---|---|
| ERR-01 | `tensor_error_report` | `test_tensor_error_report` | record filled: status SHAPE, message "x", file, line, func | [x] |
| ERR-02 | `tensor_clear_error` | `test_tensor_clear_error` | status OK, file/func NULL, line 0, empty message | [x] |
| ERR-03 | handler | `test_handler_called_when_set` | a counting handler is called once | [x] |
| ERR-04 | handler | `test_tensor_set_error_handler_null_no_crashes` | no handler: no crash, record still filled | [x] |
| ERR-05 | `tensor_status_name` | `test_tensor_error_status_name` | every code has its name; unknown → "UNKNOWN" | [x] |

## Storage (`storage.c`)

| ID | Function | Test | Checks | Status |
|---|---|---|---|---|
| STO-01 | `align_size` | `test_align_size` | (32, 1) / (32, 32) / (32, 33) / (32, 0) → 32 / 32 / 64 / 0 | [x] |
| STO-02, STO-03 | `storage_init` | `test_storage_init_basic` | 24 bytes: refs 1, flags OWNED, block 32-byte aligned | [x] |
| STO-04 | `storage_init` | `test_storage_init_size_rounding` | 1 / 24 / 32 / 36 bytes → 32 / 32 / 32 / 64 | [x] |
| STO-05 | `storage_init` | `test_storage_init_block_usable` | whole block writable as float and int64, no sanitizer report | [x] |
| STO-06 | `storage_init` | `test_storage_init_rejects_zero` | 0 bytes → NULL, ARGUMENT | [x] |
| STO-07 | `storage_init` | `test_storage_init_rejects_alignment_overflow` | `SIZE_MAX` and one byte past the largest roundable size → NULL, OVERFLOW | [x] |
| STO-08 | `storage_wrap` | `test_storage_wrap_basic` | same pointer and size, flags BORROWED, refs 1 | [x] |
| STO-09 | `storage_wrap` | `test_storage_wrap_does_not_free_buffer` | heap buffer still usable after release, no double free | [x] |
| STO-10 | `storage_wrap` | `test_storage_wrap_rejects_bad_arguments` | NULL pointer / 0 bytes → NULL, ARGUMENT | [x] |
| STO-11 | `storage_retain` | `test_storage_retain_returns_same_pointer` | returns the same pointer, refs 2 | [x] |
| STO-12 | retain / release | `test_storage_retain_release_counting` | alive after the first release, freed after the second | [x] |
| STO-13 | `storage_release` | `test_storage_release_null` | NULL is a no-op | [x] |

---

## Tensor core (`tensor.c`)

**Fixtures** for the planned rows (built with a test-side helper that fills 0, 1, 2, …):

- **A** = `[2, 3]`, values `0 … 5`, strides `[3, 1]`
- **B** = `[2, 3, 4]`, values `0 … 23`, strides `[12, 4, 1]`
- **C** = `[3, 4]`, values `0 … 11`, strides `[4, 1]`

### Helpers (static functions)

| ID | Function | Test | Checks | Status |
|---|---|---|---|---|
| HLP-01 | `tensor_data_type_size` | `test_data_type_size` | f32 → 4, i64 → 8 | [x] |
| HLP-02 | `tensor_data_type_is_floating` | `test_data_type_is_floating` | f32 true, i64 false | [x] |
| HLP-03 | `calculate_strides` | `test_calculate_strides` | `[2,3,4]` → `[12,4,1]`; `[3,3,3,3]` → `[27,9,3,1]`; `[5,1]` → `[1,1]` | [x] |
| HLP-04 | `calculate_total_elements` | `test_calculate_total_elements` | `[2,3,4]` → 24; `[1,1]` → 1 | [x] |
| HLP-05 | `calculate_total_elements` | `test_calculate_total_elements_errors` | zero dim → ARGUMENT; `[SIZE_MAX,2]` → OVERFLOW; ndims 1 or 9 → ARGUMENT | [x] |
| HLP-06 | `unroll_flat_index` | `test_unroll_flat_index` | on `[20,3,3]`: 0 / 99 / 100 / 179 → `[0,0,0]` / `[11,0,0]` / `[11,0,1]` / `[19,2,2]` | [x] |
| HLP-07 | `calculate_fans` | `test_calculate_fans` | `[784,128]` → 784 / 128; `[3,16,3,3]` → 27 / 144 | [x] |
| HLP-08 | `calculate_fans` | `test_calculate_fans_rejects_zero_dim` | `[784,0]` → ARGUMENT | [x] |
| HLP-09 | `compute_broadcast_shape` | `test_compute_broadcast_shape` | row, both stretched, larger-is-1, missing leading dim | [x] |
| HLP-10 | `compute_broadcast_shape` | `test_compute_broadcast_shape_zero_dims` | zero batch dims (matmul's 2-D case) | [x] |
| HLP-11 | `compute_broadcast_shape` | `test_compute_broadcast_shape_conflict` | `[2,3]` & `[2,2]` → SHAPE | [x] |
| HLP-12 | `compute_expanded_strides` | `test_compute_expanded_strides` | new leading dim and stretched dim get stride 0 | [x] |
| HLP-13 | `compute_expanded_tensor_strides` | `test_compute_expanded_tensor_strides` | same strides for f32 and i64 | [x] |
| HLP-14 | `compute_expanded_strides` | `test_compute_expanded_strides_conflict` | `[2,3]` → `[2,2]` → SHAPE | [x] |
| HLP-15 | `compute_matmul_shape` | `test_compute_matmul_shape` | 2-D, batched with shared weight, batch 1 vs 6 broadcast | [x] |
| HLP-16 | `compute_matmul_shape` | `test_compute_matmul_shape_errors` | inner dims differ, batches can't broadcast → SHAPE | [x] |
| HLP-17 | `index_advance` | `test_index_advance` | `[2,3,4]`: 23 advances in row-major order, then wraps to `[0,0,0]` | [x] |
| HLP-18 | `index_to_offset` | `test_index_to_offset` | `[1,2,3]` with `[12,4,1]` → 23; stride-0 dim adds nothing | [x] |
| HLP-19 | `is_tensor_contiguous` | `test_is_tensor_contiguous` | normal yes; transposed, expanded, stepped no | [x] |
| HLP-20 | `is_tensor_contiguous` | `test_is_tensor_contiguous_ignores_size_one_dims` | a size-1 dim's stride is ignored | [x] |
| HLP-21 | `gemm_2d_kernel_f32` | `test_gemm_2d_kernel_f32` | plain, beta 1 accumulates, alpha 2, beta 0 ignores garbage, transposed `a` | [x] |

### Creation

| ID | Function | Test | Checks | Status |
|---|---|---|---|---|
| CRE-01 | `tensor_init` | `test_init_both_dtypes` | f32 and i64: n 6, strides `[3,1]`, contiguous, not a view | [x] |
| CRE-02 | `tensor_init_zero` / `_one` | `test_init_zero_and_one` | f32 and i64, exact | [x] |
| CRE-03 | `tensor_init_fill_f32` / `_i64` | `test_init_fill` | 2.5 and −7, exact | [x] |
| CRE-04 | `tensor_init_eye` | `test_init_eye` | `[3,3]` identity, f32 and i64 | [x] |
| CRE-05 | `tensor_init` | `test_init_rejects_byte_overflow` | element count fits, byte size doesn't → NULL, OVERFLOW | [x] |
| CRE-06 | `tensor_init` | `test_init_rejects_unknown_dtype` | dtype 99 → NULL, DTYPE | [x] |
| CRE-07 | `tensor_init_bias` | `test_init_bias` | `[1,4]` zeros; int64 → NULL, DTYPE | [x] |
| CRE-08 | `tensor_init_rand_kaiming_uniform_f32` | `test_init_kaiming_uniform_range` | `[50,10]`: every value within ±√(6/50), not all zero | [x] |

### Copies and fills

| ID | Function | Test | Checks | Status |
|---|---|---|---|---|
| CPY-01 | `tensor_clone` | `test_clone_int64` | int64 values beyond float32's exact range, new storage | [x] |
| CPY-02 | `tensor_clone` | `test_clone_of_transposed_view` | contiguous result in the view's order: `0 3 1 4 2 5` | [x] |
| CPY-03 | `tensor_copy_to` | `test_copy_to_rejects_dtype_mismatch` | i64 → f32 → DTYPE | [x] |
| CPY-04 | `tensor_copy_to` | `test_copy_to_strided_destination` | writes into a column slice only | [x] |
| CPY-05 | `tensor_fill_zero_in_place` / `_one_` | `test_fill_zero_and_one_in_place` | f32 and i64 | [x] |
| CPY-06 | `tensor_fill_in_place_f32` | `test_fill_f32_rejects_int64` | int64 tensor → DTYPE | [x] |

### Views

| ID | Function | Test | Checks | Status |
|---|---|---|---|---|
| VIEW-01 | `tensor_slice` | `test_view_offsets_both_dtypes` | same element for f32 and i64 (element, not byte, offsets) | [x] |
| VIEW-02 | `tensor_view` | `test_view_rejects_out_of_bounds` | reaching past the storage → NULL, LAYOUT | [x] |
| VIEW-03 | `tensor_reshape` | `test_reshape_rejects_non_contiguous` | transposed view → NULL, LAYOUT | [x] |
| VIEW-04 | `tensor_expand` | `test_expanded_view_is_read_only` | filling an expanded view → LAYOUT | [x] |

### Elementwise

| ID | Function | Test | Checks | Status |
|---|---|---|---|---|
| OPS-01 | `tensor_add` | `test_add_same_shape` | contiguous path | [x] |
| OPS-02 | `tensor_add` | `test_add_broadcast_bias` | `[2,3]` + `[1,3]` | [x] |
| OPS-03 | `tensor_add` | `test_add_int64_exact` | int64 beyond float32's range, exact | [x] |
| OPS-04 | `tensor_div` | `test_div_rejects_int64` | int64 → DTYPE | [x] |
| OPS-05 | `tensor_maximum` | `test_maximum_propagates_nan` | NaN passes through | [x] |
| OPS-06 | `tensor_add` | `test_binary_rejects_mixed_dtypes` | f32 + i64 → DTYPE | [x] |
| OPS-07 | `tensor_relu` / `tensor_tanh` | `test_relu_and_tanh` | relu with NaN passing through; tanh(1) = 0.761594 (1e-5) | [x] |
| OPS-08 | `tensor_tanh` | `test_unary_rejects_int64` | int64 → DTYPE | [x] |
| OPS-09 | `tensor_scalar_op_f32` | `test_scalar_ops_allow_zero` | +0, ×0, max(·, 0) | [x] |
| OPS-10 | `tensor_scalar_op_i64` | `test_scalar_div_rejects_int64` | DIV → DTYPE | [x] |
| OPS-11 | `tensor_relu` | `test_relu_on_transposed_view` | strided input path | [x] |

### Reductions

| ID | Function | Test | Checks | Status |
|---|---|---|---|---|
| RED-01 | `tensor_sum_all` | `test_sum_all_both_dtypes` | f32 and i64 → 10 | [x] |
| RED-02 | `tensor_sum_all` | `test_sum_all_rejects_mixed_dtypes` | f32 into i64 → DTYPE | [x] |
| RED-03 | `tensor_sum_along_axis_and_add_to` | `test_sum_along_axis` | axis 0 → `5 7 9`; axis 1 → `6, 15` | [x] |
| RED-04 | `tensor_sum_over_broadcast_axes_add_to` | `test_sum_over_broadcast_axes` | sums down to `[1,3]`, accumulates on the second call | [x] |

### Matmul

| ID | Function | Test | Checks | Status |
|---|---|---|---|---|
| MM-01, MM-02 | `tensor_matmul` / `_add_to` | `test_matmul_and_add_to` | `58 64 / 139 154`; add_to on ones → `59 65 / 140 155` | [x] |
| MM-03 | `tensor_matmul` | `test_matmul_batched_shared_weight` | `[2,2,3]` × `[3,2]`, both batches right | [x] |
| MM-04 | `tensor_matmul` | `test_matmul_transposed_input` | transposed view input gives the same product | [x] |
| MM-05 | `tensor_matmul` | `test_matmul_rejects_aliasing` | out shares storage with an input → LAYOUT | [x] |

### Losses and activation backwards

| ID | Function | Test | Checks | Status |
|---|---|---|---|---|
| LOSS-01, LOSS-02 | `tensor_mse` / `_backward_add_to` | `test_mse_forward_and_backward` | loss 2.5; gradient `1, 2`, then `2, 4` (accumulates) | [x] |
| LOSS-03, LOSS-04 | softmax CE, hard labels | `test_softmax_ce_hard_known_values` | `[[2,0]]`, label 0: loss 0.126928, probabilities, gradient (1e-5) | [x] |
| LOSS-05 | softmax CE, hard vs soft | `test_softmax_ce_hard_matches_soft` | one-hot soft labels give exactly the same loss and gradient | [x] |
| LOSS-06 | softmax CE, hard labels | `test_softmax_ce_rejects_negative_label` | label −1 → ARGUMENT, outputs untouched | [x] |
| LOSS-07 | softmax CE, hard labels | `test_softmax_ce_labels_as_view` | labels sliced from a larger tensor | [x] |
| LOSS-08 | softmax CE, soft labels | `test_softmax_ce_soft_rejects_bad_targets` | row not summing to 1 → ARGUMENT | [x] |
| LOSS-09 | `tensor_tanh_backward_add_to` | `test_tanh_backward` | `grad · (1 − y²)` → `1, 0.75` | [x] |
| LOSS-10 | `tensor_relu_backward_add_to` | `test_relu_backward` | passes the gradient only where the input > 0 | [x] |

### Other

| ID | Function | Test | Checks | Status |
|---|---|---|---|---|
| MISC-01 | `tensor_one_hot_encode` | `test_one_hot` | values; out-of-range label → ARGUMENT, output untouched | [x] |
| MISC-02 | `tensor_argmax_along_axis` | `test_argmax_into_strided_view` | writes through a column view only | [x] |
| MISC-03 | `tensor_argmax_along_axis` | `test_argmax_axis_0` | `[3,2]` → `1, 0` | [x] |
| MISC-04 | `tensor_argmax_global` | `test_argmax_global` | first occurrence wins ties; position in the view's order | [x] |
| MISC-05 | `tensor_count_equal` | `test_count_equal` | one side a view → 2 | [x] |
| MISC-06 | `tensor_sgd_update` | `test_sgd_update` | values; lr 0 → ARGUMENT; int64 → DTYPE | [x] |
| MISC-07 | `tensor_item_f32` | `test_item` | 3.5; `[2,1]` → SHAPE; int64 → DTYPE | [x] |

### Tensor functions added after the tests were written (planned)

These functions exist in `lib.h` but have no direct test yet. Some are exercised indirectly through the
tape and the examples (`sub`, `mul`, `sigmoid`, `softmax`, `cast_affine`, `randperm`, `slice_dim`).
Expected error codes are read from each function's checks; confirm them when you write the test.

| ID | Function | Description | Input | Expected | Status |
|---|---|---|---|---|---|
| ACC-01 | `tensor_dtype`, `tensor_nelements`, `tensor_ndims`, `tensor_dims`, `tensor_strides` | Accessors | A | f32, 6, 2, `[2,3]`, `[3,1]` | [ ] |
| ACC-02 | accessors | NULL tensor | NULL | error value / NULL, ARGUMENT | [ ] |
| ACC-03 | `tensor_info` | NULL tensor or NULL out | NULL | ARGUMENT | [ ] |
| CRE-09 | `tensor_init_fill_u8`, `tensor_init_from_u8_array` | uint8 creation | `[2,3]` fill 200; array `0 … 5` | exact values, dtype u8 | [ ] |
| CRE-10 | `tensor_init_from_f32_array` / `_i64_` / `_u8_` | Length mismatch | `[2,3]` with 5 values | NULL, ARGUMENT | [ ] |
| CRE-11 | `tensor_init_range_i64` | Positive and negative steps | (0, 5, 2) / (5, 0, −2) | `[1,3]` `0 2 4` / `5 3 1` | [ ] |
| CRE-12 | `tensor_init_range_i64` | Bad arguments | step 0; (5, 0, 1); (0, 5, −1) | NULL, ARGUMENT | [ ] |
| CRE-13 | `tensor_init_randperm_i64` | A permutation | n = 100, fixed seed | every value 0 … 99 exactly once; same seed → same order | [ ] |
| CRE-14 | `tensor_init_randperm_i64` | Bad arguments | NULL rng; n = 0 | NULL, ARGUMENT | [ ] |
| CRE-15 | `tensor_init_rand_uniform_f32` | Range + statistics | `[1000,100]`, [−1, 1), fixed seed | all in range; mean ≈ 0 (±0.01); std ≈ 0.577 (±2 %) | [ ] |
| CRE-16 | `tensor_init_rand_uniform_f32` | Determinism / bad range | same seed twice; min ≥ max | identical / NULL, ARGUMENT | [ ] |
| CRE-17 | `tensor_init_rand_normal_f32` | Statistics / bad std | `[1000,100]`, mean 2, std 0.5; std ≤ 0 | mean ≈ 2 (±0.01), std ≈ 0.5 (±2 %) / NULL, ARGUMENT | [ ] |
| CRE-18 | `tensor_init_rand_kaiming_normal_f32` | Spread | `[784,128]` | std ≈ 0.0505 (±2 %) (also covered by LAY-02) | [ ] |
| CRE-19 | `tensor_init_rand_glorot_uniform_f32` / `_normal_` | Limit / spread | `[784,128]` | within ±0.0811 / std ≈ 0.0468 (±2 %) | [ ] |
| CPY-07 | `tensor_wrap` | Contiguous wrap | `float buf[6]`, dims `[2,3]`, NULL strides | contiguous; reads `0 … 5`; writes reach `buf` | [ ] |
| CPY-08 | `tensor_wrap` | Custom strides / free | dims `[3,2]`, strides `[1,3]`; free | reads `0 3 / 1 4 / 2 5`; `buf` untouched by free | [ ] |
| CPY-09 | `tensor_wrap` | Bad arguments | NULL block; ndims 1; size too small for dims | NULL, ARGUMENT / LAYOUT | [ ] |
| CPY-10 | `tensor_copy` | Shallow copy | A | same storage; write through copy shows in A | [ ] |
| CPY-11 | `tensor_fill_in_place_i64` / `_u8` | Typed fills | i64 −3; u8 255 | exact; wrong dtype → DTYPE; expanded view → LAYOUT | [ ] |
| GET-01 | `tensor_get_flat_f32` / `_i64` / `_u8`, `tensor_set_flat_*` | Round trip | each dtype, index 4 | the value set is read back | [ ] |
| GET-02 | typed get / set | Wrong dtype, index out of range | f32 getter on i64; index 6 on A | DTYPE; ARGUMENT | [ ] |
| GET-03 | `tensor_get_flat_as_f64` / `tensor_set_flat_from_f64` | On a view | transposed A, flat index 1 | reads 3 (the view's order) | [ ] |
| GET-04 | `tensor_set_flat_from_f64` | Value doesn't fit | 256 into u8; 1e40 into f32; 1e19 into i64; 2.5 into i64 | RANGE, tensor untouched | [ ] |
| GET-05 | `tensor_set_flat_from_f64` | Expanded view | write into an expanded view | LAYOUT | [ ] |
| GET-06 | `tensor_item_i64` / `tensor_item_u8` | Single values | `[1,1]` 7; `[2,1]`; wrong dtype | 7 / SHAPE / DTYPE | [ ] |
| VIEW-05 | `tensor_slice` | One row / column / inner block | C | offsets 4 / 2 / 5; values `4 5 6 7` / `2,6,10` / `5 6 / 9 10` | [ ] |
| VIEW-06 | `tensor_slice` | Steps, rounding up | C, steps `[2,2]`; `[1,2]` from column 1 | `0 2 / 8 10`; `1 3 / 5 7 / 9 11` | [ ] |
| VIEW-07 | `tensor_slice` | Write-through, lifetime | write into a slice; free C, then read the slice | C changes; slice still valid | [ ] |
| VIEW-08 | `tensor_slice` | Bad ranges | end past dim; empty range; step 0; wrong range count | NULL, ARGUMENT | [ ] |
| VIEW-09 | `tensor_slice_dim` | MNIST-style batch | `[60000,784]`, dim 0, 64 to 128 | dims `[64,784]`, offset 64×784 | [ ] |
| VIEW-10 | `tensor_reshape` | Contiguous reshape / mismatch | `[2,6]` → `[3,4]`; → `[5,2]` | strides `[4,1]` / NULL, SHAPE | [ ] |
| VIEW-11 | `tensor_flatten` | Start 0 / 1 / 2 / 3 | `[64,28,28]` | `[1,50176]` / `[64,784]` / unchanged / ARGUMENT | [ ] |
| VIEW-12 | `tensor_transpose` | 3-D swaps the last two | B | dims `[2,4,3]`, strides `[12,1,4]` | [ ] |
| VIEW-13 | `tensor_permutate` | Any order | B, order `[2,0,1]` | dims `[4,2,3]`, strides `[1,12,4]`; values by index | [ ] |
| VIEW-14 | `tensor_permutate` | Bad orders | wrong count; axis 3; axis repeated | NULL, ARGUMENT | [ ] |
| VIEW-15 | `tensor_swapaxes` | Swap / bad axis | B, swap 0 and 2; axis 3 | dims `[4,3,2]` / NULL, ARGUMENT | [ ] |
| VIEW-16 | `tensor_expand` | Stretch a column / shrink | `[2,1]` → `[2,3]`; `[2,3]` → `[1,3]` | `10 10 10 / 20 20 20` / NULL, SHAPE | [ ] |
| OPS-12 | `tensor_sub`, `tensor_mul` | Same shape and broadcast | A − A; A × `[1,3]` | all 0; row-scaled | [ ] |
| OPS-13 | `tensor_minimum` | NaN and values | `[NaN, 3]` vs `[0, 2]` | `NaN, 2` | [ ] |
| OPS-14 | `tensor_binary_op` | The generic entry point | A, ADD | same as `tensor_add` | [ ] |
| OPS-15 | `tensor_unary_op` | SQUARE | A | `0 1 4 9 16 25` | [ ] |
| OPS-16 | `tensor_scalar_op_i64` | ADD / SUB / MUL / MAX / MIN | int64 `[1,3]` `1 2 3`, scalar 2 | exact results | [ ] |
| OPS-17 | `tensor_sigmoid` | Values | `-1, 0, 1` | `0.2689, 0.5, 0.7311` (1e-4) | [ ] |
| OPS-18 | `tensor_sigmoid_backward_add_to` | Uses the output | y `0.5`, grad_out 1 | `0.25`, accumulates; int64 → DTYPE; expanded grad_in → LAYOUT | [ ] |
| OPS-19 | `tensor_softmax` | Rows, large values | `[[1,2,3],[-1000,-1000,-1000]]`, axis 1 | `0.0900 0.2447 0.6652 / ⅓ ⅓ ⅓`, no NaN | [ ] |
| OPS-20 | `tensor_softmax` | Middle axis of a 3-D tensor | `[2,3,2]`, axis 1 | each `[:, ·, k]` column sums to 1 | [ ] |
| OPS-21 | `tensor_softmax_backward_add_to` | Known values | p `[0.5, 0.5]`, grad_out `[1, 0]` | `0.25, −0.25`; accumulates | [ ] |
| OPS-22 | `tensor_mul_add_to` | Accumulates | A × A into ones | `1 2 5 10 17 26` | [ ] |
| RED-05 | `tensor_sum_along_axis` | Allocating version, 3-D, bad axis | B, axis 1; A, axis 2 | `[2,1,4]` `12 15 18 21 / 48 51 54 57`; ARGUMENT | [ ] |
| RED-06 | `tensor_sum_over_broadcast_axes_scale_add_to` | Scaled | as RED-04 with scale −1 | `−5 −7 −9` | [ ] |
| IDX-01 | `tensor_index_select` | Rows by index | C, dim 0, indices `[2, 0]` (`[2,1]`) | `8 9 10 11 / 0 1 2 3` | [ ] |
| IDX-02 | `tensor_index_select` | Indices as `[1,N]` | C, dim 1, indices `[[3, 1]]` | `[3,2]`: `3 1 / 7 5 / 11 9` | [ ] |
| IDX-03 | `tensor_index_select` | Bad arguments | index 3 on dim 0 of C; float indices; out shares storage; wrong out shape | ARGUMENT / DTYPE / ARGUMENT / SHAPE | [ ] |
| CAST-01 | `tensor_cast` | Each type pair | f32 ↔ i64 ↔ u8 on small exact values | exact | [ ] |
| CAST-02 | `tensor_cast` | Doesn't fit | 300 → u8; −1 → u8; 2.5 f32 → i64; 2⁶³ → i64 | RANGE (confirm which), `to` untouched | [ ] |
| CAST-03 | `tensor_cast_affine` | Scale and offset | u8 `0, 255` with scale 1/255 | f32 `0, 1` | [ ] |
| CAST-04 | `tensor_cast_affine` | Bad arguments | NaN scale; infinite offset; shape mismatch; expanded `to` | ARGUMENT / ARGUMENT / SHAPE / LAYOUT | [ ] |
| NPY-01 | `tensor_save_npy` / `tensor_load_npy` | Round trip, each dtype | A as f32, i64, u8 | same dtype, dims, exact values | [ ] |
| NPY-02 | `tensor_save_npy` | Non-contiguous tensor | transposed A | loads back as `0 3 / 1 4 / 2 5` | [ ] |
| NPY-03 | `tensor_load_npy` | Broken files | no file; bad magic; version 2.0; truncated | NULL, IO / FORMAT / ARGUMENT / IO-or-FORMAT | [ ] |
| NPY-04 | `tensor_save_npy` | Bad arguments | NULL tensor; NULL or empty path; unwritable path | ARGUMENT / ARGUMENT / IO | [ ] |
| PRT-01 | `tensor_print`, `tensor_info_print` | Smoke test | A, a view, NULL | no crash | [ ] |
| MM-06 | `tensor_matmul` | Odd sizes vs reference | random 37×53 × 53×29 | matches a plain triple loop in the test (rel. tol 1e-5) | [ ] |
| MM-07 | `tensor_matmul` | Two-way batch broadcast | `[4,1,4,6,5]` × `[2,1,5,8]` | shape `[4,2,4,6,8]`; spot values match a plain loop | [ ] |
| MM-08 | `tensor_matmul` | Errors | wrong out shape; int64 inputs | SHAPE; NOT_IMPLEMENTED | [ ] |

---

## Tape and node ops (`tape.c`)

### Tape mechanics, forward and backward values (`grad_tape_run_tests`)

| ID | Test | Checks | Status |
|---|---|---|---|
| TAPE-01 | `test_tape_init_checks` | capacity 0 → NULL, ARGUMENT | [x] |
| TAPE-02 | `test_tape_growth` | 100 nodes from capacity 1; reset keeps capacity | [x] |
| TAPE-03 | `test_tape_reset_and_reuse` | reset and record again, three times | [x] |
| TAPE-04 | `test_tape_mechanics_on_null` | NULL free / reset are no-ops; NULL tape or node → ARGUMENT | [x] |
| TAPE-05 | `test_tape_forward_fn_broadcasted_add` | `[2,3]` + `[1,3]` | [x] |
| TAPE-06 | `test_tape_forward_fn_broadcasted_sub` | `[2,3]` − `[1,3]` | [x] |
| TAPE-07 | `test_tape_forward_fn_broadcasted_mul` | `[2,3]` × `[1,3]` | [x] |
| TAPE-08 | `test_tape_forward_fn_matmul` | `22 28 / 49 64` | [x] |
| TAPE-09 | `test_tape_forward_fn_relu` | `-1, 0, 1` → `0, 0, 1` | [x] |
| TAPE-10 | `test_tape_forward_fn_tanh` | ±0.7616 | [x] |
| TAPE-11 | `test_tape_forward_fn_sigmoid` | `0.2689, 0.5, 0.7311` | [x] |
| TAPE-12 | `test_tape_forward_fn_softmax` | axis 1, including a row of −1000s | [x] |
| TAPE-13 | `test_tape_forward_fn_sum_all` | 21 | [x] |
| TAPE-14 | `test_tape_forward_fn_scale_2` | scale by −2 | [x] |
| TAPE-15 | `test_tape_forward_fn_mse` | 2.5 | [x] |
| TAPE-16 | `test_tape_forward_fn_cross_entropy` | logits `[0,0]` → ln 2 | [x] |
| TAPE-17 | `test_tape_backward_fn_broadcasted_add` | broadcast input gets the summed gradient (2) | [x] |
| TAPE-18 | `test_tape_backward_fn_broadcasted_sub` | −2 for the broadcast input | [x] |
| TAPE-19 | `test_tape_backward_fn_broadcasted_mul` | each gets the other's values | [x] |
| TAPE-20 | `test_tape_backward_fn_matmul` | `dA = 1·Bᵀ`, `dB = Aᵀ·1` | [x] |
| TAPE-21 | `test_tape_backward_fn_relu` | `0, 1, 1` | [x] |
| TAPE-22 | `test_tape_backward_fn_sigmoid` | `0.25, 0.1966` | [x] |
| TAPE-23 | `test_tape_backward_fn_tanh` | `1, 0.4200` | [x] |
| TAPE-24 | `test_tape_backward_fn_softmax` | sum of softmax → zero gradient | [x] |
| TAPE-25 | `test_tape_backward_fn_scale_2` | −2 | [x] |
| TAPE-26 | `test_tape_backward_fn_mse` | `1, 2` | [x] |
| TAPE-27 | `test_tape_backward_fn_cross_entropy` | `−0.5, 0.5` | [x] |
| TAPE-28 | `test_tape_backward_fn_same_node_must_add` | `a + a`: the two paths add up to 2 | [x] |
| TAPE-29 | `test_tape_backward_fn_diamond` | `2a + 3a` → 5 | [x] |
| TAPE-30 | `test_tape_backward_fn_input_no_grad` | inputs get no gradient | [x] |
| TAPE-31 | `test_tape_backward_fn_mixed_input_param_setting` | parameter gets a gradient, target doesn't | [x] |
| TAPE-32 | `test_tape_backward_fn_same_twice_and_zero_grad` | two steps accumulate (`4 8 12`), `node_zero_grad` clears | [x] |

### Node op errors and gradient checks (`node_ops_run_tests`)

| ID | Test | Checks | Status |
|---|---|---|---|
| NOP-01 | `test_ops_reject_bad_shapes` | add / sub / mul `[2,3]` vs `[4,5]`, matmul inner dims, mse shapes → SHAPE | [x] |
| NOP-02 | `test_ops_reject_bad_arguments` | softmax axis 2, scale int64 by 2.5, NULL tape, NULL nodes → ARGUMENT | [x] |
| NOP-03 | `test_ops_unary_grad_check` | grad check: relu, tanh, sigmoid, scale −1.5, softmax on the middle axis of `[2,3,2]` | [x] |
| NOP-04 | `test_ops_binary_grad_check` | grad check: add and sub with broadcasting, mul, matmul | [x] |
| NOP-05 | `test_ops_losses_checks` | grad check: mse, cross-entropy with hard and soft labels | [x] |
| NOP-06 | `test_ops_tiny_mlp_checks` | grad check: 3 → 4 → 2 MLP, all 26 parameter elements | [x] |

### Planned

| ID | Description | Expected | Status |
|---|---|---|---|
| NOP-07 | `sum_all` grad check on its own (not only as the final reduction) | passes | [ ] |
| NOP-08 | Dtype errors: int64 into `relu`, `matmul`; float labels into hard cross-entropy | DTYPE | [ ] |
| TAPE-33 | `tape_backward` with a non-scalar loss | SHAPE | [ ] |
| TAPE-34 | `tape_backward` with a loss that isn't on this tape | ARGUMENT | [ ] |

---

## Gradient checker (`grad_checker.c`)

Run order matters: GC-01 and GC-02 build the trust chain (backward verified by hand, then the checker
verified against it), before the checker is used on anything else.

| ID | Test | Checks | Status |
|---|---|---|---|
| GC-01 | `test_backward_sum_of_squares_by_hand` | `d/dw sum(w²) = 2w`, exact | [x] |
| GC-02 | `test_grad_checker_passes_on_hand_verified_op` | the checker passes on GC-01's op, 3 checked | [x] |
| GC-03 | `test_grad_checker_report_null_responses` | NULL report → ARGUMENT | [x] |
| GC-04 | `test_grad_checker_null_responses` | NULL model, objective or report → ARGUMENT | [x] |
| GC-05 | `test_grad_checker_bad_config` | NaN or zero eps, zero or negative tolerances → ARGUMENT | [x] |
| GC-06 | `test_grad_checker_known_analytic` | analytic gradient scaled by 1.005 passes; 1.05 and 3.0 fail all 3 | [x] |
| GC-07 | `test_grad_checker_detects_bad_grad` | one element ×3: exactly 1 fails, worst element 1, name "w" | [x] |
| GC-08 | `test_grad_checker_non_finite` | one NaN gradient: fails, `had_non_finite` set | [x] |
| GC-09 | `test_grad_checker_restores_weights_and_obj_on_errors` | non-scalar loss mid-check → SHAPE, weights restored exactly | [x] |
| GC-10 | `test_grad_checker_with_detached_weights` | objective that ignores the weight: all 3 fail | [x] |
| GC-11 | `test_grad_checker_is_deterministic` | two runs give identical reports; weights unchanged | [x] |
| GC-12 | `test_grad_checker_eps_too_small_for_weight` | weight 1e8 → ARGUMENT, weight restored | [x] |
| GC-13 | `test_grad_checker_report_with_several_parameters` | two parameters, 7 checked, 1 failed: `w2[2]`, analytic 3.6, numeric 1.2 | [x] |
| GC-14 | objective returns NULL without setting an error | ARGUMENT, "objective returned NULL…" | [ ] |
| GC-15 | model with a non-float32 dtype (once `float64` exists) | uses the `float64` defaults | [ ] |

---

## Model (`model.c`)

| ID | Test | Checks | Status |
|---|---|---|---|
| MOD-01 | `test_model_init_rejects_non_float` | int64 model → NULL, DTYPE | [x] |
| MOD-02 | `test_model_init_empty` | 0 parameters, dtype f32 | [x] |
| MOD-03 | `test_model_free_null` | NULL is a no-op | [x] |
| MOD-04 | `test_model_add_and_get_parameter` | value kept, requires grad, gradient starts at zero | [x] |
| MOD-05 | `test_model_grows_past_capacity` | 25 parameters, order, values and names survive two reallocations | [x] |
| MOD-06 | `test_model_rejects_duplicate_name` | ARGUMENT; caller still owns the tensor | [x] |
| MOD-07 | `test_model_name_length_boundaries` | 255 characters OK; 256 and "" → ARGUMENT | [x] |
| MOD-08 | `test_model_add_rejects_bad_arguments` | NULL model / name / value → ARGUMENT; int64 tensor → DTYPE | [x] |
| MOD-09 | `test_model_parameter_at_out_of_range` | index == count, NULL model → NULL, ARGUMENT | [x] |
| MOD-10 | `test_model_rollback` | back to 3, name free again; mark past count → ARGUMENT; same count is a no-op | [x] |
| MOD-11 | `test_model_zero_grad` | gradients become zero | [x] |
| MOD-12 | `test_model_sgd_update_exact` | `w − 0.1 g`; gradients untouched | [x] |
| MOD-13 | `test_model_sgd_rejects_bad_learning_rates` | 0, −0.1, NaN, ∞, NULL model → ARGUMENT; weights unchanged | [x] |

## Layer (`layer.c`)

| ID | Test | Checks | Status |
|---|---|---|---|
| LAY-01 | `test_linear_init_shapes_names_and_zero_bias` | `[in, out]` weight, `[1, out]` zero bias, names `fc.weight` / `fc.bias` | [x] |
| LAY-02 | `test_linear_init_kaiming_statistics` | `[784,128]`: mean ≈ 0, std ≈ √(2/784) (3 %) | [x] |
| LAY-03 | `test_linear_init_is_deterministic` | same seed → bit-identical weights | [x] |
| LAY-04 | `test_linear_init_rejects_bad_arguments` | every NULL / zero / too-long name → ARGUMENT, nothing half-added | [x] |
| LAY-05 | `test_linear_init_rolls_back_on_partial_failure` | bias name taken → weight rolled back | [x] |
| LAY-06 | `test_linear_apply_forward_values` | `x·W + b` = `23 27 / 50 63` | [x] |
| LAY-07 | `test_linear_apply_backward_values` | `dW` = `5 5 / 7 7 / 9 9`, `db` = batch size | [x] |
| LAY-08 | `test_linear_apply_rejects_bad_shapes` | bad bias rows or width, wrong x features → SHAPE; NULLs → ARGUMENT | [x] |

## safetensors (`safetensor.c`)

| ID | Test | Checks | Status |
|---|---|---|---|
| ST-01 | `test_safetensors_round_trip_is_exact` | save then load, tolerance 0 (including −0.0, 1e20, 3e−8) | [x] |
| ST-02 | `test_safetensors_file_layout` | 8-byte length, header padded to 8, starts with `{`, right file size | [x] |
| ST-03 | `test_safetensors_loads_hand_written_file` | parameters listed out of data order load correctly | [x] |
| ST-04 | `test_safetensors_accepts_1d_and_scalar_shapes` | PyTorch's `[n]` and `[]` load into `[1, n]` and `[1, 1]` | [x] |
| ST-05 | `test_safetensors_save_rejects_bad_arguments` | NULL model or path, empty path, empty model → ARGUMENT | [x] |
| ST-06 | `test_safetensors_save_to_unwritable_path` | IO, no partial file left | [x] |
| ST-07 | `test_safetensors_load_shape_mismatch` | `[2,3]` vs `[3,2]` → SHAPE | [x] |
| ST-08 | `test_safetensors_load_parameter_set_mismatch` | extra, missing or renamed parameter → FORMAT | [x] |
| ST-09 | `test_safetensors_load_rejects_malformed_headers` | 10 cases: dtype, gaps, overlaps, offsets, trailing data, missing field, duplicate key, not an object, broken JSON | [x] |
| ST-10 | `test_safetensors_load_rejects_broken_files` | no file → IO; shorter than 8 bytes; header length past the file → FORMAT | [x] |
| ST-11 | `test_safetensors_truncated_data_fails_cleanly` | data cut short: fails during validation, model untouched | [x] |
| ST-12 | int64 and uint8 parameters round trip (once models allow them) | exact | [ ] |
| ST-13 | a file written by Python's `safetensors` package loads (fixture checked into the repo) | values match | [ ] |

---

## Not yet tested: other files

| ID | File / function | Description | Expected | Status |
|---|---|---|---|---|
| RNG-01 | `rng_from_seed`, `rng_next_u64` | Same seed, same sequence; different seeds differ | identical / different first 10 values | [ ] |
| RNG-02 | `rng_next_f32` | Range | 10⁵ draws all in [0, 1) | [ ] |
| RNG-03 | `rng_uniform_int` / `rng_uniform_u64` | Range and rough uniformity | n = 10: all in [0, 10), each bucket within 5 % | [ ] |
| RNG-04 | `rng_normal_f32` | Statistics | 10⁵ draws: mean ≈ 0, std ≈ 1 (±2 %) | [ ] |
| RNG-05 | `rng_shuffle_*_array` | Is a permutation | same multiset of values; same seed → same order | [ ] |
| RNG-06 | `rng_free` | NULL | no crash | [ ] |
| JSON-01 | JSON writer | Objects, arrays, strings with escapes, u64 | output parses back to the same values | [ ] |
| JSON-02 | JSON parser | Valid documents | objects, arrays, nested, numbers, `json_object_find` | [ ] |
| JSON-03 | JSON parser | Invalid documents | unterminated string, trailing comma, bad number → FORMAT | [ ] |
| IDXL-01 | `idx_loader` | MNIST images and labels | `[60000, 28, 28]` u8 and `[60000, 1]`; first label 5 | [ ] |
| IDXL-02 | `idx_loader` | Broken files | no file, bad magic, truncated → NULL with an error | [ ] |
| HAR-01 | `test.c` harness | `ASSERT_TENSOR` on uint8 and int64 tensors | a mismatch is reported (today uint8 always passes) | [ ] |

## Later

- [ ] Differential tests against PyTorch / NumPy (random shapes, views, broadcasting, matmul), through `.npy`
- [ ] Property tests: clone(view) == view; transpose twice == original; reshape there and back == original; matmul by eye == input
- [ ] Soak test: create and free views, slices and clones thousands of times; no memory growth
- [ ] Coverage report (`--coverage` + `gcov` / `llvm-cov`): every `CHECK` branch executed
- [ ] Fuzz the IDX, `.npy` and safetensors loaders
- [ ] Regression tests, one per bug already fixed
