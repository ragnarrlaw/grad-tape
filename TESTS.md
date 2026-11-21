# Tests — tensor core

Every test has an ID. Put the ID in the test function's comment (e.g. `/* VIEW-04 */`) so this file
and the code can be matched up. Tick the Status box once the test exists and passes.

**Status:** `[ ]` not written · `[x]` written and passing

## Conventions

- Error cases: call `tensor_clear_error()` first, wrap the call in `test_silence_errors()` / `test_restore_errors()`, then check the return value **and** `ASSERT_LAST_ERROR(...)`.
- Exact values (copies, views, fills, small integer arithmetic): tolerance 0.
- Computed values (sums, matmul, random statistics): use the tolerance given in the row.
- Every test frees everything it creates; the whole suite runs under `-fsanitize=address,undefined` (leak check on Linux).

**Fixtures** (built with a test-side `make_range` helper that fills 0, 1, 2, …)

- **A** = `[2, 3]`, values `0 … 5`, strides `[3, 1]`

  ```txt
  0 1 2
  3 4 5
  ```

- **B** = `[2, 3, 4]`, values `0 … 23`, strides `[12, 4, 1]`
- **C** = `[3, 4]`, values `0 … 11`, strides `[4, 1]`

  ```txt
  0  1  2  3
  4  5  6  7
  8  9 10 11
  ```

---

## Error system (`error.c`)

| ID | Function | Description | Input | Expected | Status |
|---|---|---|---|---|---|
| ERR-01 | `tensor_error_report` | Fills the last-error record | report SHAPE with message "x" | `status` SHAPE, `message` "x", `file`/`line`/`func` set | [x] |
| ERR-02 | `tensor_clear_error` | Resets the record | after ERR-01, clear | `status` OK, empty message | [x] |
| ERR-03 | handler | Handler is called when set | install a counting handler, report once | counter = 1 | [x] |
| ERR-04 | handler | No handler → nothing called, no crash | handler NULL, report once | no crash, record still filled | [x] |
| ERR-05 | `tensor_status_name` | Names every code | each enum value | "OK", "ARGUMENT", "SHAPE", … | [x] |

## Storage (`storage.c`)

| ID | Function | Description | Input | Expected | Status |
|---|---|---|---|---|---|
| STO-01 | `align_size` | Rounds up to the alignment | (32, 1) / (32, 32) / (32, 33) / (32, 0) | 32 / 32 / 64 / 0 | [x] |
| STO-02 | `storage_init` | Basic allocation | 6 elements | not NULL; `n_elements` 6; `refs` 1; flags OWNED | [x] |
| STO-03 | `storage_init` | Block is 32-byte aligned | 6 elements | `(uintptr_t)block_ptr % 32 == 0` | [x] |
| STO-04 | `storage_init` | Byte size rounding | 6 / 8 / 9 elements | size 32 / 32 / 64 bytes | [x] |
| STO-05 | `storage_init` | Whole block usable | 6 elements, write then read all | values read back; no sanitizer report | [x] |
| STO-06 | `storage_init` | Zero elements rejected | 0 | NULL, ARGUMENT | [x] |
| STO-07 | `storage_init` | Byte-count overflow rejected | `SIZE_MAX / sizeof(float) + 1` | NULL, OVERFLOW | [x] |
| STO-08 | `storage_wrap` | Wraps a caller buffer | `float buf[6]` | not NULL; `block_ptr == buf`; `n_elements` 6; flags BORROWED; `refs` 1 | [x] |
| STO-09 | `storage_wrap` | Release doesn't free the buffer | wrap `buf`, release | `buf` still readable/writable; no sanitizer report | [x] |
| STO-10 | `storage_wrap` | Bad arguments | NULL ptr / 0 elements / 0 size | NULL, ARGUMENT (one test each) | [x] |
| STO-11 | `storage_retain` | Returns the same pointer | any storage | `storage_retain(s) == s` | [x] |
| STO-12 | retain / release | Reference counting | init → retain → release → use → release | after first release still usable; second release frees (no leak) | [x] |
| STO-13 | `storage_release` | NULL is a no-op | NULL | no crash | [x] |

## Shape helpers (static, tested inside `tensor.c`)

| ID | Function | Description | Input | Expected | Status |
|---|---|---|---|---|---|
| HLP-01 | `calculate_strides` | 3-D | `[2, 3, 4]` | `[12, 4, 1]` | [x] |
| HLP-02 | `calculate_strides` | 4-D | `[3, 3, 3, 3]` | `[27, 9, 3, 1]` | [x] |
| HLP-03 | `calculate_strides` | Size-1 dim | `[5, 1]` | `[1, 1]` | [x] |
| HLP-04 | `calculate_total_elements` | Normal | `[2, 3, 4]` | 24 | [x] |
| HLP-05 | `calculate_total_elements` | Zero dim | `[2, 0]` | ARGUMENT | [x] |
| HLP-06 | `calculate_total_elements` | Overflow | `[SIZE_MAX, 2]` | OVERFLOW | [x] |
| HLP-07 | `unroll_flat_index` | Flat → index on `[20, 3, 3]` | 0 / 99 / 100 / 179 | `[0,0,0]` / `[11,0,0]` / `[11,0,1]` / `[19,2,2]` | [x] |
| HLP-08 | `calculate_fans` | Linear weight | `[784, 128]` | fan_in 784, fan_out 128 | [x] |
| HLP-09 | `calculate_fans` | Conv-style weight | `[3, 16, 3, 3]` | receptive field 9 → fan_in 27, fan_out 144 | [x] |
| HLP-10 | `calculate_fans` | Zero dim | `[784, 0]` | ARGUMENT | [x] |
| HLP-11 | `compute_broadcast_shape` | Row | `[2,3]` & `[1,3]` | `[2, 3]` | [x] |
| HLP-12 | `compute_broadcast_shape` | Both stretched | `[2,1]` & `[1,4]` | `[2, 4]` | [x] |
| HLP-13 | `compute_broadcast_shape` | Larger-is-1 case | `[5,1,1]` & `[2,3]` | `[5, 2, 3]` | [x] |
| HLP-14 | `compute_broadcast_shape` | Missing leading dim | `[2,3]` & `[4,2,3]` | `[4, 2, 3]` | [x] |
| HLP-15 | `compute_broadcast_shape` | Conflict | `[2,3]` & `[2,2]` | SHAPE | [x] |
| HLP-16 | `compute_expanded_strides` | Add leading dim | `[1,3]` strides `[3,1]` → `[4,1,3]` | `[0, 3, 1]` | [x] |
| HLP-17 | `compute_expanded_strides` | Stretch a column | `[2,1]` strides `[1,1]` → `[2,3]` | `[1, 0]` | [x] |
| HLP-18 | `compute_expanded_strides` | Conflict | `[2,3]` → `[2,2]` | SHAPE | [x] |
| HLP-19 | `index_advance` | Walks every index in order *(once the helper exists)* | `[2, 3, 4]` from `[0,0,0]` | 23 advances in row-major order, 24th returns false | [x] |

## Creation

| ID | Function | Description | Input | Expected | Status |
|---|---|---|---|---|---|
| CRE-01 | `tensor_init` | Basic | `[2, 3]` | ndims 2; dims `[2,3]`; strides `[3,1]`; n 6; contiguous | [ ] |
| CRE-02 | `tensor_init` | Bad arguments | ndims 1 / ndims 9 / NULL dims / zero dim | NULL, ARGUMENT (one test each) | [ ] |
| CRE-03 | `tensor_init_fill` | Fill value | `[2, 3]`, 2.5 | every value exactly 2.5 | [ ] |
| CRE-04 | `tensor_init_zero` / `_one` | Zeros / ones | `[2, 3]` | all exactly 0 / all exactly 1 | [ ] |
| CRE-05 | `tensor_init_eye` | Identity | `[3, 3]` | 1 on diagonal, 0 elsewhere (exact) | [ ] |
| CRE-06 | `tensor_init_eye` | Not square | `[2, 3]` | NULL, SHAPE | [ ] |
| CRE-07 | `tensor_init_bias` | Zero bias | 4 | `[1, 4]`, all 0 | [ ] |
| CRE-08 | `tensor_init_bias` | Zero outputs | 0 | NULL, ARGUMENT | [ ] |
| CRE-09 | `tensor_init_rand_uniform` | Range + statistics | `[1000, 100]`, [−1, 1), fixed seed | all in range; mean ≈ 0 (±0.01); std ≈ 0.577 (±2%) | [ ] |
| CRE-10 | `tensor_init_rand_uniform` | Determinism | same seed twice | identical tensors | [ ] |
| CRE-11 | `tensor_init_rand_uniform` | Bad range | start ≥ end | NULL, ARGUMENT | [ ] |
| CRE-12 | `tensor_init_rand_normal` | Statistics | `[1000, 100]`, mean 2, std 0.5 | mean ≈ 2 (±0.01); std ≈ 0.5 (±2%) | [ ] |
| CRE-13 | `tensor_init_rand_normal` | Bad std | std ≤ 0 | NULL, ARGUMENT | [ ] |
| CRE-14 | Kaiming normal | Spread | `[784, 128]` | std ≈ 0.0505 (±2%) | [ ] |
| CRE-15 | Kaiming uniform | Limit | `[784, 128]` | every value within ±0.0875 | [ ] |
| CRE-16 | Glorot normal | Spread | `[784, 128]` | std ≈ 0.0468 (±2%) | [ ] |
| CRE-17 | Glorot uniform | Limit | `[784, 128]` | every value within ±0.0811 | [ ] |

## Wrap, clone, copy, copy_to, fill, free

| ID | Function | Description | Input | Expected | Status |
|---|---|---|---|---|---|
| CPY-01 | `tensor_wrap` | Contiguous wrap | `float buf[6]` (0…5), dims `[2,3]`, NULL strides | contiguous; `data_ptr == buf`; reads 0…5 | [ ] |
| CPY-02 | `tensor_wrap` | Writes reach the buffer | write 9 at (1, 2) | `buf[5] == 9` | [ ] |
| CPY-03 | `tensor_wrap` | Free leaves buffer alone | free the tensor | `buf` still usable; no sanitizer report | [ ] |
| CPY-04 | `tensor_wrap` | Custom strides | `buf` 0…5, dims `[3,2]`, strides `[1,3]` | reads `0 3 / 1 4 / 2 5` | [ ] |
| CPY-05 | `tensor_wrap` | Bad arguments | NULL block / ndims 1 | NULL, ARGUMENT | [ ] |
| CPY-06 | `tensor_clone` | Deep copy | A | same values; different `data_ptr`; contiguous; changing clone leaves A | [ ] |
| CPY-07 | `tensor_clone` | Clone of a view | transposed view of A | contiguous `[3,2]`: `0 3 1 4 2 5`; strides `[2, 1]` | [ ] |
| CPY-08 | `tensor_copy` | Shallow copy | A | same storage; write through copy shows in A | [ ] |
| CPY-09 | `tensor_copy_to` | Plain copy | A → fresh `[2,3]` | 0…5 | [ ] |
| CPY-10 | `tensor_copy_to` | Strided source | transposed view of A → fresh `[3,2]` | `0 3 1 4 2 5` | [ ] |
| CPY-11 | `tensor_copy_to` | Strided destination | `[1,3]` `7 8 9` → middle row (slice) of zeroed `[3,3]` | `0 0 0 / 7 8 9 / 0 0 0` | [ ] |
| CPY-12 | `tensor_copy_to` | Shape mismatch | `[2,3]` → `[3,2]` | SHAPE | [ ] |
| CPY-13 | `tensor_fill_in_place` | Fill a view | middle row of zeroed `[3,3]` with 7 | only that row is 7 | [ ] |
| CPY-14 | `tensor_fill_in_place` | Fill a transposed view | transposed view of zeroed `[2,3]` with 1 | all six cells 1 | [ ] |
| CPY-15 | `tensor_free` | NULL | NULL | no crash | [ ] |

## Views

| ID | Function | Description | Input | Expected | Status |
|---|---|---|---|---|---|
| VIEW-01 | `tensor_slice` | Whole tensor | C, starts `[0,0]` ends `[3,4]` steps `[1,1]` | dims `[3,4]`; strides `[4,1]`; offset 0; 0…11; contiguous | [ ] |
| VIEW-02 | `tensor_slice` | One row | C, `[1,0]` / `[2,4]` / `[1,1]` | dims `[1,4]`; strides `[4,1]`; offset 4; `4 5 6 7` | [ ] |
| VIEW-03 | `tensor_slice` | One column | C, `[0,2]` / `[3,3]` / `[1,1]` | dims `[3,1]`; strides `[4,1]`; offset 2; `2, 6, 10` | [ ] |
| VIEW-04 | `tensor_slice` | Inner block | C, `[1,1]` / `[3,3]` / `[1,1]` | dims `[2,2]`; strides `[4,1]`; offset 5; `5 6 / 9 10` | [ ] |
| VIEW-05 | `tensor_slice` | Steps in both dims | C, `[0,0]` / `[3,4]` / `[2,2]` | dims `[2,2]`; strides `[8,2]`; offset 0; `0 2 / 8 10` | [ ] |
| VIEW-06 | `tensor_slice` | Uneven step (round up) | C, `[0,1]` / `[3,4]` / `[1,2]` | dims `[3,2]`; strides `[4,2]`; offset 1; `1 3 / 5 7 / 9 11` | [ ] |
| VIEW-07 | `tensor_slice` | Write-through | write 99 into VIEW-04's first cell | C row 1 becomes `4 99 6 7`; nothing else changes | [ ] |
| VIEW-08 | `tensor_slice` | Slice of a slice | row 1 of VIEW-04 | offset 9 (5 + 1×4); dims `[1,2]`; `9 10` | [ ] |
| VIEW-09 | `tensor_slice` | Slice of a transpose | Cᵀ = view dims `[4,3]` strides `[1,4]`; rows 1–2 | offset 1; dims `[2,3]`; strides `[1,4]`; `1 5 9 / 2 6 10` | [ ] |
| VIEW-10 | `tensor_slice` + clone | Clone a non-contiguous slice | clone of VIEW-04 | contiguous `5 6 9 10`; changing it leaves C | [ ] |
| VIEW-11 | `tensor_slice` | Lifetime | slice C, free C, read slice | values still correct; freeing slice leaks nothing | [ ] |
| VIEW-12 | `tensor_slice` | End past the dim | column end 5 on C | NULL, ARGUMENT | [ ] |
| VIEW-13 | `tensor_slice` | Empty range | rows 2 to 2 | NULL, ARGUMENT | [ ] |
| VIEW-14 | `tensor_slice` | Step 0 | step 0 | NULL, ARGUMENT | [ ] |
| VIEW-15 | `tensor_slice` | Start > end | start 3, end 1 | NULL, ARGUMENT | [ ] |
| VIEW-16 | `tensor_slice` | Wrong range count | 1 range for C | NULL, ARGUMENT | [ ] |
| VIEW-17 | `tensor_slice` | General 3-D slice | B, `[1,0,1]` / `[2,3,4]` / `[1,2,2]` | dims `[1,2,2]`; strides `[12,8,2]`; offset 13; `13 15 / 21 23` | [ ] |
| VIEW-18 | `tensor_slice` | General slice of a non-contiguous parent | Bᵀ = view dims `[2,4,3]` strides `[12,1,4]`; `[1,1,0]` / `[2,4,3]` / `[1,2,2]` | dims `[1,2,2]`; strides `[12,2,8]`; offset 13; `13 21 / 15 23` (transpose of VIEW-17) | [ ] |
| VIEW-19 | `tensor_slice_dim` | Rows of a batch | C, dim 0, 1 to 3, step 1 | dims `[2,4]`; offset 4; `4 … 11` | [ ] |
| VIEW-20 | `tensor_slice_dim` | MNIST-style batch | `[60000, 784]`, dim 0, 64 to 128 | dims `[64, 784]`; offset 64×784 | [ ] |
| VIEW-21 | `tensor_view` | Transposed view | A, dims `[3,2]`, strides `[1,3]`, offset 0 | `0 3 / 1 4 / 2 5`; not contiguous | [ ] |
| VIEW-22 | `tensor_view` | Contiguous flag | A, dims `[2,3]`, strides `[3,1]` | contiguous flag set | [ ] |
| VIEW-23 | `tensor_view` | Out of bounds | A, dims `[3,3]`, strides `[3,1]` | NULL, LAYOUT | [ ] |
| VIEW-24 | `tensor_view` | View of a view | VIEW-02 (offset 4), new view offset 1 | starts at block position 5 | [ ] |
| VIEW-25 | `tensor_reshape` | Contiguous reshape | `[2,6]` (0…11) → `[3,4]` | row 1 `4 5 6 7`; strides `[4, 1]` | [ ] |
| VIEW-26 | `tensor_reshape` | More dims | `[2,6]` → `[2,3,2]` | strides `[6, 2, 1]` | [ ] |
| VIEW-27 | `tensor_reshape` | Count mismatch | `[2,6]` → `[5,2]` | NULL, SHAPE | [ ] |
| VIEW-28 | `tensor_reshape` | Non-contiguous source | transposed view of A → `[1,6]` | NULL, LAYOUT | [ ] |
| VIEW-29 | `tensor_flatten` | Start 0 / 1 / 2 / 3 | `[64,28,28]` | `[1,50176]` / `[64,784]` / unchanged / ARGUMENT | [ ] |
| VIEW-30 | `tensor_transpose` | 2-D | A | dims `[3,2]`; strides `[1,3]`; `0 3 1 4 2 5` | [ ] |
| VIEW-31 | `tensor_transpose` | 3-D swaps last two only | B | dims `[2,4,3]`; strides `[12,1,4]` | [ ] |
| VIEW-32 | `tensor_expand` | Add leading dim | `[1,3]` → `[4,1,3]` | dims `[4,1,3]`; strides `[0,3,1]`; not contiguous | [ ] |
| VIEW-33 | `tensor_expand` | Stretch a column | `[2,1]` (10, 20) → `[2,3]` | `10 10 10 / 20 20 20` | [ ] |
| VIEW-34 | `tensor_expand` | Shrink rejected | `[2,3]` → `[1,3]` | NULL, SHAPE | [ ] |

## Operations

| ID | Function | Description | Input | Expected | Status |
|---|---|---|---|---|---|
| OPS-01 | `tensor_add` | Same shape (fast path) | A + A | `0 2 4 6 8 10` | [ ] |
| OPS-02 | `tensor_sub` | Same shape | A − A | all 0 | [ ] |
| OPS-03 | `tensor_mul` | Same shape | A × A | `0 1 4 9 16 25` | [ ] |
| OPS-04 | `tensor_div` | Same shape | A ÷ (`[2,3]` filled with 2) | `0 0.5 1 1.5 2 2.5` | [ ] |
| OPS-05 | `tensor_add` | Broadcast a row (bias) | A + `[1,3]` `10 20 30` | `10 21 32 / 13 24 35` | [ ] |
| OPS-06 | `tensor_add` | Broadcast a column | A + `[2,1]` `100, 200` | `100 101 102 / 203 204 205` | [ ] |
| OPS-07 | `tensor_add` | Both stretched | `[2,1]` `1, 2` + `[1,4]` `10 20 30 40` | `11 21 31 41 / 12 22 32 42` | [ ] |
| OPS-08 | `tensor_add` | Strided input (slow path) | transposed view of A + contiguous `[3,2]` | correct elementwise sums | [ ] |
| OPS-09 | `tensor_add` | In place | out = A, A + A | A becomes `0 2 4 6 8 10` | [ ] |
| OPS-10 | `tensor_add` | Wrong out shape | A + A into `[3,2]` | SHAPE | [ ] |
| OPS-11 | `tensor_add` | Incompatible shapes | `[2,3]` + `[2,2]` | SHAPE | [ ] |
| OPS-12 | `tensor_unary_op` | Square | A | `0 1 4 9 16 25` | [ ] |
| OPS-13 | `tensor_unary_op` | On a view | transposed view of A, square | values in the view's order | [ ] |
| OPS-14 | `tensor_unary_op` | Out shape mismatch | A into `[3,2]` | SHAPE | [ ] |
| OPS-15 | `tensor_scalar_op` | +1 / ×2 / ÷2 / −1 | A | `1…6` / `0 2 4 6 8 10` / `0 0.5 … 2.5` / `−1 … 4` | [ ] |
| OPS-16 | `tensor_sum_along_axis` | Axis 0 | A | `[1,3]`: `3 5 7` | [ ] |
| OPS-17 | `tensor_sum_along_axis` | Axis 1 | A | `[2,1]`: `3, 12` | [ ] |
| OPS-18 | `tensor_sum_along_axis` | Non-contiguous source | Aᵀ, axis 0 | `[1,2]`: `3 12` | [ ] |
| OPS-19 | `tensor_sum_along_axis` | 3-D | B, axis 1 | `[2,1,4]`: `12 15 18 21 / 48 51 54 57` | [ ] |
| OPS-20 | `tensor_sum_along_axis` | Bad axis | A, axis 2 | ARGUMENT | [ ] |
| OPS-21 | `tensor_sum_along_axis_and_add_to` | Adds, axis 0 | A into dst filled with 1 | `4 6 8` | [ ] |
| OPS-22 | `tensor_sum_along_axis_and_add_to` | Adds, axis 1 (dst strides) | A into `[2,1]` filled with 1 | `4, 13` | [ ] |
| OPS-23 | `tensor_sum_along_axis_and_add_to` | Wrong dst shape | A, axis 0 into `[2,3]` | SHAPE | [ ] |

## Matmul

| ID | Function | Description | Input | Expected | Status |
|---|---|---|---|---|---|
| MM-01 | `tensor_matmul` | Hand-checked 2-D | `[[1,2,3],[4,5,6]]` × `[[7,8],[9,10],[11,12]]` | `58 64 / 139 154` | [ ] |
| MM-02 | `tensor_matmul` | Identity | A × eye(3) | A | [ ] |
| MM-03 | `tensor_matmul` | Dot product | `[1,3]` `1 2 3` × `[3,1]` `4, 5, 6` | 32 | [ ] |
| MM-04 | `tensor_matmul` | Batched, equal batches | `[2,2,3]` × `[2,3,2]`, both batches = MM-01 | MM-01 result twice | [ ] |
| MM-05 | `tensor_matmul` | Shared weight | `[2,2,3]` × `[3,2]` | MM-01 result twice | [ ] |
| MM-06 | `tensor_matmul` | Transposed view input | Aᵀ view vs the same values as a contiguous clone | identical results | [ ] |
| MM-07 | `tensor_matmul` | Output overwritten | out pre-filled with garbage, MM-01 | `58 64 / 139 154` | [ ] |
| MM-08 | `tensor_matmul` | Two-way batch broadcast | `[4,1,4,6,5]` × `[2,1,5,8]`, random values | shape `[4,2,4,6,8]`; spot values match a plain loop in the test (rel. tol 1e-5) | [ ] |
| MM-09 | `tensor_matmul` | Odd sizes vs reference | random 37×53 × 53×29 | matches a plain triple loop in the test (rel. tol 1e-5) | [ ] |
| MM-10 | `tensor_matmul` | Inner dims differ | `[2,3]` × `[2,3]` | SHAPE | [ ] |
| MM-11 | `tensor_matmul` | Wrong out shape | MM-01 into `[3,3]` | SHAPE | [ ] |
| MM-12 | `tensor_matmul` | Wrong out ndims | MM-01 into `[1,2,2]` | SHAPE | [ ] |
| MM-13 | `tensor_matmul` | Batch conflict | `[2,2,3]` × `[3,3,2]` | SHAPE | [ ] |
| MM-14 | `tensor_matmul` | Out is an input | out == a | ARGUMENT | [ ] |

## Info

| ID | Function | Description | Input | Expected | Status |
|---|---|---|---|---|---|
| INFO-01 | `tensor_get_info` | Snapshot | A | ndims, dims, strides, n, contiguous all match | [ ] |
| INFO-02 | `tensor_get_info` | NULL tensor | NULL | ARGUMENT | [ ] |

## Regression tests (one per bug already fixed)

| ID | Bug it guards against | Test | Expected | Status |
|---|---|---|---|---|
| REG-01 | Handler called only when NULL (segfault) | install a counting handler, report | counter = 1, no crash | [ ] |
| REG-02 | Inverted overflow check in `storage_init` | `storage_init(6)` | succeeds | [ ] |
| REG-03 | `align_size` returned size×32 / too small | `align_size(32, 24)` | 32 | [ ] |
| REG-04 | `memcpy` copied bytes instead of dims | `tensor_init([2,3,4])` | all three dims stored | [ ] |
| REG-05 | `tensor_wrap` never set `data_ptr` | CPY-01 | `data_ptr == buf` | [ ] |
| REG-06 | `tensor_eye` column stride wrong | CRE-05 on `[4,4]` | correct diagonal, no sanitizer report | [ ] |
| REG-07 | Random fills used byte size as count | CRE-09 under sanitizer | no out-of-bounds write | [ ] |
| REG-08 | `copy_to` never advanced `dst_offset` | CPY-09 | all six values copied | [ ] |
| REG-09 | `sum_along_axis_and_add_to` used src strides for dst | OPS-22 | `4, 13`, no sanitizer report | [ ] |
| REG-10 | `calculate_fans` rejected 2-D weights | HLP-08 | succeeds | [ ] |
| REG-11 | `tensor_reshape` copied old strides | VIEW-25 | row 1 `4 5 6 7` | [ ] |
| REG-12 | `tensor_flatten` inserted an extra 1 | VIEW-29 start 1 | `[64, 784]` | [ ] |
| REG-13 | Matmul result dims both the common dim | MM-01 shape | `[2, 2]` | [ ] |
| REG-14 | Matmul batch counter bumped a matrix dim | MM-04 | both batches correct | [ ] |

## Later

- [ ] Differential tests against PyTorch / NumPy (random shapes, views, broadcasting; matmul)
- [ ] Property tests: clone(view) == view; transpose twice == original; reshape there and back == original; matmul by eye == input; broadcast shape is symmetric
- [ ] Soak test: create/free views, slices and clones thousands of times; refcounts balanced, no memory growth
- [ ] Coverage report (`--coverage` + `gcov`/`llvm-cov`): every `CHECK` branch executed
- [ ] Gradient checks (once the tape exists)
- [ ] Fuzz the MNIST IDX loader
