# Hosea

![tests](https://github.com/ragnarrlaw/grad-tape/actions/workflows/tests.yml/badge.svg)

A tensor library with reverse-mode automatic differentiation, written from scratch in C11.
No dependencies beyond the C standard library and `libm`.

Hosea is a learning project: every op, every backward rule and every file format is written by hand
and checked by a test. It runs on the CPU, in a single thread, in `float32`.

**Current version: v0.1.0.** Version numbers stay below 1.0 until the CUDA backend runs.

---

## What v0.1.0 can do

It trains an MLP on MNIST to **97.53 %** test accuracy, using only Hosea's own tape.

**Tensors**

- Types: `float32`, `int64`, `uint8`
- Shapes with 2 to 8 dimensions (row vectors are `[1, n]`), strided memory, reference-counted storage
- Views without copies: slice, transpose, permute, swap axes, reshape, flatten, expand (broadcasting)
- Elementwise ops with broadcasting, scalar ops, reductions, batched matmul
- Activations and losses: ReLU, tanh, sigmoid, softmax, MSE, fused softmax + cross-entropy (hard and soft labels)
- Casts with range checks (`tensor_cast`, `tensor_cast_affine`), one-hot, argmax, `index_select`
- Random initialisation: uniform, normal, Kaiming, Glorot (seeded SplitMix64)

**Autodiff**

- A tape (define-by-run): each op records itself, and `tape_backward` walks the tape in reverse
- Node ops: `add`, `sub`, `mul`, `scale`, `matmul`, `relu`, `tanh`, `sigmoid`, `softmax`, `sum_all`, `mse`, softmax cross-entropy (hard and soft labels)
- Broadcasting is handled in backward too: the gradient is summed back over the broadcast axes
- A gradient checker (central differences) that every backward rule has passed

**Models and files**

- `struct model` owns the named parameters; `linear_init_param` / `linear_apply` build a linear layer
- SGD update, `zero_grad`
- safetensors save and load (compatible with PyTorch's `safetensors` package)
- `.npy` save and load, the MNIST IDX loader

**Errors**

- Every public function returns a status (or `NULL`) and fills a thread-local error record:
  `tensor_last_error()` gives the code, the message, and the file, line and function
- Library bugs stop at an `INTERNAL_ASSERT`, which prints and aborts

---

## Results: MNIST

Model: 784 → 128 → ReLU → 10, softmax cross-entropy, SGD (learning rate 0.1), batch size 64,
10 epochs, seed 42. Training uses 55,000 images; the last 5,000 of the training set are kept for validation.

| | Test accuracy | Best validation accuracy |
|---|---|---|
| Hosea | **97.53 %** (9,753 / 10,000) | 97.84 % (epoch 9) |
| PyTorch, evaluating Hosea's saved weights | 97.53 % (9,753 / 10,000) | – |
| PyTorch, trained with the same recipe | 97.29 % | 97.82 % |

The second row is the parity check: PyTorch loads Hosea's safetensors file and gets exactly the same
9,753 correct predictions.

---

## Build and test

You need a C11 compiler (gcc or clang) and `make`. Linux is the tested platform.

```sh
make init     # create build/
make          # build the static library: build/libhosea.a
make test     # build and run every test, with AddressSanitizer and UBSan on
make clean
```

`make test` compiles each source file with `-DTENSOR_CORE_TEST`, which turns on the tests written
inside that file, and runs them all with leak checking on. See [TESTS.md](TESTS.md) for what is tested.

### Examples

| Command | What it does |
|---|---|
| `make run-xor-mlp` | trains a 2 → 4 → 1 tanh network on XOR |
| `make run-housing-mlp` | a small regression MLP |
| `make run-housing-neuron-gc` | gradient check on a single neuron |
| `make run-mnist-load` | loads MNIST and prints a digit |
| `make run-mnist-train` | trains the MNIST MLP (`-O2`) |
| `make run-mnist-train-asan` | the same, under the sanitizers (slow) |
| `make run-mnist-eval` | evaluates saved weights on the test set |
| `make run-npy-format` | writes a tensor as `.npy` |
| `make run-safetensors-format-save` / `-load` | safetensors round trips |

The MNIST files are not in the repository. `examples/3-mnist/load.sh` downloads them into
`examples/3-mnist/data/mnist/`.

---

## A short example

```c
#include "lib.h"

/* loss = sum(w * w): its gradient is 2w */
struct model *m = model_init(DATA_TYPE_FLOAT32);
struct node *w = model_add_parameter(m, "w", tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1, 2, 3}));

struct tape *t = tape_init(8);
struct node *loss = node_op_sum_all(t, node_op_mul(t, w, w));
if (tape_backward(t, loss) != TENSOR_OK) {
	tensor_error_handler_print(tensor_last_error());
}
/* node_gradients(w) is now [2, 4, 6] */

tape_free(t);
model_free(m);
```

Ownership rules:

- The **model** owns its parameters.
- The **tape** owns the nodes recorded on it, including inputs made with `node_init_input`.
  `tape_reset` frees them and keeps the tape's capacity, ready for the next step.

---

## Repository layout

```txt
include/        public headers: lib.h (the API), loader.h (IDX loader)
src/            the library; each file carries its own tests under TENSOR_CORE_TEST
  tensor.c        tensors, views, ops, backward kernels, .npy
  tape.c          nodes, node ops, tape_backward
  grad_checker.c  numerical gradient checks
  model.c         parameters, zero_grad, SGD
  layer.c         linear layer
  safetensor.c    safetensors save / load
  storage.c       reference-counted aligned memory
  error.c         error record and handler
  rand_state.c    SplitMix64 random numbers
  json/           JSON writer and parser (for safetensors headers)
  loader/         MNIST IDX loader
test/           the test harness (test.h, test.c) and runner (main.c)
examples/       XOR, housing, MNIST, .npy, safetensors
```

---

## Known limitations

- CPU only, single thread; matmul is a plain strided loop (no tiling or SIMD yet)
- Models are `float32` only; `float64` comes later
- Calling `tape_backward` twice on the same tape adds the gradients again (reset the tape in between)
- `model_load_safetensors` validates the whole file before it reads any values, but an I/O error in the
  middle of reading can leave a model partly loaded. If you need all-or-nothing, load into a fresh model.
- There is **no Lua frontend yet**: it is planned (see the roadmap)

---

## Roadmap

Features only, in order. Each version is tagged when it is done and tested.

| Version | Goal |
|---|---|
| **v0.1.0** | Tensors, tape autodiff, gradient checker, safetensors, MNIST MLP ≥ 97 % ✅ |
| v0.1.1 | Refactor `tensor.c` into `src/tensor/`: one generic kernel per op, instantiated per data type |
| v0.1.2 | Documentation (`docs/`) |
| v0.2.0 | Optimizers (momentum, RMSprop, Adam, AdamW), CNN (conv2d, pooling), CPU speed (tiling, SIMD, threads), `float64` |
| v0.3.0 | Lua frontend: the library driven from plain Lua through the C API |
| later | Graph networks, recurrent networks, a small transformer, a small image generator |
| **v1.0.0** | CUDA backend (own kernels first, each tested against the CPU version) |
| after | WebGPU backend |

---

## Design decisions

- `size_t` for every size, index and count
- Count down with `for (size_t i = n; i-- > 0;)`; compute second indices (`j = i - missing`), never decrement two counters
- **Every tensor has at least 2 dims**: dim 0 is the batch, row vectors are `[1, n]`
- `data_ptr` points at the view's own first element; views keep their storage alive
- `tensor_init_*` creates; plain verbs (`fill`, `add`, `copy_to`) act on existing tensors; outputs come last
- Core ops fill a caller-provided `out`: no hidden allocation
- Broadcasting uses stride-0 views; the backward of a broadcast is a sum, decided by **shapes**, not strides
- Never write through a zero stride: every output is checked (LAYOUT)
- Reshape and flatten work on contiguous tensors only; clone first otherwise
- Weights are `[in, out]` (PyTorch stores `[out, in]`: transpose when converting), fan_in = `dims[0]`, biases start at zero
- Hard labels are `int64` tensors of shape `[N, 1]`, always range-checked; soft targets are `float32` `[N, C]` rows summing to 1
- Losses are the **mean**, returned as `[1, 1]`; their backward uses the arriving gradient, never an assumed 1
- Backward kernels always accumulate (`_add_to`) and live in the tensor layer, which knows nothing about nodes or tapes
- Gradient naming: `grad_out` = gradient of the node's output (arrives), `grad_in` = gradient of the node's input (sent back)
- Error policy: caller misuse → `CHECK_OR_*` (status or `NULL`); library bugs → `INTERNAL_ASSERT`. An error is reported once, at the lowest level, and passed up unchanged
- Checks state what must be true, with explicit comparisons (`!= NULL`, `> 0`)
- NaN policy: comparison-based ops let NaN through, so problems stay visible
- File formats are NumPy / PyTorch compatible (`.npy`, safetensors); never pickle-based `.pt`
- Write the test table before the function (see [TESTS.md](TESTS.md))
- Test macros: variables inside a macro end with an underscore; arguments are wrapped in parentheses and copied into typed temporaries

---

## License

See [LICENSE](LICENSE).
