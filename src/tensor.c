#include "internal.h"
#include "lib.h"
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <tgmath.h>

/* ------------------------------------------------------------------------------------------------------------------------ */

#define FLAG_TENSOR_CONTIGUOUS (1u << 0) // (0000 0001)
#define FLAG_TENSOR_VIEW (1u << 1)		 // (0000 0010)

#define MAXIMUM(x, y) (((x) != (x)) ? (x) : ((y) != (y)) ? (y) : ((x) > (y) ? (x) : (y)))
#define MINIMUM(x, y) (((x) != (x)) ? (x) : ((y) != (y)) ? (y) : ((x) < (y) ? (x) : (y)))

static inline double sigmoid_f64(double x);
static inline float sigmoid_f32(float x);
#define SIGMOID(x) _Generic((x), float: sigmoid_f32, double: sigmoid_f64)(x)

#define SCALAR_OP_CONTIGUOUS_LOOP(TYPE, EXPRESSION)                                                                                                                                                                                                                                                                                                                                                                                                                                                                \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *src_data_ = (const TYPE *)src->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		TYPE *out_data_ = (TYPE *)out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
		const TYPE y = (TYPE)scalar;                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		for (size_t i_ = 0; i_ < src->n_elements; i_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
			const TYPE x = src_data_[i_];                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
			out_data_[i_] = (TYPE)(EXPRESSION);                                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
	} while (0)

#define SCALAR_OP_STRIDED_LOOP(TYPE, EXPRESSION)                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *src_data_ = (const TYPE *)src->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		TYPE *out_data_ = (TYPE *)out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
		const TYPE y = (TYPE)scalar;                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			const TYPE x = src_data_[index_to_offset(src->ndims, src->strides, idx_)];                                                                                                                                                                                                                                                                                                                                                                                                                             \
			out_data_[index_to_offset(out->ndims, out->strides, idx_)] = (TYPE)(EXPRESSION);                                                                                                                                                                                                                                                                                                                                                                                                                       \
		} while (index_advance(src->ndims, src->dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
	} while (0)

/* ---- the loops: written once, for any element type ---- */
#define BINARY_OP_CONTIGUOUS_LOOP(TYPE, EXPRESSION)                                                                                                                                                                                                                                                                                                                                                                                                                                                                \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *a_data_ = (const TYPE *)a->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *b_data_ = (const TYPE *)b->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		TYPE *out_data_ = (TYPE *)out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
		for (size_t i_ = 0; i_ < a->n_elements; i_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
			const TYPE x = a_data_[i_];                                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
			const TYPE y = b_data_[i_];                                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
			out_data_[i_] = (TYPE)(EXPRESSION);                                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
	} while (0)

#define BINARY_OP_STRIDED_LOOP(TYPE, EXPRESSION)                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *a_data_ = (const TYPE *)a->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *b_data_ = (const TYPE *)b->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		TYPE *out_data_ = (TYPE *)out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			const TYPE x = a_data_[index_to_offset(broadcast_ndims, a_op_strides, idx_)];                                                                                                                                                                                                                                                                                                                                                                                                                          \
			const TYPE y = b_data_[index_to_offset(broadcast_ndims, b_op_strides, idx_)];                                                                                                                                                                                                                                                                                                                                                                                                                          \
			out_data_[index_to_offset(broadcast_ndims, out->strides, idx_)] = (TYPE)(EXPRESSION);                                                                                                                                                                                                                                                                                                                                                                                                                  \
		} while (index_advance(broadcast_ndims, broadcast_dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                            \
	} while (0)

/* ---- the binary operations: listed once ---- */
#define DISPATCH_BINARY_OP(LOOP, TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                             \
	switch (op) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
	case TENSOR_BINARY_OP_ADD:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
		LOOP(TYPE, x + y);                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	case TENSOR_BINARY_OP_SUB:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
		LOOP(TYPE, x - y);                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	case TENSOR_BINARY_OP_MUL:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
		LOOP(TYPE, x * y);                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	case TENSOR_BINARY_OP_DIV:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
		LOOP(TYPE, x / y);                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	case TENSOR_BINARY_OP_MAXIMUM:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
		LOOP(TYPE, MAXIMUM(x, y));                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	case TENSOR_BINARY_OP_MINIMUM:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
		LOOP(TYPE, MINIMUM(x, y));                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	}

/* ---- the types: listed once for binary ops ---- */
#define DISPATCH_BINARY_OP_FOR_DTYPES(DTYPE, LOOP)                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
	switch (DTYPE) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
	case DATA_TYPE_FLOAT32:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        \
		DISPATCH_BINARY_OP(LOOP, float);                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	case DATA_TYPE_INT64:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
		DISPATCH_BINARY_OP(LOOP, int64_t);                                                                                                                                                                                                                                                                                                                                                                                                                                                                         \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	default:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		INTERNAL_ASSERT(false, "unsupported data type %d reached a dispatch", (int)(DTYPE));                                                                                                                                                                                                                                                                                                                                                                                                                       \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	}

#define UNARY_CONTIGUOUS_LOOP(TYPE, EXPRESSION)                                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *src_data_ = (const TYPE *)src->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		TYPE *out_data_ = (TYPE *)out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
		for (size_t i_ = 0; i_ < src->n_elements; i_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
			const TYPE x = src_data_[i_];                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
			out_data_[i_] = (TYPE)(EXPRESSION);                                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
	} while (0)

#define UNARY_STRIDED_LOOP(TYPE, EXPRESSION)                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *src_data_ = (const TYPE *)src->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		TYPE *out_data_ = (TYPE *)out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			const TYPE x = src_data_[index_to_offset(src->ndims, src->strides, idx_)];                                                                                                                                                                                                                                                                                                                                                                                                                             \
			out_data_[index_to_offset(out->ndims, out->strides, idx_)] = (TYPE)(EXPRESSION);                                                                                                                                                                                                                                                                                                                                                                                                                       \
		} while (index_advance(src->ndims, src->dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
	} while (0)

/* ---- the unary operations: listed once ---- */
#define DISPATCH_UNARY_OP(LOOP, TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                              \
	switch (op) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
	case TENSOR_UNARY_OP_SQUARE:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
		LOOP(TYPE, x * x);                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	case TENSOR_UNARY_OP_TANH:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
		LOOP(TYPE, tanh(x));                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	case TENSOR_UNARY_OP_RELU:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
		LOOP(TYPE, MAXIMUM(x, (TYPE)0));                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	case TENSOR_UNARY_OP_SIGMOID:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
		LOOP(TYPE, SIGMOID(x));                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	}

/* ---- the types: listed once for unary ops ---- */
#define DISPATCH_UNARY_OP_FOR_FLOAT_DTYPES(DTYPE, LOOP)                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
	switch (DTYPE) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
	case DATA_TYPE_FLOAT32:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        \
		DISPATCH_UNARY_OP(LOOP, float);                                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	default:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		INTERNAL_ASSERT(false, "unsupported data type %d reached a dispatch", (int)(DTYPE));                                                                                                                                                                                                                                                                                                                                                                                                                       \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	}

#define DISPATCH_FN_BODY_FOR_DTYPES(DTYPE, BODY)                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
	switch (DTYPE) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
	case DATA_TYPE_FLOAT32:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        \
		BODY(float);                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	case DATA_TYPE_INT64:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
		BODY(int64_t);                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             \
		break;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	default:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		INTERNAL_ASSERT(false, "unsupported data type %d reached a dispatch", (int)(DTYPE));                                                                                                                                                                                                                                                                                                                                                                                                                       \
		break; /* rejected by the dtype check */                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
	}

static enum tensor_status calculate_strides(const size_t ndims, const size_t *dims, size_t *strides_out);
static enum tensor_status calculate_fans(const size_t ndims, const size_t *dims, size_t *fan_in, size_t *fan_out);
static enum tensor_status calculate_total_elements(const size_t ndims, const size_t *dims, size_t *n_elements);
// need this guy for multi-thread cases, when giving blocks of starting points to threads as starting points.
static void unroll_flat_index(const size_t index, const size_t ndims, const size_t *dims, size_t *out_index);
static enum tensor_status matmul_op_f32(const struct tensor *a, const struct tensor *b, struct tensor *out, float alpha, float beta);
static void mm_2d_kernel(size_t m, size_t n, size_t k, const float *a, size_t a_row_stride, size_t a_col_stride, const float *b, size_t b_row_stride, size_t b_col_stride, float *o, size_t o_row_stride, size_t o_col_stride);
static void gemm_2d_kernel(size_t m, size_t n, size_t k, const float *a, size_t a_row_stride, size_t a_col_stride, const float *b, size_t b_row_stride, size_t b_col_stride, float *o, size_t o_row_stride, size_t o_col_stride, float alpha, float beta);
static void gemm_2d_kernel_f32(size_t m, size_t n, size_t k, const float *a, size_t a_row_stride, size_t a_col_stride, const float *b, size_t b_row_stride, size_t b_col_stride, float *o, size_t o_row_stride, size_t o_col_stride, float alpha, float beta);
static void gemm_2d_kernel_i64(size_t m, size_t n, size_t k, const int64_t *a, size_t a_row_stride, size_t a_col_stride, const int64_t *b, size_t b_row_stride, size_t b_col_stride, int64_t *o, size_t o_row_stride, size_t o_col_stride, int64_t alpha, int64_t beta);
static enum tensor_status compute_expanded_tensor_strides(const struct tensor *src, const size_t ndims, const size_t *dims, size_t *strides_out);
static enum tensor_status compute_broadcast_shape(const size_t a_ndims, const size_t *a_dims, const size_t b_ndims, const size_t *b_dims, size_t *out_ndims, size_t *out_dims);
static enum tensor_status compute_expanded_strides(const size_t src_ndims, const size_t *src_dims, const size_t *src_strides, const size_t target_ndims, const size_t *target_dims, size_t *strides_out);
static bool is_tensor_contiguous(const size_t ndims, const size_t *dims, const size_t *strides);
/* the max and the sum of exp(x - max) over one row: everything softmax and log-sum-exp need */
static void row_softmax_statistics(const float *row, size_t length, size_t stride, float *max_out, float *sum_out);
/* writes p = exp(x - max) / sum for each element of the row */
static void row_write_probabilities(const float *row, size_t length, size_t stride, float max, float sum, float *probabilities_row, size_t probabilities_stride);
/* the soft-target loss for one row: -sum of target * (logit - max - log_sum_exp) */
static double row_soft_cross_entropy(const float *logits_row, size_t logits_stride, const float *targets_row, size_t targets_stride, size_t length, float max, float sum);

// odometer extraction - one computes the index other advances the index
static size_t index_to_offset(const size_t ndims, const size_t *strides, const size_t *idx);
static bool index_advance(const size_t ndims, const size_t *dims, size_t *idx);

// put a single one (1) of a datatype into a char buffer, make sure the char buffer is large enough to hold that one value
static void write_one(enum tensor_data_type dtype, unsigned char *out);

// writes the same element (given as raw bytes) into every position of t tensor
static void fill_with_bytes(struct tensor *t, const void *value_bytes, size_t element_size);

static void print_value_f32(float x);
static void print_value_f64(double x);
static void print_value_i64(int64_t x);
static void print_value_u8(uint8_t x);

// casting function helpers
static bool double_fits_u8(double value);
static bool double_fits_i64(double value);
static bool double_fits_f32(double value);

struct tensor *tensor_init(enum tensor_data_type dtype, const size_t ndims, const size_t *dims) {
	CHECK_OR_RETURN_NULL(dtype == DATA_TYPE_FLOAT32 || dtype == DATA_TYPE_INT64 || dtype == DATA_TYPE_UINT8, TENSOR_ERR_DTYPE, "unkown data type provided %d", (int)dtype);
	CHECK_OR_RETURN_NULL(ndims > 1, TENSOR_ERR_ARGUMENT, "number of dimension should be greater than one, got %zu", ndims);
	CHECK_OR_RETURN_NULL(dims != NULL, TENSOR_ERR_ARGUMENT, "dimensions array set to NULL");

	struct storage *s = NULL;
	struct tensor *t = NULL;
	size_t total_elements = 0;

	enum tensor_status status = calculate_total_elements(ndims, dims, &total_elements);
	if (status != TENSOR_OK) {
		return NULL;
	}
	const size_t element_size = tensor_data_type_size(dtype);
	CHECK_OR_RETURN_NULL(total_elements <= SIZE_MAX / element_size, TENSOR_ERR_OVERFLOW, "%zu elements of %zu bytes overflow size_t", total_elements, element_size);

	s = storage_init(total_elements * tensor_data_type_size(dtype));
	if (s == NULL) {
		goto cleanup;
	}

	t = (struct tensor *)calloc(1, sizeof(struct tensor));
	CHECK_OR_GOTO(t != NULL, cleanup, TENSOR_ERR_ALLOC, "cannot allocate memory for a new tensor");

	t->dtype = dtype;
	t->n_elements = total_elements;
	t->st = s;
	t->ndims = ndims;
	memcpy(t->dims, dims, sizeof(size_t) * ndims);
	calculate_strides(ndims, dims, t->strides);
	t->data_ptr = s->block_ptr;
	t->flags = FLAG_TENSOR_CONTIGUOUS;
	return t;

cleanup:
	free(t);
	storage_release(s);
	return NULL;
}

size_t tensor_ndims(const struct tensor *t) {
	CHECK_OR_RETURN_VALUE(t != NULL, TENSOR_ERR_ARGUMENT, 0, "tensor is set to NULL");
	return t->ndims;
}

enum tensor_data_type tensor_dtype(const struct tensor *t) {
	CHECK_OR_RETURN_VALUE(t != NULL, TENSOR_ERR_ARGUMENT, 0, "tensor is set to NULL");
	return t->dtype;
}

size_t tensor_nelements(const struct tensor *t) {
	CHECK_OR_RETURN_VALUE(t != NULL, TENSOR_ERR_ARGUMENT, 0, "tensor is set to NULL");
	return t->n_elements;
}

const size_t *tensor_dims(const struct tensor *t) {
	CHECK_OR_RETURN_VALUE(t != NULL, TENSOR_ERR_ARGUMENT, 0, "tensor is set to NULL");
	return (const size_t *)t->dims;
}

const size_t *tensor_strides(const struct tensor *t) {
	CHECK_OR_RETURN_VALUE(t != NULL, TENSOR_ERR_ARGUMENT, 0, "tensor is set to NULL");
	return (const size_t *)t->strides;
}

enum tensor_status tensor_info(const struct tensor *t, struct tensor_info *out) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "tensor is set to NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "tensor info output is set to NULL");

	out->data_ptr = (const void *)t->data_ptr;
	out->dtype = t->dtype;
	out->ndims = t->ndims;
	out->n_elements = t->n_elements;
	out->is_contiguous = t->flags & FLAG_TENSOR_CONTIGUOUS;
	out->is_view = t->flags & FLAG_TENSOR_VIEW;
	memcpy(out->dims, t->dims, sizeof(size_t) * t->ndims);
	memcpy(out->strides, t->strides, sizeof(size_t) * t->ndims);
	return TENSOR_OK;
}

void tensor_info_print(const struct tensor_info *info) {
	CHECK_OR_RETURN(info != NULL, TENSOR_ERR_ARGUMENT, "input tensor info set to NULL");

	const char *dtype_str = tensor_dtype_to_char(info->dtype);

	size_t safe_ndims = info->ndims <= MAX_DIMS ? info->ndims : MAX_DIMS;

	printf("tensor_info {\n");
	if (info->data_ptr != NULL) {
		printf("  data_ptr      : %p\n", info->data_ptr);
	} else {
		printf("  data_ptr      : NULL\n");
	}
	printf("  dtype         : %s (%d)\n", dtype_str, (int)info->dtype);
	printf("  n_elements    : %zu\n", info->n_elements);
	printf("  ndims         : %zu\n", info->ndims);

	printf("  dims          : [");
	for (size_t i = 0; i < safe_ndims; i++) {
		printf("%s%zu", i > 0 ? ", " : "", info->dims[i]);
	}
	printf("%s]\n", info->ndims > MAX_DIMS ? ", ..." : "");

	printf("  strides       : [");
	for (size_t i = 0; i < safe_ndims; i++) {
		printf("%s%zu", i > 0 ? ", " : "", info->strides[i]);
	}
	printf("%s]\n", info->ndims > MAX_DIMS ? ", ..." : "");

	printf("  is_contiguous : %s\n", info->is_contiguous ? "true" : "false");
	printf("  is_view       : %s\n", info->is_view ? "true" : "false");
	printf("}\n");
}

struct tensor *tensor_init_bias(enum tensor_data_type dtype, size_t n_outputs) {
	CHECK_OR_RETURN_NULL(n_outputs > 0, TENSOR_ERR_ARGUMENT, "number of elements in the tensor set to zero");
	CHECK_OR_RETURN_NULL(tensor_data_type_is_floating(dtype), TENSOR_ERR_DTYPE, "bias must have a floating type, got %d", (int)dtype);
	size_t dims[2] = {1, n_outputs};
	return tensor_init_zero(dtype, 2, dims);
}

struct tensor *tensor_init_fill_f32(const size_t ndims, const size_t *dims, float value) {
	struct tensor *t = tensor_init(DATA_TYPE_FLOAT32, ndims, dims);
	if (t == NULL) {
		return NULL;
	}
	float *data_ptr = tensor_f32(t);
	for (size_t i = 0; i < t->n_elements; i++)
		data_ptr[i] = value;
	return t;
}

struct tensor *tensor_init_fill_i64(const size_t ndims, const size_t *dims, int64_t value) {
	struct tensor *t = tensor_init(DATA_TYPE_INT64, ndims, dims);
	if (t == NULL) {
		return NULL;
	}
	int64_t *data_ptr = tensor_i64(t);
	for (size_t i = 0; i < t->n_elements; i++)
		data_ptr[i] = value;
	return t;
}

struct tensor *tensor_init_fill_u8(const size_t ndims, const size_t *dims, uint8_t value) {
	struct tensor *t = tensor_init(DATA_TYPE_UINT8, ndims, dims);
	if (t == NULL) {
		return NULL;
	}
	uint8_t *data_ptr = tensor_u8(t);
	for (size_t i = 0; i < t->n_elements; i++)
		data_ptr[i] = value;
	return t;
}

enum tensor_status tensor_fill_zero_in_place(struct tensor *t) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "tensor is set to NULL");
	for (size_t j = t->ndims; j-- > 0;) {
		CHECK_OR_RETURN_STATUS(t->strides[j] != 0, TENSOR_ERR_LAYOUT, "input tensor is an expanded view, cannot write to an expanded tensor");
	}

	const unsigned char zero[sizeof(int64_t)] = {0};
	fill_with_bytes(t, zero, tensor_data_type_size(t->dtype));
	return TENSOR_OK;
}

enum tensor_status tensor_fill_one_in_place(struct tensor *t) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "tensor is set to NULL");
	for (size_t j = t->ndims; j-- > 0;) {
		CHECK_OR_RETURN_STATUS(t->strides[j] != 0, TENSOR_ERR_LAYOUT, "input tensor is an expanded view, cannot write to an expanded tensor");
	}

	unsigned char one[sizeof(int64_t)];
	write_one(t->dtype, one);
	fill_with_bytes(t, one, tensor_data_type_size(t->dtype));
	return TENSOR_OK;
}

struct tensor *tensor_init_zero(enum tensor_data_type dtype, const size_t ndims, const size_t *dims) {
	CHECK_OR_RETURN_NULL(dtype == DATA_TYPE_FLOAT32 || dtype == DATA_TYPE_INT64, TENSOR_ERR_DTYPE, "unkown data type provided %d", (int)dtype);
	switch (dtype) {
	case DATA_TYPE_FLOAT32:
		return tensor_init_fill_f32(ndims, dims, 0.0f);
	case DATA_TYPE_INT64:
		return tensor_init_fill_i64(ndims, dims, 0);
	case DATA_TYPE_UINT8:
		return tensor_init_fill_u8(ndims, dims, 0);
	}
	return NULL;
}

struct tensor *tensor_init_one(enum tensor_data_type dtype, const size_t ndims, const size_t *dims) {
	CHECK_OR_RETURN_NULL(dtype == DATA_TYPE_FLOAT32 || dtype == DATA_TYPE_INT64, TENSOR_ERR_DTYPE, "unkown data type provided %d", (int)dtype);
	switch (dtype) {
	case DATA_TYPE_FLOAT32:
		return tensor_init_fill_f32(ndims, dims, 1.0f);
	case DATA_TYPE_INT64:
		return tensor_init_fill_i64(ndims, dims, 1);
	case DATA_TYPE_UINT8:
		return tensor_init_fill_u8(ndims, dims, 1);
	}
	return NULL;
}

struct tensor *tensor_init_eye(enum tensor_data_type dtype, const size_t ndims, const size_t *dims) {
	CHECK_OR_RETURN_NULL(dtype == DATA_TYPE_FLOAT32 || dtype == DATA_TYPE_INT64 || dtype == DATA_TYPE_UINT8, TENSOR_ERR_DTYPE, "unkown data type provided %d", (int)dtype);
	CHECK_OR_RETURN_NULL(dims != NULL, TENSOR_ERR_ARGUMENT, "dimension array set to NULL");
	CHECK_OR_RETURN_NULL(ndims == 2, TENSOR_ERR_ARGUMENT, "only 2 dimensional tensors are permitted for allocation using eye, given %zu", ndims);
	CHECK_OR_RETURN_NULL(dims[ndims - 1] == dims[ndims - 2], TENSOR_ERR_SHAPE, "last two dimensions of the tensors must be equal for eye, got %zu as last dimension and %zu as second to last dimension", dims[ndims - 1], dims[ndims - 2]);
	struct tensor *t = tensor_init_zero(dtype, ndims, dims);
	if (t == NULL) {
		return NULL;
	}
	unsigned char one[sizeof(int64_t)]; // to write a single value of the data type
	const size_t element_size = tensor_data_type_size(dtype);
	write_one(dtype, one); // puts 1.0f or 1 into `one`

	const size_t diagonal_stride = t->strides[0] + t->strides[1];
	for (size_t i = 0; i < t->dims[0]; i++) {
		memcpy((char *)t->data_ptr + i * diagonal_stride * element_size, one, element_size);
	}
	return t;
}

struct tensor *tensor_init_rand_uniform_f32(struct rand_state *rs, size_t ndims, const size_t *dims, float range_start, float range_end) {
	CHECK_OR_RETURN_NULL(rs != NULL, TENSOR_ERR_ARGUMENT, "requires a random number generator");
	CHECK_OR_RETURN_NULL(range_start != range_end, TENSOR_ERR_ARGUMENT, "range start and range end set to the same number");
	CHECK_OR_RETURN_NULL(range_start < range_end, TENSOR_ERR_ARGUMENT, "range start must be less than range end");
	struct tensor *t = tensor_init(DATA_TYPE_FLOAT32, ndims, dims);
	if (t == NULL) {
		return NULL;
	}
	float *data_ptr = tensor_f32(t);
	rng_linear_block_fill_uniform_f32(rs, data_ptr, t->n_elements, range_start, range_end);
	return t;
}

struct tensor *tensor_init_rand_normal_f32(struct rand_state *rs, size_t ndims, const size_t *dims, float mean, float stddev) {
	CHECK_OR_RETURN_NULL(rs != NULL, TENSOR_ERR_ARGUMENT, "requires a random number generator");
	CHECK_OR_RETURN_NULL(stddev > 0, TENSOR_ERR_ARGUMENT, "standard deviation should be great than zero");
	struct tensor *t = tensor_init(DATA_TYPE_FLOAT32, ndims, dims);
	if (!t)
		return NULL;
	float *data_ptr = tensor_f32(t);
	rng_linear_block_fill_normal_f32(rs, data_ptr, t->n_elements, mean, stddev);
	return t;
}

struct tensor *tensor_init_rand_kaiming_uniform_f32(struct rand_state *rs, size_t ndims, const size_t *dims) {
	size_t fan_in, fan_out;
	if (calculate_fans(ndims, dims, &fan_in, &fan_out) != TENSOR_OK) {
		return NULL;
	}
	float limit = (float)sqrt(6.0 / (double)fan_in);
	return tensor_init_rand_uniform_f32(rs, ndims, dims, -limit, limit);
}

struct tensor *tensor_init_rand_kaiming_normal_f32(struct rand_state *rs, size_t ndims, const size_t *dims) {
	size_t fan_in, fan_out;
	if (calculate_fans(ndims, dims, &fan_in, &fan_out) != TENSOR_OK) {
		return NULL;
	}
	float stddev = (float)sqrt(2.0 / (double)fan_in);
	return tensor_init_rand_normal_f32(rs, ndims, dims, 0.0f, stddev);
}

struct tensor *tensor_init_rand_glorot_uniform_f32(struct rand_state *rs, size_t ndims, const size_t *dims) {
	size_t fan_in, fan_out;
	if (calculate_fans(ndims, dims, &fan_in, &fan_out) != TENSOR_OK) {
		return NULL;
	}
	double fan_sum = (double)fan_in + (double)fan_out;
	float limit = (float)sqrt(6.0 / fan_sum);
	return tensor_init_rand_uniform_f32(rs, ndims, dims, -limit, limit);
}

struct tensor *tensor_init_rand_glorot_normal_f32(struct rand_state *rs, size_t ndims, const size_t *dims) {
	size_t fan_in, fan_out;
	if (calculate_fans(ndims, dims, &fan_in, &fan_out) != TENSOR_OK) {
		return NULL;
	}
	double fan_sum = (double)fan_in + (double)fan_out;
	float stddev = (float)sqrt(2.0 / fan_sum);
	return tensor_init_rand_normal_f32(rs, ndims, dims, 0.0f, stddev);
}

struct tensor *tensor_init_from_f32_array(size_t ndims, const size_t *dims, size_t arr_len, const float *arr) {
	CHECK_OR_RETURN_NULL(ndims >= 2, TENSOR_ERR_ARGUMENT, "number of dimensions must be greater than or equal to 2, got %zu", ndims);
	CHECK_OR_RETURN_NULL(dims != NULL, TENSOR_ERR_ARGUMENT, "dimensions array set to NULL");
	CHECK_OR_RETURN_NULL(arr_len > 0, TENSOR_ERR_ARGUMENT, "number of elements in the array must be greater than zero, got %zu", arr_len);
	CHECK_OR_RETURN_NULL(arr != NULL, TENSOR_ERR_ARGUMENT, "array with the tensor values is set to NULL");

	size_t n_elements = 0;
	enum tensor_status s = calculate_total_elements(ndims, dims, &n_elements);
	if (s != TENSOR_OK) {
		return NULL;
	}
	CHECK_OR_RETURN_NULL(n_elements == arr_len, TENSOR_ERR_ARGUMENT, "number of elements in the resulting tensor for the given dimensions doesn't match the number of elements on the array, array: %zu, dimension elements: %zu", arr_len, n_elements);

	struct tensor *t = tensor_init(DATA_TYPE_FLOAT32, ndims, dims);
	if (t == NULL) {
		return NULL;
	}

	memcpy(t->data_ptr, arr, sizeof(float) * arr_len);

	return t;
}

struct tensor *tensor_init_from_i64_array(size_t ndims, const size_t *dims, size_t arr_len, const int64_t *arr) {
	CHECK_OR_RETURN_NULL(ndims >= 2, TENSOR_ERR_ARGUMENT, "number of dimensions must be greater than or equal to 2, got %zu", ndims);
	CHECK_OR_RETURN_NULL(dims != NULL, TENSOR_ERR_ARGUMENT, "dimensions array set to NULL");
	CHECK_OR_RETURN_NULL(arr_len > 0, TENSOR_ERR_ARGUMENT, "number of elements in the array must be greater than zero, got %zu", arr_len);
	CHECK_OR_RETURN_NULL(arr != NULL, TENSOR_ERR_ARGUMENT, "array with the tensor values is set to NULL");

	size_t n_elements = 0;
	enum tensor_status s = calculate_total_elements(ndims, dims, &n_elements);
	if (s != TENSOR_OK) {
		return NULL;
	}
	CHECK_OR_RETURN_NULL(n_elements == arr_len, TENSOR_ERR_ARGUMENT, "number of elements in the resulting tensor for the given dimensions doesn't match the number of elements on the array, array: %zu, dimension elements: %zu", arr_len, n_elements);

	struct tensor *t = tensor_init(DATA_TYPE_INT64, ndims, dims);
	if (t == NULL) {
		return NULL;
	}

	memcpy(t->data_ptr, arr, sizeof(int64_t) * arr_len);

	return t;
}

struct tensor *tensor_init_from_u8_array(size_t ndims, const size_t *dims, size_t arr_len, const uint8_t *arr) {
	CHECK_OR_RETURN_NULL(ndims >= 2, TENSOR_ERR_ARGUMENT, "number of dimensions must be greater than or equal to 2, got %zu", ndims);
	CHECK_OR_RETURN_NULL(dims != NULL, TENSOR_ERR_ARGUMENT, "dimensions array set to NULL");
	CHECK_OR_RETURN_NULL(arr_len > 0, TENSOR_ERR_ARGUMENT, "number of elements in the array must be greater than zero, got %zu", arr_len);
	CHECK_OR_RETURN_NULL(arr != NULL, TENSOR_ERR_ARGUMENT, "array with the tensor values is set to NULL");

	size_t n_elements = 0;
	enum tensor_status s = calculate_total_elements(ndims, dims, &n_elements);
	if (s != TENSOR_OK) {
		return NULL;
	}
	CHECK_OR_RETURN_NULL(n_elements == arr_len, TENSOR_ERR_ARGUMENT, "number of elements in the resulting tensor for the given dimensions doesn't match the number of elements on the array, array: %zu, dimension elements: %zu", arr_len, n_elements);

	struct tensor *t = tensor_init(DATA_TYPE_UINT8, ndims, dims);
	if (t == NULL) {
		return NULL;
	}

	memcpy(t->data_ptr, arr, sizeof(uint8_t) * arr_len);

	return t;
}

struct tensor *tensor_init_range_i64(int64_t start, int64_t end, int64_t step) {
	CHECK_OR_RETURN_NULL(step != 0, TENSOR_ERR_ARGUMENT, "input step cannot be equal to zero");
	size_t n_elements = 0;
	if (step > 0) {
		CHECK_OR_RETURN_NULL(start < end, TENSOR_ERR_ARGUMENT, "for a positive step start must be less than end, given, start: %lld end: %lld, step: %lld", (long long)start, (long long)end, (long long)step);
		uint64_t distance = (uint64_t)end - (uint64_t)start;
		uint64_t step_size = (uint64_t)step;
		n_elements = distance / step_size + (distance % step_size != 0 ? 1 : 0);
	} else {
		CHECK_OR_RETURN_NULL(end < start, TENSOR_ERR_ARGUMENT, "for a negative step start must be greater than end, given, start: %lld end: %lld, step: %lld", (long long)start, (long long)end, (long long)step);
		uint64_t distance = (uint64_t)start - (uint64_t)end;
		uint64_t step_size = ((uint64_t)0 - (uint64_t)step);
		n_elements = distance / step_size + (distance % step_size != 0 ? 1 : 0);
	}

	size_t ndims = 2;
	size_t dims[2] = {1, n_elements};

	struct tensor *t = tensor_init(DATA_TYPE_INT64, ndims, dims);
	if (t == NULL) {
		return NULL;
	}

	int64_t *data_ptr = tensor_i64(t);
	for (int64_t i = 0; i < (int64_t)n_elements; i++) {
		data_ptr[i] = (int64_t)((uint64_t)start + (uint64_t)i * (uint64_t)step);
	}

	return t;
}

// returns a random permutation of integers from 0 to n - 1
struct tensor *tensor_init_randperm_i64(struct rand_state *rs, size_t n) {
	CHECK_OR_RETURN_NULL(rs != NULL, TENSOR_ERR_ARGUMENT, "requires a random number generator");
	CHECK_OR_RETURN_NULL(n > 0, TENSOR_ERR_ARGUMENT, "input n must be greater than zero");
	CHECK_OR_RETURN_NULL(n <= INT64_MAX, TENSOR_ERR_OVERFLOW, "input n must be less than %lld", (long long)INT64_MAX);

	struct tensor *t = tensor_init_range_i64(0, n, 1);
	if (t == NULL) {
		return NULL;
	}
	int64_t *data_ptr = tensor_i64(t);
	rng_shuffle_i64_array(rs, data_ptr, n);
	return t;
}

enum tensor_status tensor_fill_in_place_f32(struct tensor *t, float value) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "input tensor set to NULL");
	CHECK_OR_RETURN_STATUS(t->dtype == DATA_TYPE_FLOAT32, TENSOR_ERR_DTYPE, "tensor dtype mismatch cannot perform the operation, required, %d dtype got, %d", DATA_TYPE_FLOAT32, (int)t->dtype);
	for (size_t j = t->ndims; j-- > 0;) {
		CHECK_OR_RETURN_STATUS(t->strides[j] != 0, TENSOR_ERR_LAYOUT, "input tensor is an expanded view, cannot write to an expanded tensor");
	}
	size_t idx[MAX_DIMS] = {0};
	float *data_ptr = tensor_f32(t);
	for (size_t i = 0; i < t->n_elements; i++) {
		size_t tmp = 0;
		for (size_t j = t->ndims; j-- > 0;) {
			tmp += t->strides[j] * idx[j];
		}
		data_ptr[tmp] = value;
		idx[t->ndims - 1]++;
		for (size_t j = t->ndims; j-- > 1;) {
			if (t->dims[j] == idx[j]) {
				idx[j] = 0;
				idx[j - 1]++;
			} else {
				break;
			}
		}
	}
	return TENSOR_OK;
}

enum tensor_status tensor_fill_in_place_i64(struct tensor *t, int64_t value) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "input tensor set to NULL");
	CHECK_OR_RETURN_STATUS(t->dtype == DATA_TYPE_INT64, TENSOR_ERR_DTYPE, "tensor dtype mismatch cannot perform the operation, required, %d dtype got, %d", (int)DATA_TYPE_INT64, (int)t->dtype);
	for (size_t j = t->ndims; j-- > 0;) {
		CHECK_OR_RETURN_STATUS(t->strides[j] != 0, TENSOR_ERR_LAYOUT, "input tensor is an expanded view, cannot write to an expanded tensor");
	}
	size_t idx[MAX_DIMS] = {0};
	int64_t *data_ptr = tensor_i64(t);
	for (size_t i = 0; i < t->n_elements; i++) {
		size_t tmp = 0;
		for (size_t j = t->ndims; j-- > 0;) {
			tmp += t->strides[j] * idx[j];
		}
		data_ptr[tmp] = value;
		idx[t->ndims - 1]++;
		for (size_t j = t->ndims; j-- > 1;) {
			if (t->dims[j] == idx[j]) {
				idx[j] = 0;
				idx[j - 1]++;
			} else {
				break;
			}
		}
	}
	return TENSOR_OK;
}

enum tensor_status tensor_fill_in_place_u8(struct tensor *t, uint8_t value) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "input tensor set to NULL");
	CHECK_OR_RETURN_STATUS(t->dtype == DATA_TYPE_UINT8, TENSOR_ERR_DTYPE, "tensor dtype mismatch cannot perform the operation, required, %d dtype got, %d", (int)DATA_TYPE_UINT8, (int)t->dtype);
	for (size_t j = t->ndims; j-- > 0;) {
		CHECK_OR_RETURN_STATUS(t->strides[j] != 0, TENSOR_ERR_LAYOUT, "input tensor is an expanded view, cannot write to an expanded tensor");
	}
	size_t idx[MAX_DIMS] = {0};
	uint8_t *data_ptr = tensor_u8(t);
	for (size_t i = 0; i < t->n_elements; i++) {
		size_t tmp = 0;
		for (size_t j = t->ndims; j-- > 0;) {
			tmp += t->strides[j] * idx[j];
		}
		data_ptr[tmp] = value;
		idx[t->ndims - 1]++;
		for (size_t j = t->ndims; j-- > 1;) {
			if (t->dims[j] == idx[j]) {
				idx[j] = 0;
				idx[j - 1]++;
			} else {
				break;
			}
		}
	}
	return TENSOR_OK;
}

struct tensor *tensor_clone(const struct tensor *src) {
	CHECK_OR_RETURN_NULL(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor required");
	struct tensor *t = tensor_init(src->dtype, src->ndims, src->dims);
	if (t == NULL) {
		return NULL;
	}
	size_t src_idx = 0;
	size_t counter[MAX_DIMS] = {0};

	switch (src->dtype) {
	case DATA_TYPE_FLOAT32: {
		float *t_data_ptr = tensor_f32(t);
		float *src_data_ptr = tensor_f32(src);
		for (size_t i = 0; i < src->n_elements; i++) {
			t_data_ptr[i] = src_data_ptr[src_idx];

			counter[src->ndims - 1]++;
			for (size_t j = src->ndims - 1; j > 0; j--) {
				if (counter[j] == src->dims[j]) {
					counter[j] = 0;
					counter[j - 1]++;
				} else {
					break;
				}
			}

			size_t src_offset = 0;
			for (size_t j = src->ndims; j > 0; j--) {
				src_offset += src->strides[j - 1] * counter[j - 1];
			}
			src_idx = src_offset;
		}
	}; break;
	case DATA_TYPE_INT64: {
		int64_t *t_data_ptr = tensor_i64(t);
		int64_t *src_data_ptr = tensor_i64(src);
		for (size_t i = 0; i < src->n_elements; i++) {
			t_data_ptr[i] = src_data_ptr[src_idx];

			counter[src->ndims - 1]++;
			for (size_t j = src->ndims - 1; j > 0; j--) {
				if (counter[j] == src->dims[j]) {
					counter[j] = 0;
					counter[j - 1]++;
				} else {
					break;
				}
			}

			size_t src_offset = 0;
			for (size_t j = src->ndims; j > 0; j--) {
				src_offset += src->strides[j - 1] * counter[j - 1];
			}
			src_idx = src_offset;
		}
	}; break;
	case DATA_TYPE_UINT8: {
		uint8_t *t_data_ptr = tensor_u8(t);
		uint8_t *src_data_ptr = tensor_u8(src);
		for (size_t i = 0; i < src->n_elements; i++) {
			t_data_ptr[i] = src_data_ptr[src_idx];

			counter[src->ndims - 1]++;
			for (size_t j = src->ndims - 1; j > 0; j--) {
				if (counter[j] == src->dims[j]) {
					counter[j] = 0;
					counter[j - 1]++;
				} else {
					break;
				}
			}

			size_t src_offset = 0;
			for (size_t j = src->ndims; j > 0; j--) {
				src_offset += src->strides[j - 1] * counter[j - 1];
			}
			src_idx = src_offset;
		}
	}; break;
	}
	return t;
}

struct tensor *tensor_copy(const struct tensor *src) {
	CHECK_OR_RETURN_NULL(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor required");
	struct tensor *t = (struct tensor *)calloc(1, sizeof(struct tensor));
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ALLOC, "cannot copy the tensor, new tensor allocation failed, cannot allocate %zu bytes", sizeof(struct tensor));
	struct storage *s = storage_retain(src->st);
	memcpy(t, src, sizeof(struct tensor));
	t->st = s;
	return t;
}

enum tensor_status tensor_copy_to(const struct tensor *src, struct tensor *dst) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor required");
	CHECK_OR_RETURN_STATUS(dst != NULL, TENSOR_ERR_ARGUMENT, "destination tensor required");
	CHECK_OR_RETURN_STATUS(dst->dtype == src->dtype, TENSOR_ERR_DTYPE, "source tensor and the destination tensor have different datatypes, operation cannot be performed");
	CHECK_OR_RETURN_STATUS(src->ndims == dst->ndims, TENSOR_ERR_SHAPE, "source and destination have different number of dimensions, source: %zu, destination: %zu", src->ndims, dst->ndims);
	for (size_t i = src->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(src->dims[i] == dst->dims[i], TENSOR_ERR_SHAPE, "source and destination have different values for %zu dimension, source dim: %zu, destination dim: %zu", i + 1, src->dims[i], dst->dims[i]);
	}
	for (size_t i = 0; i < dst->ndims; i++) {
		CHECK_OR_RETURN_STATUS(dst->strides[i] != 0, TENSOR_ERR_LAYOUT, "destination tensor is an expanded view, cannot write to a view");
	}
	size_t counter[MAX_DIMS] = {0}; // src and dst have the same dimensions
	size_t src_offset = 0;
	size_t dst_offset = 0;

	switch (src->dtype) {
	case DATA_TYPE_FLOAT32: {
		float *src_data_ptr = tensor_f32(src);
		float *dst_data_ptr = tensor_f32(dst);
		for (size_t i = 0; i < src->n_elements; i++) {
			dst_data_ptr[dst_offset] = src_data_ptr[src_offset];

			counter[src->ndims - 1]++;
			for (size_t j = src->ndims - 1; j > 0; j--) {
				if (counter[j] == src->dims[j]) {
					counter[j] = 0;
					counter[j - 1]++;
				} else {
					break;
				}
			}

			src_offset = 0;
			dst_offset = 0;
			for (size_t j = src->ndims; j > 0; j--) {
				src_offset += src->strides[j - 1] * counter[j - 1];
				dst_offset += dst->strides[j - 1] * counter[j - 1];
			}
		}
	}; break;
	case DATA_TYPE_INT64: {
		int64_t *src_data_ptr = tensor_i64(src);
		int64_t *dst_data_ptr = tensor_i64(dst);
		for (size_t i = 0; i < src->n_elements; i++) {
			dst_data_ptr[dst_offset] = src_data_ptr[src_offset];

			counter[src->ndims - 1]++;
			for (size_t j = src->ndims - 1; j > 0; j--) {
				if (counter[j] == src->dims[j]) {
					counter[j] = 0;
					counter[j - 1]++;
				} else {
					break;
				}
			}

			src_offset = 0;
			dst_offset = 0;
			for (size_t j = src->ndims; j > 0; j--) {
				src_offset += src->strides[j - 1] * counter[j - 1];
				dst_offset += dst->strides[j - 1] * counter[j - 1];
			}
		}
	}; break;
	case DATA_TYPE_UINT8: {
		uint8_t *src_data_ptr = tensor_u8(src);
		uint8_t *dst_data_ptr = tensor_u8(dst);
		for (size_t i = 0; i < src->n_elements; i++) {
			dst_data_ptr[dst_offset] = src_data_ptr[src_offset];

			counter[src->ndims - 1]++;
			for (size_t j = src->ndims - 1; j > 0; j--) {
				if (counter[j] == src->dims[j]) {
					counter[j] = 0;
					counter[j - 1]++;
				} else {
					break;
				}
			}

			src_offset = 0;
			dst_offset = 0;
			for (size_t j = src->ndims; j > 0; j--) {
				src_offset += src->strides[j - 1] * counter[j - 1];
				dst_offset += dst->strides[j - 1] * counter[j - 1];
			}
		}
	}; break;
	}
	return TENSOR_OK;
}

struct tensor *tensor_wrap(enum tensor_data_type dtype, void *block, size_t size_in_bytes, size_t ndims, const size_t *dims, const size_t *strides) {
	CHECK_OR_RETURN_NULL(dtype == DATA_TYPE_FLOAT32 || dtype == DATA_TYPE_INT64 || dtype == DATA_TYPE_UINT8, TENSOR_ERR_ARGUMENT, "unkown data type provided %d", (int)dtype);
	size_t total_elements = 0;
	if (calculate_total_elements(ndims, dims, &total_elements) != TENSOR_OK) {
		return NULL;
	}

	size_t dtype_element_size = tensor_data_type_size(dtype);
	CHECK_OR_RETURN_NULL(total_elements <= SIZE_MAX / dtype_element_size, TENSOR_ERR_ARGUMENT, "total number of element count exceed the overflow threshold of permitted number of total elements with the data type provided");

	CHECK_OR_RETURN_NULL(dtype_element_size * total_elements <= size_in_bytes, TENSOR_ERR_ARGUMENT, "total size required to allocate the tensor must be greater than the size of the block being wrapped, block size %zu, total size requirement for the tensor %zu", size_in_bytes, total_elements * dtype_element_size);

	if (strides != NULL) {
		size_t max_offset = 0;
		for (size_t i = 0; i < ndims; i++) {
			size_t span = dims[i] - 1;
			CHECK_OR_RETURN_NULL(span == 0 || strides[i] <= (SIZE_MAX - max_offset) / span, TENSOR_ERR_OVERFLOW, "stride offset overflows size_t");
			max_offset += span * strides[i];
		}
		CHECK_OR_RETURN_NULL(max_offset < (size_in_bytes / dtype_element_size), TENSOR_ERR_LAYOUT, "strided view exceeds wrapped buffer bounds (%zu >= %zu)", max_offset, total_elements);
	}

	struct storage *s = storage_wrap(block, size_in_bytes);
	if (s == NULL) {
		return NULL;
	}

	struct tensor *t = (struct tensor *)calloc(1, sizeof(struct tensor));
	if (t == NULL) {
		storage_release(s);
		SET_ERROR_AND_RETURN_VALUE(TENSOR_ERR_ALLOC, NULL, "cannot wrap the tensor, new tensor allocation failed, cannot allocate %zu bytes", sizeof(struct tensor));
	}

	t->st = s;
	t->ndims = ndims;
	t->data_ptr = s->block_ptr;
	t->n_elements = total_elements;
	t->dtype = dtype;
	memcpy(t->dims, dims, sizeof(size_t) * ndims);
	if (!strides) {
		calculate_strides(ndims, dims, t->strides);
	} else {
		memcpy(t->strides, strides, sizeof(size_t) * ndims);
	}
	bool is_contiguous = is_tensor_contiguous(t->ndims, t->dims, t->strides);
	t->flags = FLAG_TENSOR_VIEW | (is_contiguous ? FLAG_TENSOR_CONTIGUOUS : 0);
	return t;
}

void tensor_free(struct tensor *t) {
	if (t == NULL) {
		return;
	}
	if (t->st) {
		storage_release(t->st);
	}
	t->st = NULL;
	free(t);
}

static enum tensor_status calculate_strides(const size_t ndims, const size_t *dims, size_t *strides_out) {
	CHECK_OR_RETURN_STATUS(ndims > 0, TENSOR_ERR_ARGUMENT, "number of dimensions set to zero, got %zu", ndims);
	CHECK_OR_RETURN_STATUS(dims != NULL, TENSOR_ERR_ARGUMENT, "dimensions set to NULL");
	INTERNAL_ASSERT(strides_out != NULL, "strides output array set to NULL");
	size_t dim_stride = 1;
	for (size_t i = ndims; i-- > 0;) {
		strides_out[i] = dim_stride;
		dim_stride *= dims[i];
	}
	return TENSOR_OK;
}

static enum tensor_status calculate_total_elements(const size_t ndims, const size_t *dims, size_t *n_elements) {
	CHECK_OR_RETURN_STATUS(ndims >= 2 && ndims <= MAX_DIMS, TENSOR_ERR_ARGUMENT, "number of dimensions should be greater than or equal to 2 and less than or equal to 8");
	CHECK_OR_RETURN_STATUS(dims != NULL, TENSOR_ERR_ARGUMENT, "dimensions array set to NULL");
	size_t total = 1;
	for (size_t i = ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(dims[i] != 0, TENSOR_ERR_ARGUMENT, "tensor dimension %zu set to zero", i);
		CHECK_OR_RETURN_STATUS(total <= SIZE_MAX / dims[i], TENSOR_ERR_OVERFLOW, "total number of elements exceed the maximum number of permitted elements");
		total *= dims[i];
	}
	*n_elements = total;
	return TENSOR_OK;
}

static void unroll_flat_index(const size_t index, const size_t ndims, const size_t *dims, size_t *out_index) {
	INTERNAL_ASSERT(ndims >= 2 && ndims <= MAX_DIMS, "number of dimensions should be greater than or equal to 2 and less than or equal to 8");
	INTERNAL_ASSERT(dims != NULL, "dimensions set to NULL");
	INTERNAL_ASSERT(out_index != NULL, "index output array is set to NULL");
	for (size_t i = ndims; i-- > 0;) {
		INTERNAL_ASSERT(dims[i] > 0, "zero dimension detected in the list of dimensions");
	}
	size_t remaining = index;
	for (size_t i = ndims; i-- > 0;) {
		out_index[i] = remaining % dims[i];
		remaining = remaining / dims[i];
	}
	INTERNAL_ASSERT(remaining == 0, "index given is out of bounds, returned with %zu remaining", remaining);
}

/* use only to initialize weights not bias */
static enum tensor_status calculate_fans(const size_t ndims, const size_t *dims, size_t *fan_in, size_t *fan_out) {
	CHECK_OR_RETURN_STATUS(dims != NULL, TENSOR_ERR_ARGUMENT, "dimensions set to NULL");
	CHECK_OR_RETURN_STATUS(ndims >= 2, TENSOR_ERR_ARGUMENT, "need at least 2 dims, (1-D tensors are usually biases, which start at zero)");
	INTERNAL_ASSERT(fan_in != NULL, "fan_in output set to NULL");
	INTERNAL_ASSERT(fan_out != NULL, "fan_out output set to NULL");

	for (size_t i = 0; i < ndims; i++) {
		CHECK_OR_RETURN_STATUS(dims[i] != 0, TENSOR_ERR_ARGUMENT, "dims[%zu] is zero", i);
	}

	size_t receptive_field = 1;
	for (size_t i = 2; i < ndims; i++) {
		CHECK_OR_RETURN_STATUS(receptive_field <= SIZE_MAX / dims[i], TENSOR_ERR_OVERFLOW, "receptive field size overflows");
		receptive_field *= dims[i];
	}

	CHECK_OR_RETURN_STATUS((dims[0] <= SIZE_MAX / receptive_field) && (dims[1] <= SIZE_MAX / receptive_field), TENSOR_ERR_OVERFLOW, "fan in and fan out overflows, with receptive field %zu for dimensions with dimension[0] %zu and dimension[1] %zu", receptive_field, dims[0], dims[1]);

	*fan_in = dims[0] * receptive_field;
	*fan_out = dims[1] * receptive_field;
	return TENSOR_OK;
}

#define COUNT_EQUAL_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *a_data_ = (const TYPE *)a->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *b_data_ = (const TYPE *)b->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		size_t count_ = 0;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			if (a_data_[index_to_offset(a->ndims, a->strides, idx_)] == b_data_[index_to_offset(b->ndims, b->strides, idx_)]) {                                                                                                                                                                                                                                                                                                                                                                                    \
				count_++;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
		} while (index_advance(a->ndims, a->dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
		*count_out = count_;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
	} while (0)

// counts how many positions in two same-shaped, same-typed tensors hold the same value
enum tensor_status tensor_count_equal(const struct tensor *a, const struct tensor *b, size_t *count_out) {
	CHECK_OR_RETURN_STATUS(a != NULL, TENSOR_ERR_ARGUMENT, "tensor 'a' set to NULL");
	CHECK_OR_RETURN_STATUS(b != NULL, TENSOR_ERR_ARGUMENT, "tensor 'b' set to NULL");
	CHECK_OR_RETURN_STATUS(count_out != NULL, TENSOR_ERR_ARGUMENT, "count output set to NULL");
	CHECK_OR_RETURN_STATUS(a->dtype == b->dtype, TENSOR_ERR_DTYPE, "tensors must have the same type, got %d and %d", (int)a->dtype, (int)b->dtype);
	CHECK_OR_RETURN_STATUS(a->ndims == b->ndims, TENSOR_ERR_SHAPE, "tensors have %zu and %zu dims", a->ndims, b->ndims);
	for (size_t i = 0; i < a->ndims; i++) {
		CHECK_OR_RETURN_STATUS(a->dims[i] == b->dims[i], TENSOR_ERR_SHAPE, "tensors differ at dimension %zu: %zu vs %zu", i, a->dims[i], b->dims[i]);
	}

	switch (a->dtype) {
	case DATA_TYPE_FLOAT32:
		COUNT_EQUAL_LOOP(float);
		break;
	case DATA_TYPE_INT64:
		COUNT_EQUAL_LOOP(int64_t);
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "count_equal does not support data type %d", (int)a->dtype);
	}
	return TENSOR_OK;
}

#undef COUNT_EQUAL_LOOP

// out[i, ...] = src[indices[i], ...]   along dimension "dim"
enum tensor_status tensor_index_select(const struct tensor *src, size_t dim, const struct tensor *indices, struct tensor *out) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(src->ndims > dim, TENSOR_ERR_ARGUMENT, "dimension input must be less than the number of dimensions in the source tensor expected at most: %zu, got: %zu", src->ndims, dim);
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(src->st != out->st, TENSOR_ERR_ARGUMENT, "source tensor and the output tensor must not share the same underlying storage");
	CHECK_OR_RETURN_STATUS(src->dtype == out->dtype, TENSOR_ERR_DTYPE, "source tensor and the output tensor must have the same datatype, source: %d, output: %d", (int)src->dtype, (int)out->dtype);
	CHECK_OR_RETURN_STATUS(src->ndims == out->ndims, TENSOR_ERR_SHAPE, "source tensor and the output tensor have different number of dimensions, output: %zu source: %zu", src->ndims, out->ndims);
	CHECK_OR_RETURN_STATUS(indices != NULL, TENSOR_ERR_ARGUMENT, "tensor with the indices set to NULL");
	CHECK_OR_RETURN_STATUS(indices->dtype == DATA_TYPE_INT64, TENSOR_ERR_DTYPE, "tensor with the indices must be of int64 type, got: %d", (int)indices->dtype);
	CHECK_OR_RETURN_STATUS(indices->ndims == 2, TENSOR_ERR_ARGUMENT, "tensor with the indices should be a 2d tensor");
	for (size_t i = 0; i < out->ndims; i++) {
		CHECK_OR_RETURN_STATUS(out->strides[i] != 0, TENSOR_ERR_LAYOUT, "output tensor is an expanded view, cannot write to a view");
	}
	size_t elements = 0;
	size_t indices_stride = 1;
	if (indices->dims[0] == 1) {
		CHECK_OR_RETURN_STATUS(out->dims[dim] == indices->dims[1], TENSOR_ERR_SHAPE, "the number of elements in the output's %zu dimension must match the length of the indices: %zu, output has: %zu elements", dim, indices->dims[1], out->dims[dim]);
		elements = indices->dims[1];
		indices_stride = indices->strides[1];
	} else if (indices->dims[1] == 1) {
		CHECK_OR_RETURN_STATUS(out->dims[dim] == indices->dims[0], TENSOR_ERR_SHAPE, "the number of elements in the output's %zu dimension must match the length of the indices: %zu, output has: %zu elements", dim, indices->dims[0], out->dims[dim]);
		elements = indices->dims[0];
		indices_stride = indices->strides[0];
	} else {
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_SHAPE, "indices tensor must be either a [N, 1] or [1, N] tensor where the N is the number of indices need selecting, got: [%zu, %zu]", indices->dims[0], indices->dims[1]);
	}
	size_t indices_idx[MAX_DIMS] = {0};
	int64_t *indices_data_ptr = tensor_i64(indices);
	do {
		size_t offset = index_to_offset(indices->ndims, indices->strides, indices_idx);
		CHECK_OR_RETURN_STATUS(indices_data_ptr[offset] >= 0 && (size_t)indices_data_ptr[offset] < src->dims[dim], TENSOR_ERR_ARGUMENT, "each index in the indices tensor must be less than the number of elements %zu in dimension %zu of the source tensor and greater than or equal to zero, index at %zu, is %lld", src->dims[dim], dim, offset, (long long)indices_data_ptr[offset]);
	} while (index_advance(indices->ndims, indices->dims, indices_idx));
	for (size_t i = 0; i < src->ndims; i++) {
		if (i == dim) {
			CHECK_OR_RETURN_STATUS(out->dims[dim] == elements, TENSOR_ERR_SHAPE, "output tensor must have the same amount of elements as the number of indices on the %zu dimension, out has: %zu and number of indices is: %zu", dim, out->dims[dim], elements);
		} else {
			CHECK_OR_RETURN_STATUS(out->dims[i] == src->dims[i], TENSOR_ERR_SHAPE, "output tensor must have the same amount of elements as the source tensor on the %zu dimension, out has: %zu and source has: %zu", i, out->dims[i], src->dims[i]);
		}
	}

	size_t elem_size = tensor_data_type_size(src->dtype);
	size_t out_idx[MAX_DIMS] = {0};
	size_t src_idx[MAX_DIMS] = {0};

	do {
		memcpy(src_idx, out_idx, sizeof(size_t) * src->ndims);
		size_t idx_offset = indices_stride * out_idx[dim];
		src_idx[dim] = (size_t)indices_data_ptr[idx_offset];
		size_t src_offset = index_to_offset(src->ndims, src->strides, src_idx);
		size_t out_offset = index_to_offset(out->ndims, out->strides, out_idx);
		memcpy(((unsigned char *)out->data_ptr + (out_offset * elem_size)), ((unsigned char *)src->data_ptr + (src_offset * elem_size)), elem_size);
	} while (index_advance(out->ndims, out->dims, out_idx));
	return TENSOR_OK;
}

/* ------------------------------------------------------------------------------------------------------------------------ */

enum tensor_status tensor_add(const struct tensor *a, const struct tensor *b, struct tensor *out) { return tensor_binary_op(a, b, out, TENSOR_BINARY_OP_ADD); }

enum tensor_status tensor_sub(const struct tensor *a, const struct tensor *b, struct tensor *out) { return tensor_binary_op(a, b, out, TENSOR_BINARY_OP_SUB); }

enum tensor_status tensor_mul(const struct tensor *a, const struct tensor *b, struct tensor *out) { return tensor_binary_op(a, b, out, TENSOR_BINARY_OP_MUL); }

enum tensor_status tensor_div(const struct tensor *a, const struct tensor *b, struct tensor *out) { return tensor_binary_op(a, b, out, TENSOR_BINARY_OP_DIV); }

enum tensor_status tensor_maximum(const struct tensor *a, const struct tensor *b, struct tensor *out) { return tensor_binary_op(a, b, out, TENSOR_BINARY_OP_MAXIMUM); }

enum tensor_status tensor_minimum(const struct tensor *a, const struct tensor *b, struct tensor *out) { return tensor_binary_op(a, b, out, TENSOR_BINARY_OP_MINIMUM); }

enum tensor_status tensor_binary_op(const struct tensor *a, const struct tensor *b, struct tensor *out, enum tensor_binary_op_type op) {
	CHECK_OR_RETURN_STATUS(a != NULL, TENSOR_ERR_ARGUMENT, "input tensor 'a' cannot be NULL");
	CHECK_OR_RETURN_STATUS(b != NULL, TENSOR_ERR_ARGUMENT, "input tensor 'b' cannot be NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor 'out' cannot be NULL");
	CHECK_OR_RETURN_STATUS(a->dtype == DATA_TYPE_FLOAT32 || a->dtype == DATA_TYPE_INT64, TENSOR_ERR_DTYPE, "binary ops support float32 and int64, got %d", (int)a->dtype);
	CHECK_OR_RETURN_STATUS(a->dtype == b->dtype && a->dtype == out->dtype, TENSOR_ERR_DTYPE, "at least two of the three tensors have different types, 'a' %d, 'b' %d, 'out' %d", (int)a->dtype, (int)b->dtype, (int)out->dtype);
	CHECK_OR_RETURN_STATUS(op != TENSOR_BINARY_OP_DIV || tensor_data_type_is_floating(a->dtype), TENSOR_ERR_DTYPE, "division  operation is not permitted on non-floating point values");

	bool fast_path_check = a->ndims == b->ndims && a->ndims == out->ndims && a->flags & FLAG_TENSOR_CONTIGUOUS && b->flags & FLAG_TENSOR_CONTIGUOUS && out->flags & FLAG_TENSOR_CONTIGUOUS;

	for (size_t i = a->ndims; fast_path_check && (i-- > 0);) {
		fast_path_check &= (a->dims[i] == b->dims[i] && a->dims[i] == out->dims[i]);
	}

	if (fast_path_check) {
		DISPATCH_BINARY_OP_FOR_DTYPES(a->dtype, BINARY_OP_CONTIGUOUS_LOOP);
	} else {
		size_t broadcast_dims[MAX_DIMS] = {0};
		size_t broadcast_ndims = 0;
		enum tensor_status op_status = compute_broadcast_tensor_shape(a, b, &broadcast_ndims, broadcast_dims);
		if (op_status != TENSOR_OK) {
			return op_status;
		}

		for (size_t i = 0; i < out->ndims; i++) {
			CHECK_OR_RETURN_STATUS(out->strides[i] != 0, TENSOR_ERR_LAYOUT, "output tensor is an expanded view, cannot write to a view");
		}

		CHECK_OR_RETURN_STATUS(broadcast_ndims == out->ndims, TENSOR_ERR_SHAPE, "operation cannot be performed, output tensor dimensions (%zu) don't match the result (%zu)", out->ndims, broadcast_ndims);
		for (size_t i = broadcast_ndims; i-- > 0;) {
			CHECK_OR_RETURN_STATUS(out->dims[i] == broadcast_dims[i], TENSOR_ERR_SHAPE, "operation cannot be performed, output tensor dimensions (%zu) at %zu place don't match the result dimensions (%zu) at %zu place", out->dims[i], i, broadcast_dims[i], i);
		}

		size_t a_op_strides[MAX_DIMS] = {0};
		size_t b_op_strides[MAX_DIMS] = {0};
		compute_expanded_tensor_strides(a, broadcast_ndims, broadcast_dims, a_op_strides);
		compute_expanded_tensor_strides(b, broadcast_ndims, broadcast_dims, b_op_strides);
		DISPATCH_BINARY_OP_FOR_DTYPES(a->dtype, BINARY_OP_STRIDED_LOOP);
	}
	return TENSOR_OK;
}

enum tensor_status tensor_unary_op(const struct tensor *src, struct tensor *out, enum tensor_unary_op_type op) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "input tensor 'source' set to NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor 'out' set to NULL");
	CHECK_OR_RETURN_STATUS(src->dtype == out->dtype, TENSOR_ERR_DTYPE, "source tensor and output tensor have different data types, source: %d, out: %d", (int)src->dtype, (int)out->dtype);
	CHECK_OR_RETURN_STATUS(out->ndims == src->ndims, TENSOR_ERR_SHAPE, "source tensor and output tensor have different dimensions, source %zu and destination %zu", src->ndims, out->ndims);
	CHECK_OR_RETURN_STATUS(tensor_data_type_is_floating(src->dtype), TENSOR_ERR_DTYPE, "unary operations need a floating type, got %d", (int)src->dtype);

	for (size_t i = src->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(out->dims[i] == src->dims[i], TENSOR_ERR_SHAPE, "source tensor and output tensor have different dimensions for %zu dimension, source: %zu and destination: %zu", i, src->dims[i], out->dims[i]);
		CHECK_OR_RETURN_STATUS(out->strides[i] != 0, TENSOR_ERR_LAYOUT, "output tensor is an expanded view, cannot write to an expanded view");
	}

	bool src_and_out_both_contiguous = out->flags & FLAG_TENSOR_CONTIGUOUS && src->flags & FLAG_TENSOR_CONTIGUOUS;

	if (src_and_out_both_contiguous) {
		DISPATCH_UNARY_OP_FOR_FLOAT_DTYPES(src->dtype, UNARY_CONTIGUOUS_LOOP);
	} else {
		DISPATCH_UNARY_OP_FOR_FLOAT_DTYPES(src->dtype, UNARY_STRIDED_LOOP);
	}
	return TENSOR_OK;
}

enum tensor_status tensor_scalar_op_f32(const struct tensor *src, struct tensor *out, float scalar, enum tensor_binary_op_type op) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor is set to NULL");
	CHECK_OR_RETURN_STATUS(src->dtype == out->dtype && src->dtype == DATA_TYPE_FLOAT32, TENSOR_ERR_DTYPE, "source tensor and output tensor have different data types, source: %d, out: %d, expected: %d", (int)src->dtype, (int)out->dtype, (int)DATA_TYPE_FLOAT32);
	CHECK_OR_RETURN_STATUS(out->ndims == src->ndims, TENSOR_ERR_SHAPE, "source tensor and output tensor have different number of dimensions, source %zu destination %zu", src->ndims, out->ndims);

	for (size_t i = src->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(src->dims[i] == out->dims[i], TENSOR_ERR_SHAPE, "source tensor and output tensor have different dimensions for %zu dimension, source: %zu and destination: %zu", i, src->dims[i], out->dims[i]);
	}
	for (size_t i = 0; i < out->ndims; i++) {
		CHECK_OR_RETURN_STATUS(out->strides[i] != 0, TENSOR_ERR_LAYOUT, "output tensor is an expanded view, cannot write to a view");
	}

	bool src_and_out_both_contiguous = out->flags & FLAG_TENSOR_CONTIGUOUS && src->flags & FLAG_TENSOR_CONTIGUOUS;

	if (src_and_out_both_contiguous) {
		DISPATCH_BINARY_OP_FOR_DTYPES(src->dtype, SCALAR_OP_CONTIGUOUS_LOOP);
	} else {
		DISPATCH_BINARY_OP_FOR_DTYPES(src->dtype, SCALAR_OP_STRIDED_LOOP);
	}
	return TENSOR_OK;
}

enum tensor_status tensor_scalar_op_i64(const struct tensor *src, struct tensor *out, int64_t scalar, enum tensor_binary_op_type op) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor is set to NULL");
	CHECK_OR_RETURN_STATUS(src->dtype == out->dtype && src->dtype == DATA_TYPE_INT64, TENSOR_ERR_DTYPE, "source tensor and output tensor have different data types, source: %d, out: %d, expected: %d", (int)src->dtype, (int)out->dtype, (int)DATA_TYPE_INT64);
	CHECK_OR_RETURN_STATUS(out->ndims == src->ndims, TENSOR_ERR_SHAPE, "source tensor and output tensor have different number of dimensions, source %zu destination %zu", src->ndims, out->ndims);
	CHECK_OR_RETURN_STATUS(op != TENSOR_BINARY_OP_DIV, TENSOR_ERR_DTYPE, "division operation is not permitted on integer values");

	for (size_t i = src->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(src->dims[i] == out->dims[i], TENSOR_ERR_SHAPE, "source tensor and output tensor have different dimensions for %zu dimension, source: %zu and destination: %zu", i, src->dims[i], out->dims[i]);
	}
	for (size_t i = 0; i < out->ndims; i++) {
		CHECK_OR_RETURN_STATUS(out->strides[i] != 0, TENSOR_ERR_LAYOUT, "output tensor is an expanded view, cannot write to a view");
	}

	bool src_and_out_both_contiguous = out->flags & FLAG_TENSOR_CONTIGUOUS && src->flags & FLAG_TENSOR_CONTIGUOUS;

	if (src_and_out_both_contiguous) {
		DISPATCH_BINARY_OP_FOR_DTYPES(src->dtype, SCALAR_OP_CONTIGUOUS_LOOP);
	} else {
		DISPATCH_BINARY_OP_FOR_DTYPES(src->dtype, SCALAR_OP_STRIDED_LOOP);
	}
	return TENSOR_OK;
}

struct tensor *tensor_expand(const struct tensor *src, size_t ndims, const size_t *dims) {
	CHECK_OR_RETURN_NULL(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_NULL(ndims >= 2 && ndims <= MAX_DIMS, TENSOR_ERR_ARGUMENT, "number of dimensions must be greater than or equal to 2 and less than or equal to 8, got %zu", ndims);
	CHECK_OR_RETURN_NULL(ndims >= src->ndims, TENSOR_ERR_ARGUMENT, "tensors can not be expanded, number of dimensions requested (%zu) is less than the source tensor dimensions (%zu)", ndims, src->ndims);
	CHECK_OR_RETURN_NULL(dims != NULL, TENSOR_ERR_ARGUMENT, "output tensor dimensions set to NULL");

	size_t resulting_ndims = ndims;
	size_t resulting_strides[MAX_DIMS] = {0};

	if (compute_expanded_strides(src->ndims, src->dims, src->strides, ndims, dims, resulting_strides) != TENSOR_OK) {
		return NULL;
	}
	struct tensor *t = NULL;

	t = (struct tensor *)calloc(1, sizeof(struct tensor));
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ALLOC, "cannot allocate a new tensor");

	t->data_ptr = src->data_ptr;
	t->dtype = src->dtype;
	t->flags = FLAG_TENSOR_VIEW | (src->flags & ~FLAG_TENSOR_CONTIGUOUS);
	t->ndims = resulting_ndims;
	memcpy(t->dims, dims, sizeof(size_t) * resulting_ndims);
	memcpy(t->strides, resulting_strides, sizeof(size_t) * resulting_ndims);
	enum tensor_status s = calculate_total_elements(resulting_ndims, dims, &t->n_elements);
	if (s != TENSOR_OK) {
		free(t);
		return NULL;
	}
	t->st = storage_retain(src->st);
	if (t->st == NULL) {
		free(t);
		SET_ERROR_AND_RETURN_VALUE(TENSOR_ERR_ALLOC, NULL, "cannot retain storage for operation");
	}
	return t;
}

static enum tensor_status compute_expanded_tensor_strides(const struct tensor *src, const size_t ndims, const size_t *dims, size_t *strides_out) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "input source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(strides_out != NULL, TENSOR_ERR_ARGUMENT, "output stride output array set to NULL");
	CHECK_OR_RETURN_STATUS(ndims >= 2 && ndims <= MAX_DIMS, TENSOR_ERR_ARGUMENT, "source tensor number of dimensions must be greater than or equal to 2 and less than or equal to 8, got %zu", ndims);
	CHECK_OR_RETURN_STATUS(ndims >= src->ndims, TENSOR_ERR_ARGUMENT, "tensors can only be expanded, the output must have the same or higher dimension count than the source, got %zu", ndims);
	CHECK_OR_RETURN_STATUS(dims != NULL, TENSOR_ERR_ARGUMENT, "output dimension array set to NULL");
	return compute_expanded_strides(src->ndims, src->dims, src->strides, ndims, dims, strides_out);
}

static enum tensor_status compute_expanded_strides(const size_t src_ndims, const size_t *src_dims, const size_t *src_strides, const size_t target_ndims, const size_t *target_dims, size_t *strides_out) {
	INTERNAL_ASSERT(src_dims != NULL, "source dims set to NULL");
	INTERNAL_ASSERT(src_strides != NULL, "source strides set to NULL");
	INTERNAL_ASSERT(strides_out != NULL, "strides_out set to NULL");
	INTERNAL_ASSERT(target_ndims >= src_ndims, "only stride expansion is allowed, give src_ndims: %zu, target_ndims: %zu", src_ndims, target_ndims);

	size_t resulting_ndims = target_ndims;
	size_t missing_ndims = target_ndims - src_ndims;
	size_t resulting_strides[MAX_DIMS] = {0};

	for (size_t i = resulting_ndims; i-- > 0;) {
		if (i < missing_ndims) {
			resulting_strides[i] = 0;
		} else {
			size_t j = i - missing_ndims;
			if (src_dims[j] == target_dims[i]) {
				resulting_strides[i] = src_strides[j];
			} else if (src_dims[j] == 1) {
				resulting_strides[i] = 0;
			} else {
				memset(strides_out, 0, MAX_DIMS * sizeof(size_t));
				SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_SHAPE, "tensors cannot be expanded, conflicting dimensions,");
			}
		}
	}
	memcpy(strides_out, resulting_strides, sizeof(size_t) * resulting_ndims);
	return TENSOR_OK;
}

enum tensor_status compute_broadcast_tensor_shape(const struct tensor *a, const struct tensor *b, size_t *out_ndims, size_t *out_dims) {
	CHECK_OR_RETURN_STATUS(a != NULL, TENSOR_ERR_ARGUMENT, "input tensor 'a' set to NULL");
	CHECK_OR_RETURN_STATUS(b != NULL, TENSOR_ERR_ARGUMENT, "input tensor 'b' set to NULL");
	CHECK_OR_RETURN_STATUS(out_ndims != NULL, TENSOR_ERR_ARGUMENT, "output 'number of dimensions' set to NULL");
	CHECK_OR_RETURN_STATUS(out_dims != NULL, TENSOR_ERR_ARGUMENT, "output 'dimensions' set to NULL");
	return compute_broadcast_shape(a->ndims, a->dims, b->ndims, b->dims, out_ndims, out_dims);
}

static enum tensor_status compute_broadcast_shape(const size_t a_ndims, const size_t *a_dims, const size_t b_ndims, const size_t *b_dims, size_t *out_ndims, size_t *out_dims) {
	INTERNAL_ASSERT(a_dims != NULL, "input 'a_dims' set to NULL");
	INTERNAL_ASSERT(b_dims != NULL, "input 'b_dims' set to NULL");
	INTERNAL_ASSERT(out_ndims != NULL, "input 'out_ndims' set to NULL");
	INTERNAL_ASSERT(out_dims != NULL, "input 'out_dims' set to NULL");

	size_t result_ndims = a_ndims > b_ndims ? a_ndims : b_ndims;
	size_t result_dims[MAX_DIMS] = {0};
	size_t result_missing_ndims = a_ndims < b_ndims ? b_ndims - a_ndims : a_ndims - b_ndims;

	const size_t *tmp_max_dims = a_ndims >= b_ndims ? a_dims : b_dims;
	const size_t *tmp_min_dims = a_ndims < b_ndims ? a_dims : b_dims;

	for (size_t i = result_ndims; i-- > 0;) {
		if (i < result_missing_ndims) {
			result_dims[i] = tmp_max_dims[i];
		} else {
			size_t j = i - result_missing_ndims;
			if (tmp_min_dims[j] == tmp_max_dims[i]) {
				result_dims[i] = tmp_min_dims[j];
			} else if (tmp_min_dims[j] == 1) {
				result_dims[i] = tmp_max_dims[i];
			} else if (tmp_max_dims[i] == 1) {
				result_dims[i] = tmp_min_dims[j];
			} else {
				*out_ndims = 0;
				memset(out_dims, 0, MAX_DIMS * sizeof(size_t));
				SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_SHAPE, "tensors cannot be broadcasted, conflicting dimensions,");
			}
		}
	}
	*out_ndims = result_ndims;
	memcpy(out_dims, result_dims, sizeof(size_t) * result_ndims);
	return TENSOR_OK;
}

/* ------------------------------------------------------------------------------------------------------------------------ */

struct tensor *tensor_view(const struct tensor *src, size_t offset, const size_t ndims, const size_t *dims, const size_t *strides) {
	CHECK_OR_RETURN_NULL(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_NULL(ndims >= 2 && ndims <= MAX_DIMS, TENSOR_ERR_ARGUMENT, "number of dimensions should be greater than or equal to 2 and less than or equal to 8, given %zu", ndims);
	CHECK_OR_RETURN_NULL(dims != NULL, TENSOR_ERR_ARGUMENT, "dimensions array set to NULL");
	CHECK_OR_RETURN_NULL(strides != NULL, TENSOR_ERR_ARGUMENT, "strides array set to NULL");
	for (size_t i = ndims; i-- > 0;) {
		CHECK_OR_RETURN_NULL(dims[i] != 0, TENSOR_ERR_SHAPE, "dimension %zu set to zero", i);
	}

	INTERNAL_ASSERT(src->st != NULL, "source tensor storage pointer is set to NULL");
	const size_t element_size = tensor_data_type_size(src->dtype);
	const size_t capacity = src->st->size_in_bytes / element_size;

	// this fixes the potential overflow errors, while adding the nearest cell and the furthest point checks
	INTERNAL_ASSERT((const char *)src->data_ptr >= (const char *)src->st->block_ptr, "source tensor data_ptr precedes storage block");
	const size_t byte_distance = (size_t)((const char *)src->data_ptr - (const char *)src->st->block_ptr);
	INTERNAL_ASSERT(byte_distance % element_size == 0, "data_ptr is not aligned to whole elements");
	const size_t nearest_cell_idx = byte_distance / element_size;
	INTERNAL_ASSERT(nearest_cell_idx < capacity, "source tensor data_ptr is out of storage bounds");

	CHECK_OR_RETURN_NULL(offset < capacity - nearest_cell_idx, TENSOR_ERR_LAYOUT, "memory out of bounds reached, view cannot be created");

	size_t start_idx = nearest_cell_idx + offset;
	size_t remaining = (capacity - 1) - start_idx;
	for (size_t i = ndims; i-- > 0;) {
		size_t span = dims[i] - 1;
		if (span == 0) {
			continue;
		}
		CHECK_OR_RETURN_NULL(strides[i] <= remaining / span, TENSOR_ERR_LAYOUT, "memory out of bounds reached, view cannot be created");
		remaining -= strides[i] * span;
	}

	size_t resulting_n_elements = 0;
	enum tensor_status s = calculate_total_elements(ndims, dims, &resulting_n_elements);
	if (s != TENSOR_OK) {
		return NULL;
	}

	bool is_contiguous = is_tensor_contiguous(ndims, dims, strides);

	struct tensor *t = calloc(1, sizeof(struct tensor));
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ALLOC, "memory allocation error, a new tensor cannot be allocated");

	t->n_elements = resulting_n_elements;
	t->data_ptr = (char *)src->data_ptr + offset * element_size;
	t->ndims = ndims;
	t->dtype = src->dtype;
	t->st = storage_retain(src->st);
	memcpy(t->dims, dims, ndims * sizeof(size_t));
	memcpy(t->strides, strides, ndims * sizeof(size_t));
	t->flags = FLAG_TENSOR_VIEW | (is_contiguous ? FLAG_TENSOR_CONTIGUOUS : 0);
	return t;
}

struct tensor *tensor_reshape(const struct tensor *src, const size_t ndims, const size_t *dims) {
	CHECK_OR_RETURN_NULL(src != NULL, TENSOR_ERR_ARGUMENT, "soruce tensor set to NULL");
	CHECK_OR_RETURN_NULL(ndims >= 2 && ndims <= MAX_DIMS, TENSOR_ERR_ARGUMENT, "number of dimensions should be greater than or equal to 2 and less than or equal to 8, given %zu", ndims);
	CHECK_OR_RETURN_NULL(dims != NULL, TENSOR_ERR_ARGUMENT, "dimensions array set to NULL");
	for (size_t i = ndims; i-- > 0;) {
		CHECK_OR_RETURN_NULL(dims[i] != 0, TENSOR_ERR_SHAPE, "dimension %zu set to zero", i);
	}
	size_t n_elements = 0;
	enum tensor_status s = calculate_total_elements(ndims, dims, &n_elements);
	if (s != TENSOR_OK) {
		return NULL;
	}
	CHECK_OR_RETURN_NULL(n_elements == src->n_elements, TENSOR_ERR_SHAPE, "total number of elements in the resulting tensor and the source tensor must match, source: %zu result: %zu", src->n_elements, n_elements);

	// on the source - flag is enough to guarantees contiguity
	bool is_src_contiguous = src->flags & FLAG_TENSOR_CONTIGUOUS;
	CHECK_OR_RETURN_NULL(is_src_contiguous == true, TENSOR_ERR_LAYOUT, "tensor is not contiguous, clone the tensor first");

	size_t new_strides[MAX_DIMS] = {0};
	if (calculate_strides(ndims, dims, new_strides) != TENSOR_OK) {
		return NULL;
	}
	return tensor_view(src, 0, ndims, dims, new_strides);
}

struct tensor *tensor_slice(const struct tensor *src, size_t n_ranges, const struct tensor_slice_range *ranges) {
	CHECK_OR_RETURN_NULL(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_NULL(ranges != NULL, TENSOR_ERR_ARGUMENT, "slice ranges set to NULL");
	CHECK_OR_RETURN_NULL(n_ranges == src->ndims, TENSOR_ERR_ARGUMENT, "slicing require each dimension to have a dedicated slice range struct");

	size_t new_ndims = src->ndims;
	size_t new_dims[MAX_DIMS] = {0};
	size_t new_strides[MAX_DIMS] = {0};
	// calculate the starting point - number of elements to shift through the use of starts
	size_t offset = 0;
	memcpy(new_strides, src->strides, src->ndims * sizeof(size_t));

	for (size_t i = 0; i < src->ndims; i++) {
		CHECK_OR_RETURN_NULL(ranges[i].end <= src->dims[i], TENSOR_ERR_ARGUMENT, "range end %zu for dimension %zu set exceeds the dimension count of the dimension %zu", ranges[i].end, i, src->dims[i]);
		CHECK_OR_RETURN_NULL(ranges[i].step >= 1, TENSOR_ERR_ARGUMENT, "range step for dimension %zu must be greater than or equal to 1", i);
		CHECK_OR_RETURN_NULL(ranges[i].end > ranges[i].start, TENSOR_ERR_ARGUMENT, "range start must be less than range end, for the %zu dimesion, given, end: %zu start: %zu", i, ranges[i].end, ranges[i].start);
		// new_dims[i] = (ranges[i].end - ranges[i].start + ranges[i].step - 1) / ranges[i].step; // this could overflow if the step is SIZE_MAX
		new_dims[i] = (ranges[i].end - ranges[i].start) / ranges[i].step + ((ranges[i].end - ranges[i].start) % ranges[i].step != 0); // this avoids the overflow case
		new_strides[i] *= ranges[i].step;
		offset += ranges[i].start * src->strides[i];
	}
	return tensor_view(src, offset, new_ndims, new_dims, new_strides);
}

struct tensor *tensor_slice_dim(const struct tensor *src, const size_t dim_to_slice, const size_t start, const size_t end, const size_t step) {
	CHECK_OR_RETURN_NULL(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_NULL(dim_to_slice < src->ndims, TENSOR_ERR_ARGUMENT, "dimension to slice must be a dimension in the tensor");
	CHECK_OR_RETURN_NULL(end <= src->dims[dim_to_slice], TENSOR_ERR_ARGUMENT, "slice end of dimension %zu must no exceed the maximum dimension count of the dimension %zu", dim_to_slice, src->dims[dim_to_slice]);
	CHECK_OR_RETURN_NULL(start < end, TENSOR_ERR_ARGUMENT, "slice start must be less than slice end");

	struct tensor_slice_range ranges[MAX_DIMS];

	for (size_t i = 0; i < src->ndims; i++) {
		if (i == dim_to_slice) {
			ranges[i].start = start;
			ranges[i].end = end;
			ranges[i].step = step;
		} else {
			ranges[i].start = 0;
			ranges[i].end = src->dims[i];
			ranges[i].step = 1;
		}
	}
	return tensor_slice(src, src->ndims, ranges);
}

struct tensor *tensor_transpose(const struct tensor *src) {
	CHECK_OR_RETURN_NULL(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_NULL(src->ndims >= 2, TENSOR_ERR_SHAPE, "source tensor must have at least 2 dimensions");

	size_t new_dims[MAX_DIMS] = {0};
	size_t new_strides[MAX_DIMS] = {0};
	size_t tmp = 0;
	memcpy(new_dims, src->dims, src->ndims * sizeof(size_t));
	tmp = new_dims[src->ndims - 1];
	new_dims[src->ndims - 1] = new_dims[src->ndims - 2];
	new_dims[src->ndims - 2] = tmp;
	memcpy(new_strides, src->strides, src->ndims * sizeof(size_t));
	tmp = 0;
	tmp = new_strides[src->ndims - 1];
	new_strides[src->ndims - 1] = new_strides[src->ndims - 2];
	new_strides[src->ndims - 2] = tmp;
	return tensor_view(src, 0, src->ndims, new_dims, new_strides);
}

struct tensor *tensor_flatten(const struct tensor *src, size_t start_from_dim_idx) {
	CHECK_OR_RETURN_NULL(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_NULL(start_from_dim_idx <= src->ndims - 1, TENSOR_ERR_ARGUMENT, "dimension to start from exceeds the total number of dimensions in the tensor");

	size_t new_dims[MAX_DIMS] = {0};
	size_t new_ndims = start_from_dim_idx + 1;
	size_t elem_count = 1;

	for (size_t i = 0; i < src->ndims; i++) {
		if (i < start_from_dim_idx) {
			new_dims[i] = src->dims[i];
		} else {
			elem_count *= src->dims[i];
		}
	}
	if (new_ndims < 2) {
		new_dims[start_from_dim_idx] = 1;
		new_dims[start_from_dim_idx + 1] = elem_count;
		new_ndims += 1;
	} else {
		new_dims[start_from_dim_idx] = elem_count;
	}
	return tensor_reshape(src, new_ndims, new_dims);
}

// op_strides is dst's strides with the axis set to 0
#define SUM_ALONG_AXIS_ADD_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                              \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *src_data_ = (const TYPE *)src->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		TYPE *dst_data_ = (TYPE *)dst->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			dst_data_[index_to_offset(dst->ndims, op_strides, idx_)] += src_data_[index_to_offset(src->ndims, src->strides, idx_)];                                                                                                                                                                                                                                                                                                                                                                                \
		} while (index_advance(src->ndims, src->dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
	} while (0)

struct tensor *tensor_sum_along_axis(const struct tensor *src, size_t axis) {
	CHECK_OR_RETURN_NULL(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_NULL(axis < src->ndims, TENSOR_ERR_ARGUMENT, "axis cannot exceed the total number of dimensions in the source tensor");

	size_t new_ndims = src->ndims;
	size_t new_dims[MAX_DIMS] = {0};
	memcpy(new_dims, src->dims, src->ndims * sizeof(size_t));
	new_dims[axis] = 1;

	struct tensor *t = tensor_init_zero(src->dtype, new_ndims, new_dims);
	if (t == NULL) {
		return NULL;
	}
	if (tensor_sum_along_axis_and_add_to(src, axis, t) != TENSOR_OK) {
		tensor_free(t);
		return NULL;
	}
	return t;
}

enum tensor_status tensor_sum_along_axis_and_add_to(const struct tensor *src, size_t axis, struct tensor *dst) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(axis < src->ndims, TENSOR_ERR_ARGUMENT, "axis cannot exceed the total number of dimensions in the source tensor");
	CHECK_OR_RETURN_STATUS(dst != NULL, TENSOR_ERR_ARGUMENT, "output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(src->ndims == dst->ndims, TENSOR_ERR_SHAPE, "source tensor and destination tensor have a different dimensions count");
	CHECK_OR_RETURN_STATUS(dst->dtype == src->dtype, TENSOR_ERR_DTYPE, "source tensor and the destination tensor have different datatypes, operation cannot be performed");

	for (size_t i = 0; i < src->ndims; i++) {
		if (i == axis) {
			CHECK_OR_RETURN_STATUS(dst->dims[axis] == 1, TENSOR_ERR_SHAPE, "destination tensor has a different shape, sum along dim %zu must have 1 as the dimension", axis);
		} else {
			CHECK_OR_RETURN_STATUS(src->dims[i] == dst->dims[i], TENSOR_ERR_SHAPE, "source tensor and destination tensor have a different dimensions at %zu, source: %zu destination: %zu", i, src->dims[i], dst->dims[i]);
		}
	}

	for (size_t i = 0; i < dst->ndims; i++) {
		CHECK_OR_RETURN_STATUS(dst->strides[i] != 0, TENSOR_ERR_LAYOUT, "destination tensor to write to is an expanded view, cannot write to an expanded tensor");
	}

	size_t op_strides[MAX_DIMS] = {0};
	memcpy(op_strides, dst->strides, dst->ndims * sizeof(size_t));
	op_strides[axis] = 0; // keep this, macro sum along axis add loop needs it

	DISPATCH_FN_BODY_FOR_DTYPES(src->dtype, SUM_ALONG_AXIS_ADD_LOOP);

	return TENSOR_OK;
}
#undef SUM_ALONG_AXIS_ADD_LOOP

struct tensor *tensor_permutate(const struct tensor *src, size_t n_dims, size_t axis_order[MAX_DIMS]) {
	CHECK_OR_RETURN_NULL(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_NULL(src->ndims == n_dims, TENSOR_ERR_ARGUMENT, "number of dimensions in the source tensor and number of dimensions of the permutated have difference values, source dims: %zu, given dims: %zu", src->ndims, n_dims);
	CHECK_OR_RETURN_NULL(axis_order != NULL, TENSOR_ERR_ARGUMENT, "permutated dimension order is set to NULL");
	bool seen[MAX_DIMS] = {false};
	for (size_t i = 0; i < src->ndims; i++) {
		CHECK_OR_RETURN_NULL(axis_order[i] < src->ndims, TENSOR_ERR_ARGUMENT, "permutated axis order include out of bound dimension values, max number of dim values permitted: %zu, got: %zu, at position: %zu", src->ndims, axis_order[i], i);
		CHECK_OR_RETURN_NULL(seen[axis_order[i]] == false, TENSOR_ERR_ARGUMENT, "axis %zu appears more than once", axis_order[i]);
		seen[axis_order[i]] = true;
	}

	// swap dims and strides
	size_t new_dims[MAX_DIMS] = {0};
	size_t new_strides[MAX_DIMS] = {0};
	for (size_t i = 0; i < src->ndims; i++) {
		new_strides[i] = src->strides[axis_order[i]];
		new_dims[i] = src->dims[axis_order[i]];
	}
	return tensor_view(src, 0, n_dims, new_dims, new_strides);
}

struct tensor *tensor_swapaxes(const struct tensor *src, size_t axis_to_swap, size_t axis_to_swap_with) {
	CHECK_OR_RETURN_NULL(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_NULL(src->ndims > axis_to_swap, TENSOR_ERR_ARGUMENT, "axis to swap must be less than the number of source tensor number of dimensions %zu, got %zu", src->ndims, axis_to_swap);
	CHECK_OR_RETURN_NULL(src->ndims > axis_to_swap_with, TENSOR_ERR_ARGUMENT, "axis to swap with must be less than the number of source tensor number of dimensions %zu, got %zu", src->ndims, axis_to_swap_with);

	size_t new_axis_order[MAX_DIMS] = {0};
	for (size_t i = 0; i < src->ndims; i++) {
		new_axis_order[i] = i;
	}
	new_axis_order[axis_to_swap] = axis_to_swap_with;
	new_axis_order[axis_to_swap_with] = axis_to_swap;
	return tensor_permutate(src, src->ndims, new_axis_order);
}

// alpha set to 1 and beta set to 0 will clear every single output cell to zero before performing the addition
enum tensor_status tensor_matmul(const struct tensor *a, const struct tensor *b, struct tensor *out) {
	CHECK_OR_RETURN_STATUS(a != NULL, TENSOR_ERR_ARGUMENT, "tensor 'a' set to NULL");
	CHECK_OR_RETURN_STATUS(b != NULL, TENSOR_ERR_ARGUMENT, "tensor 'b' set to NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(a->dtype == b->dtype && a->dtype == out->dtype, TENSOR_ERR_DTYPE, "at least two of the three tensors have different types, 'a' %d, 'b' %d, 'out' %d", (int)a->dtype, (int)b->dtype, (int)out->dtype);
	switch (a->dtype) {
	case DATA_TYPE_FLOAT32: {
		return matmul_op_f32(a, b, out, 1, 0);
	};
	case DATA_TYPE_INT64: {
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_NOT_IMPLEMENTED, "matmul operation not yet implemented for int64_t data type");
	};
	case DATA_TYPE_UINT8: {
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_NOT_IMPLEMENTED, "matmul operation not yet implemented for uint8_t data type");
	};
	}
	return TENSOR_OK;
}

// alpha set to 1 and beta set to 1 will not clear every single output cell to zero before performing the addition, so it's like compute a @ b and add the result to out
enum tensor_status tensor_matmul_add_to(const struct tensor *a, const struct tensor *b, struct tensor *out) {
	CHECK_OR_RETURN_STATUS(a != NULL, TENSOR_ERR_ARGUMENT, "tensor 'a' set to NULL");
	CHECK_OR_RETURN_STATUS(b != NULL, TENSOR_ERR_ARGUMENT, "tensor 'b' set to NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(a->dtype == b->dtype && a->dtype == out->dtype, TENSOR_ERR_DTYPE, "at least two of the three tensors have different types, 'a' %d, 'b' %d, 'out' %d", (int)a->dtype, (int)b->dtype, (int)out->dtype);
	switch (a->dtype) {
	case DATA_TYPE_FLOAT32: {
		return matmul_op_f32(a, b, out, 1, 1);
	};
	case DATA_TYPE_INT64: {
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_NOT_IMPLEMENTED, "matmul_add_to operation not yet implemented for int64_t data type");
	};
	case DATA_TYPE_UINT8: {
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_NOT_IMPLEMENTED, "matmul_add_to operation not yet implemented for uint8_t data type");
	};
	}
	return TENSOR_OK;
}

static enum tensor_status matmul_op_f32(const struct tensor *a, const struct tensor *b, struct tensor *out, float alpha, float beta) {
	CHECK_OR_RETURN_STATUS(a != NULL, TENSOR_ERR_ARGUMENT, "tensor 'a' set to NULL");
	CHECK_OR_RETURN_STATUS(b != NULL, TENSOR_ERR_ARGUMENT, "tensor 'b' set to NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(a != out, TENSOR_ERR_ARGUMENT, "input tensor 'a' set to output tensor 'out'");
	CHECK_OR_RETURN_STATUS(a->st != out->st, TENSOR_ERR_LAYOUT, "input tensor 'a' and output tensor 'out', both share the same underlying storage, operation cannot be performed");
	CHECK_OR_RETURN_STATUS(b != out, TENSOR_ERR_ARGUMENT, "input tensor 'b' set to output tensor 'out'");
	CHECK_OR_RETURN_STATUS(b->st != out->st, TENSOR_ERR_LAYOUT, "input tensor 'b' and output tensor 'out', both share the same underlying storage, operation cannot be performed");
	CHECK_OR_RETURN_STATUS(a->ndims >= 2, TENSOR_ERR_SHAPE, "input tensor 'a' must have at least 2 dimensions");
	CHECK_OR_RETURN_STATUS(b->ndims >= 2, TENSOR_ERR_SHAPE, "input tensor 'b' must have at least 2 dimensions");
	CHECK_OR_RETURN_STATUS(out->ndims >= 2, TENSOR_ERR_SHAPE, "output tensor must have at least 2 dimensions");
	CHECK_OR_RETURN_STATUS(a->dims[a->ndims - 1] == b->dims[b->ndims - 2], TENSOR_ERR_SHAPE, "input tensor 'a' last dimension and the input tenor 'b' second to last dimension must be the same to perform the linear transformation");
	for (size_t j = out->ndims; j-- > 0;) {
		CHECK_OR_RETURN_STATUS(out->strides[j] != 0, TENSOR_ERR_LAYOUT, "output tensor is an expanded view, cannot write to an expanded tensor");
	}

	size_t resulting_batch_ndims = 0;
	size_t resulting_batch_dims[MAX_DIMS] = {0};
	// this will put the resulting batch dimensions after broadcasting to resulting_dims and set the resulting_ndims to maximum of the batch dimension
	enum tensor_status s = compute_broadcast_shape(a->ndims - 2, a->dims, b->ndims - 2, b->dims, &resulting_batch_ndims, resulting_batch_dims);
	if (s != TENSOR_OK) {
		return s;
	}
	size_t resulting_ndims = resulting_batch_ndims + 2;
	CHECK_OR_RETURN_STATUS(resulting_ndims == out->ndims, TENSOR_ERR_SHAPE, "output tensor and the resulting tensor have different number of dimensions, result: %zu output: %zu", resulting_ndims, out->ndims);
	size_t resulting_dims[MAX_DIMS] = {0};
	memcpy(resulting_dims, resulting_batch_dims, resulting_batch_ndims * sizeof(size_t));
	resulting_dims[resulting_ndims - 2] = a->dims[a->ndims - 2];
	resulting_dims[resulting_ndims - 1] = b->dims[b->ndims - 1];

	for (size_t i = 0; i < resulting_ndims; i++) {
		CHECK_OR_RETURN_STATUS(out->dims[i] == resulting_dims[i], TENSOR_ERR_SHAPE, "output tensor has different dimensions for dimension %zu, as %zu required %zu", i, out->dims[i], resulting_dims[i]);
	}
	size_t tensor_a_op_strides[MAX_DIMS] = {0};
	s = compute_expanded_strides(a->ndims - 2, a->dims, a->strides, resulting_ndims - 2, resulting_dims, tensor_a_op_strides);
	if (s != TENSOR_OK) {
		return s;
	}
	tensor_a_op_strides[resulting_ndims - 1] = a->strides[a->ndims - 1];
	tensor_a_op_strides[resulting_ndims - 2] = a->strides[a->ndims - 2];
	size_t tensor_b_op_strides[MAX_DIMS] = {0};
	s = compute_expanded_strides(b->ndims - 2, b->dims, b->strides, resulting_ndims - 2, resulting_dims, tensor_b_op_strides);
	if (s != TENSOR_OK) {
		return s;
	}
	tensor_b_op_strides[resulting_ndims - 1] = b->strides[b->ndims - 1];
	tensor_b_op_strides[resulting_ndims - 2] = b->strides[b->ndims - 2];

	size_t total_batches = 1;
	for (size_t i = resulting_ndims - 2; i-- > 0;) {
		total_batches *= resulting_dims[i];
	}

	size_t batch_counter[MAX_DIMS] = {0};

	for (size_t i = 0; i < total_batches; i++) {
		size_t tmp_idx_a = 0;
		size_t tmp_idx_b = 0;
		size_t tmp_idx_o = 0;
		for (size_t j = resulting_ndims - 2; j-- > 0;) {
			tmp_idx_a += tensor_a_op_strides[j] * batch_counter[j];
			tmp_idx_b += tensor_b_op_strides[j] * batch_counter[j];
			tmp_idx_o += out->strides[j] * batch_counter[j];
		}

		// clang-format off
    gemm_2d_kernel_f32(
      a->dims[a->ndims - 2], a->dims[a->ndims - 1], b->dims[b->ndims - 1], 
      (tensor_f32(a) + tmp_idx_a), a->strides[a->ndims - 2], a->strides[a->ndims - 1], 
      (tensor_f32(b) + tmp_idx_b), b->strides[b->ndims - 2], b->strides[b->ndims - 1], 
      (tensor_f32(out) + tmp_idx_o), out->strides[out->ndims - 2], out->strides[out->ndims - 1],
      alpha, beta
    );
		// clang-format on
		batch_counter[resulting_batch_ndims >= 1 ? resulting_batch_ndims - 1 : 0]++;
		for (size_t j = resulting_ndims - 2; j-- > 1;) {
			if (batch_counter[j] == resulting_dims[j]) {
				batch_counter[j] = 0;
				batch_counter[j - 1]++;
			}
		}
	}
	return TENSOR_OK;
}

/* ------------------------------------------------------------------------------------------------------------------------ */

#define SUM_OVER_BROADCAST_AXES_ADD_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *src_data_ = (const TYPE *)src->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		TYPE *broadcasted_data_ = (TYPE *)broadcasted->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			broadcasted_data_[index_to_offset(src->ndims, broadcasted_op_strides, idx_)] += src_data_[index_to_offset(src->ndims, src->strides, idx_)];                                                                                                                                                                                                                                                                                                                                                            \
		} while (index_advance(src->ndims, src->dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
	} while (0)

// in this case the broadcasted tensor is considered the tensor broadcasted to fit the source tensor
enum tensor_status tensor_sum_over_broadcast_axes_add_to(const struct tensor *src, struct tensor *broadcasted) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(broadcasted != NULL, TENSOR_ERR_ARGUMENT, "broadcasted tensor set to NULL");
	CHECK_OR_RETURN_STATUS(src->dtype == broadcasted->dtype, TENSOR_ERR_DTYPE, "both tensors must have the same type, got source %d and broadcasted %d", (int)src->dtype, (int)broadcasted->dtype);
	CHECK_OR_RETURN_STATUS(src->ndims >= broadcasted->ndims, TENSOR_ERR_SHAPE, "source has fewer dimensions (%zu) than the broadcasted tensor (%zu)", src->ndims, broadcasted->ndims);
	for (size_t j = broadcasted->ndims; j-- > 0;) {
		CHECK_OR_RETURN_STATUS(broadcasted->strides[j] != 0, TENSOR_ERR_LAYOUT, "broadcasted tensor is an expanded view, cannot write to it");
	}

	size_t broadcasted_op_strides[MAX_DIMS] = {0};
	enum tensor_status s = compute_expanded_strides(broadcasted->ndims, broadcasted->dims, broadcasted->strides, src->ndims, src->dims, broadcasted_op_strides);
	if (s != TENSOR_OK) {
		return s;
	}

	DISPATCH_FN_BODY_FOR_DTYPES(src->dtype, SUM_OVER_BROADCAST_AXES_ADD_LOOP);
	return TENSOR_OK;
}

#undef SUM_OVER_BROADCAST_AXES_ADD_LOOP

#define SUM_OVER_BROADCAST_AXES_SCALE_ADD_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *src_data_ = (const TYPE *)src->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		TYPE *broadcasted_data_ = (TYPE *)dst->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE scale_ = (TYPE)scale;                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			broadcasted_data_[index_to_offset(src->ndims, broadcasted_op_strides, idx_)] += scale_ * src_data_[index_to_offset(src->ndims, src->strides, idx_)];                                                                                                                                                                                                                                                                                                                                                   \
		} while (index_advance(src->ndims, src->dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
	} while (0)

enum tensor_status tensor_sum_over_broadcast_axes_scale_add_to(const struct tensor *src, double scale, struct tensor *dst) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(dst != NULL, TENSOR_ERR_ARGUMENT, "destination tensor set to NULL");
	CHECK_OR_RETURN_STATUS(src->dtype == dst->dtype, TENSOR_ERR_DTYPE, "both tensors must have the same type, got source %d and destination %d", (int)src->dtype, (int)dst->dtype);
	CHECK_OR_RETURN_STATUS(src->ndims >= dst->ndims, TENSOR_ERR_SHAPE, "source has fewer dimensions (%zu) than the destination tensor (%zu)", src->ndims, dst->ndims);
	CHECK_OR_RETURN_STATUS(src->st != dst->st, TENSOR_ERR_LAYOUT, "source and destination must not share storage");
	for (size_t j = dst->ndims; j-- > 0;) {
		CHECK_OR_RETURN_STATUS(dst->strides[j] != 0, TENSOR_ERR_LAYOUT, "destination tensor is an expanded view, cannot write to it");
	}

	size_t broadcasted_op_strides[MAX_DIMS] = {0};
	enum tensor_status s = compute_expanded_strides(dst->ndims, dst->dims, dst->strides, src->ndims, src->dims, broadcasted_op_strides);
	if (s != TENSOR_OK) {
		return s;
	}

	DISPATCH_FN_BODY_FOR_DTYPES(src->dtype, SUM_OVER_BROADCAST_AXES_SCALE_ADD_LOOP);

	return TENSOR_OK;
}

#undef SUM_OVER_BROADCAST_AXES_SCALE_ADD_LOOP

#define TENSOR_MUL_ADD_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *a_data_ = (const TYPE *)a->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *b_data_ = (const TYPE *)b->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		TYPE *out_data_ = (TYPE *)out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			out_data_[index_to_offset(resulting_ndims, out_broadcasted_op_strides, idx_)] += a_data_[index_to_offset(resulting_ndims, a_broadcasted_op_strides, idx_)] * b_data_[index_to_offset(resulting_ndims, b_broadcasted_op_strides, idx_)];                                                                                                                                                                                                                                                                \
		} while (index_advance(resulting_ndims, resulting_dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                            \
	} while (false)

enum tensor_status tensor_mul_add_to(const struct tensor *a, const struct tensor *b, struct tensor *out) {
	CHECK_OR_RETURN_STATUS(a != NULL, TENSOR_ERR_ARGUMENT, "tensor 'a' set to NULL");
	CHECK_OR_RETURN_STATUS(b != NULL, TENSOR_ERR_ARGUMENT, "tensor 'b' set to NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "tensor 'out' set to NULL");
	CHECK_OR_RETURN_STATUS(a->dtype == b->dtype && out->dtype == a->dtype, TENSOR_ERR_DTYPE, "all three tensors must have the same type, got tensor 'a' %d, tensor 'b' %d and tensor 'out' %d", (int)a->dtype, (int)b->dtype, (int)out->dtype);
	CHECK_OR_RETURN_STATUS(out->st != a->st && out->st != b->st, TENSOR_ERR_LAYOUT, "out must not share storage with a or b");
	for (size_t j = out->ndims; j-- > 0;) {
		CHECK_OR_RETURN_STATUS(out->strides[j] != 0, TENSOR_ERR_LAYOUT, "broadcasted tensor is an expanded view, cannot write to it");
	}

	size_t resulting_ndims = 0;
	size_t resulting_dims[MAX_DIMS] = {0};
	enum tensor_status s = compute_broadcast_tensor_shape(a, b, &resulting_ndims, resulting_dims);
	if (s != TENSOR_OK) {
		return s;
	}

	size_t a_broadcasted_op_strides[MAX_DIMS] = {0};
	s = compute_expanded_strides(a->ndims, a->dims, a->strides, resulting_ndims, resulting_dims, a_broadcasted_op_strides);
	if (s != TENSOR_OK) {
		return s;
	}
	size_t b_broadcasted_op_strides[MAX_DIMS] = {0};
	s = compute_expanded_strides(b->ndims, b->dims, b->strides, resulting_ndims, resulting_dims, b_broadcasted_op_strides);
	if (s != TENSOR_OK) {
		return s;
	}
	size_t out_broadcasted_op_strides[MAX_DIMS] = {0};
	s = compute_expanded_strides(out->ndims, out->dims, out->strides, resulting_ndims, resulting_dims, out_broadcasted_op_strides);
	if (s != TENSOR_OK) {
		return s;
	}

	DISPATCH_FN_BODY_FOR_DTYPES(a->dtype, TENSOR_MUL_ADD_LOOP);
	return TENSOR_OK;
}

#undef TENSOR_MUL_ADD_LOOP

/* sums every element of src into the single cell of out, ACCUMULATOR is wider than TYPE for floats */
#define SUM_ALL_LOOP(TYPE, ACCUMULATOR)                                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *src_data_ = (const TYPE *)src->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		TYPE *out_data_ = (TYPE *)out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
		ACCUMULATOR sum_ = 0;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			sum_ += (ACCUMULATOR)src_data_[index_to_offset(src->ndims, src->strides, idx_)];                                                                                                                                                                                                                                                                                                                                                                                                                       \
		} while (index_advance(src->ndims, src->dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
		out_data_[0] = (TYPE)sum_;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
	} while (0)

enum tensor_status tensor_sum_all(const struct tensor *src, struct tensor *out) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(src->dtype == out->dtype, TENSOR_ERR_DTYPE, "both tensors must have the same type, got source %d and out %d", (int)src->dtype, (int)out->dtype);
	CHECK_OR_RETURN_STATUS(out->ndims == 2 && out->dims[0] == 1 && out->dims[1] == 1, TENSOR_ERR_SHAPE, "output tensor must be [1, 1], got %zu dims", out->ndims);

	switch (src->dtype) {
	case DATA_TYPE_FLOAT32:
		SUM_ALL_LOOP(float, double); /* use double accumulator, no precision loss over long sums */
		break;
	case DATA_TYPE_INT64:
		SUM_ALL_LOOP(int64_t, int64_t); /* integers stay exact in their own type */
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "sum_all does not support data type %d", (int)src->dtype);
	}
	return TENSOR_OK;
}

#undef SUM_ALL_LOOP

// return the value of a [1, 1, 1] - single element tensor of any dimension
enum tensor_status tensor_item_f32(const struct tensor *src, float *value) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(src->dtype == DATA_TYPE_FLOAT32, TENSOR_ERR_DTYPE, "source tensor data type must be float(32bits)");
	CHECK_OR_RETURN_STATUS(value != NULL, TENSOR_ERR_ARGUMENT, "value to write to is set to NULL");

	for (size_t i = src->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(src->dims[i] == 1, TENSOR_ERR_SHAPE, "source tensor packs more than a single element, has more than 1 dimension at %zu dim with value as %zu", i, src->dims[i]);
	}
	float *src_data_ptr = tensor_f32(src);
	*value = *src_data_ptr;
	return TENSOR_OK;
}

// return the value of a [1, 1, 1] - single element tensor of any dimension
enum tensor_status tensor_item_i64(const struct tensor *src, int64_t *value) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(src->dtype == DATA_TYPE_INT64, TENSOR_ERR_DTYPE, "source tensor data type must be int64_t(64bits)");
	CHECK_OR_RETURN_STATUS(value != NULL, TENSOR_ERR_ARGUMENT, "value to write to is set to NULL");

	for (size_t i = src->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(src->dims[i] == 1, TENSOR_ERR_SHAPE, "source tensor packs more than a single element, has more than 1 dimension at %zu dim with value as %zu", i, src->dims[i]);
	}
	int64_t *src_data_ptr = tensor_i64(src);
	*value = *src_data_ptr;
	return TENSOR_OK;
}

// return the value of a [1, 1, 1] - single element tensor of any dimension
enum tensor_status tensor_item_u8(const struct tensor *src, uint8_t *value) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(src->dtype == DATA_TYPE_UINT8, TENSOR_ERR_DTYPE, "source tensor data type must be uint8_t(8bits)");
	CHECK_OR_RETURN_STATUS(value != NULL, TENSOR_ERR_ARGUMENT, "value to write to is set to NULL");

	for (size_t i = src->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(src->dims[i] == 1, TENSOR_ERR_SHAPE, "source tensor packs more than a single element, has more than 1 dimension at %zu dim with value as %zu", i, src->dims[i]);
	}
	uint8_t *src_data_ptr = tensor_u8(src);
	*value = *src_data_ptr;
	return TENSOR_OK;
}

enum tensor_status tensor_relu(const struct tensor *src, struct tensor *out) { return tensor_unary_op(src, out, TENSOR_UNARY_OP_RELU); }

#define RELU_BACKWARD_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *input_data_ = (const TYPE *)input->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
		const TYPE *grad_out_data_ = (const TYPE *)grad_out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                             \
		TYPE *grad_in_data_ = (TYPE *)grad_in->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			const TYPE x_ = input_data_[index_to_offset(input->ndims, input->strides, idx_)];                                                                                                                                                                                                                                                                                                                                                                                                                      \
			if (x_ > (TYPE)0) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
				grad_in_data_[index_to_offset(grad_in->ndims, grad_in->strides, idx_)] += grad_out_data_[index_to_offset(grad_out->ndims, grad_out->strides, idx_)];                                                                                                                                                                                                                                                                                                                                               \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
		} while (index_advance(input->ndims, input->dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
	} while (0)

// grad_out means the gradient coming in, the grad_in means what we calculate to send back, so it maintains the src, out order - grad_in += grad_out wherever input > 0
enum tensor_status tensor_relu_backward_add_to(const struct tensor *input, const struct tensor *grad_out, struct tensor *grad_in) {
	CHECK_OR_RETURN_STATUS(input != NULL, TENSOR_ERR_ARGUMENT, "input tensor set to NULL");
	CHECK_OR_RETURN_STATUS(grad_out != NULL, TENSOR_ERR_ARGUMENT, "gradient of the output set to NULL");
	CHECK_OR_RETURN_STATUS(grad_in != NULL, TENSOR_ERR_ARGUMENT, "gradient of the input set to NULL");
	CHECK_OR_RETURN_STATUS(input->dtype == grad_out->dtype && input->dtype == grad_in->dtype, TENSOR_ERR_DTYPE, "input and both gradients must have the same type");
	CHECK_OR_RETURN_STATUS(input->ndims == grad_out->ndims && input->ndims == grad_in->ndims, TENSOR_ERR_SHAPE, "input and both gradients must have the same number of dimensions");
	for (size_t i = input->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(input->dims[i] == grad_out->dims[i] && input->dims[i] == grad_in->dims[i], TENSOR_ERR_SHAPE, "shapes differ at dimension %zu: input %zu, gradient of the output %zu, gradient of the input %zu", i, input->dims[i], grad_out->dims[i], grad_in->dims[i]);
		CHECK_OR_RETURN_STATUS(grad_in->strides[i] != 0, TENSOR_ERR_LAYOUT, "gradient of the input is an expanded view, cannot write to it");
	}

	switch (input->dtype) {
	case DATA_TYPE_FLOAT32:
		RELU_BACKWARD_LOOP(float);
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "relu backward needs a floating type, got %d", (int)input->dtype);
	}
	return TENSOR_OK;
}

#undef RELU_BACKWARD_LOOP

enum tensor_status tensor_tanh(const struct tensor *src, struct tensor *out) { return tensor_unary_op(src, out, TENSOR_UNARY_OP_TANH); }

#define TANH_BACKWARD_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *output_data_ = (const TYPE *)output->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
		const TYPE *grad_out_data_ = (const TYPE *)grad_out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                             \
		TYPE *grad_in_data_ = (TYPE *)grad_in->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			const TYPE y_ = output_data_[index_to_offset(output->ndims, output->strides, idx_)];                                                                                                                                                                                                                                                                                                                                                                                                                   \
			grad_in_data_[index_to_offset(grad_in->ndims, grad_in->strides, idx_)] += grad_out_data_[index_to_offset(grad_out->ndims, grad_out->strides, idx_)] * ((TYPE)1 - y_ * y_);                                                                                                                                                                                                                                                                                                                             \
		} while (index_advance(output->ndims, output->dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                \
	} while (0)

// grad_out means the gradient coming in, the grad_in means what we calculate to send back - grad_in += grad_out * (1 - output^2), using tanh own output
enum tensor_status tensor_tanh_backward_add_to(const struct tensor *output, const struct tensor *grad_out, struct tensor *grad_in) {
	CHECK_OR_RETURN_STATUS(output != NULL, TENSOR_ERR_ARGUMENT, "output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(grad_out != NULL, TENSOR_ERR_ARGUMENT, "gradient of the output set to NULL");
	CHECK_OR_RETURN_STATUS(grad_in != NULL, TENSOR_ERR_ARGUMENT, "gradient of the input set to NULL");
	CHECK_OR_RETURN_STATUS(output->dtype == grad_out->dtype && output->dtype == grad_in->dtype, TENSOR_ERR_DTYPE, "output and both gradients must have the same type");
	CHECK_OR_RETURN_STATUS(output->ndims == grad_out->ndims && output->ndims == grad_in->ndims, TENSOR_ERR_SHAPE, "output and both gradients must have the same number of dimensions");
	for (size_t i = output->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(output->dims[i] == grad_out->dims[i] && output->dims[i] == grad_in->dims[i], TENSOR_ERR_SHAPE, "shapes differ at dimension %zu: output %zu, gradient of the output %zu, gradient of the input %zu", i, output->dims[i], grad_out->dims[i], grad_in->dims[i]);
		CHECK_OR_RETURN_STATUS(grad_in->strides[i] != 0, TENSOR_ERR_LAYOUT, "gradient of the input is an expanded view, cannot write to it");
	}

	switch (output->dtype) {
	case DATA_TYPE_FLOAT32:
		TANH_BACKWARD_LOOP(float);
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "tanh backward needs a floating type, got %d", (int)output->dtype);
	}
	return TENSOR_OK;
}

#undef TANH_BACKWARD_LOOP

enum tensor_status tensor_sigmoid(const struct tensor *src, struct tensor *out) { return tensor_unary_op(src, out, TENSOR_UNARY_OP_SIGMOID); }

#define SIGMOID_BACKWARD_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *output_data_ = (const TYPE *)output->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
		const TYPE *grad_out_data_ = (const TYPE *)grad_out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                             \
		TYPE *grad_in_data_ = (TYPE *)grad_in->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			const TYPE y_ = output_data_[index_to_offset(output->ndims, output->strides, idx_)];                                                                                                                                                                                                                                                                                                                                                                                                                   \
			grad_in_data_[index_to_offset(grad_in->ndims, grad_in->strides, idx_)] += grad_out_data_[index_to_offset(grad_out->ndims, grad_out->strides, idx_)] * ((y_) * ((TYPE)1 - (y_)));                                                                                                                                                                                                                                                                                                                       \
		} while (index_advance(output->ndims, output->dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                \
	} while (0)

// grad_out means the gradient coming in, the grad_in means what we calculate to send back - grad_in += grad_out * (output * (1 - output)), using sigmoid's own output
enum tensor_status tensor_sigmoid_backward_add_to(const struct tensor *output, const struct tensor *grad_out, struct tensor *grad_in) {
	CHECK_OR_RETURN_STATUS(output != NULL, TENSOR_ERR_ARGUMENT, "output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(grad_out != NULL, TENSOR_ERR_ARGUMENT, "gradient of the output set to NULL");
	CHECK_OR_RETURN_STATUS(grad_in != NULL, TENSOR_ERR_ARGUMENT, "gradient of the input set to NULL");
	CHECK_OR_RETURN_STATUS(output->dtype == grad_out->dtype && output->dtype == grad_in->dtype, TENSOR_ERR_DTYPE, "output and both gradients must have the same type");
	CHECK_OR_RETURN_STATUS(output->ndims == grad_out->ndims && output->ndims == grad_in->ndims, TENSOR_ERR_SHAPE, "output and both gradients must have the same number of dimensions");
	for (size_t i = output->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(output->dims[i] == grad_out->dims[i] && output->dims[i] == grad_in->dims[i], TENSOR_ERR_SHAPE, "shapes differ at dimension %zu: output %zu, gradient of the output %zu, gradient of the input %zu", i, output->dims[i], grad_out->dims[i], grad_in->dims[i]);
		CHECK_OR_RETURN_STATUS(grad_in->strides[i] != 0, TENSOR_ERR_LAYOUT, "gradient of the input is an expanded view, cannot write to it");
	}

	switch (output->dtype) {
	case DATA_TYPE_FLOAT32:
		SIGMOID_BACKWARD_LOOP(float);
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "sigmoid backward needs a floating type, got %d", (int)output->dtype);
	}
	return TENSOR_OK;
}

#undef SIGMOID_BACKWARD_LOOP

#define MSE_LOOP(TYPE, ACCUMULATOR)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *prediction_data_ = (const TYPE *)prediction->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                         \
		const TYPE *target_data_ = (const TYPE *)target->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
		TYPE *loss_data_ = (TYPE *)loss_out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                             \
		ACCUMULATOR sum_of_squares_ = 0;                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			const ACCUMULATOR difference_ = (ACCUMULATOR)prediction_data_[index_to_offset(prediction->ndims, prediction->strides, idx_)] - (ACCUMULATOR)target_data_[index_to_offset(target->ndims, target->strides, idx_)];                                                                                                                                                                                                                                                                                       \
			sum_of_squares_ += difference_ * difference_;                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
		} while (index_advance(prediction->ndims, prediction->dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                        \
		loss_data_[0] = (TYPE)(sum_of_squares_ / (ACCUMULATOR)prediction->n_elements);                                                                                                                                                                                                                                                                                                                                                                                                                             \
	} while (0)

enum tensor_status tensor_mse(const struct tensor *prediction, const struct tensor *target, struct tensor *loss_out) {
	CHECK_OR_RETURN_STATUS(prediction != NULL, TENSOR_ERR_ARGUMENT, "prediction tensor set to NULL");
	CHECK_OR_RETURN_STATUS(target != NULL, TENSOR_ERR_ARGUMENT, "target tensor set to NULL");
	CHECK_OR_RETURN_STATUS(loss_out != NULL, TENSOR_ERR_ARGUMENT, "loss output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(prediction->dtype == target->dtype && prediction->dtype == loss_out->dtype, TENSOR_ERR_DTYPE, "prediction, target and loss must have the same type");
	CHECK_OR_RETURN_STATUS(prediction->ndims == target->ndims, TENSOR_ERR_SHAPE, "prediction (%zu dims) and target (%zu dims) differ", prediction->ndims, target->ndims);
	for (size_t i = prediction->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(prediction->dims[i] == target->dims[i], TENSOR_ERR_SHAPE, "prediction and target differ at dimension %zu: %zu vs %zu", i, prediction->dims[i], target->dims[i]);
	}
	CHECK_OR_RETURN_STATUS(loss_out->ndims == 2 && loss_out->dims[0] == 1 && loss_out->dims[1] == 1, TENSOR_ERR_SHAPE, "loss output must be [1, 1], got %zu dims", loss_out->ndims);

	switch (prediction->dtype) {
	case DATA_TYPE_FLOAT32:
		MSE_LOOP(float, double);
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "mse needs a floating type, got %d", (int)prediction->dtype);
	}
	return TENSOR_OK;
}

#undef MSE_LOOP

#define MSE_BACKWARD_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *input_data_ = (const TYPE *)input->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
		const TYPE *target_data_ = (const TYPE *)target->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
		const TYPE *grad_out_data_ = (const TYPE *)grad_out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                             \
		TYPE *grad_in_data_ = (TYPE *)grad_in->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE scale_ = grad_out_data_[0] * (TYPE)2 / (TYPE)input->n_elements;                                                                                                                                                                                                                                                                                                                                                                                                                                 \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			const TYPE difference_ = input_data_[index_to_offset(input->ndims, input->strides, idx_)] - target_data_[index_to_offset(target->ndims, target->strides, idx_)];                                                                                                                                                                                                                                                                                                                                       \
			grad_in_data_[index_to_offset(grad_in->ndims, grad_in->strides, idx_)] += scale_ * difference_;                                                                                                                                                                                                                                                                                                                                                                                                        \
		} while (index_advance(input->ndims, input->dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
	} while (0)

// grad_in += grad_out * 2 * (input - target) / n, - grad_out is the [1, 1] gradient of the loss basically the mean of the squared differences, as a [1, 1] tensor
enum tensor_status tensor_mse_backward_add_to(const struct tensor *input, const struct tensor *target, const struct tensor *grad_out, struct tensor *grad_in) {
	CHECK_OR_RETURN_STATUS(input != NULL, TENSOR_ERR_ARGUMENT, "input (prediction) tensor set to NULL");
	CHECK_OR_RETURN_STATUS(target != NULL, TENSOR_ERR_ARGUMENT, "target tensor set to NULL");
	CHECK_OR_RETURN_STATUS(grad_out != NULL, TENSOR_ERR_ARGUMENT, "gradient of the output set to NULL");
	CHECK_OR_RETURN_STATUS(grad_in != NULL, TENSOR_ERR_ARGUMENT, "gradient of the input set to NULL");
	CHECK_OR_RETURN_STATUS(input->dtype == target->dtype && input->dtype == grad_out->dtype && input->dtype == grad_in->dtype, TENSOR_ERR_DTYPE, "input, target and both gradients must have the same type");
	CHECK_OR_RETURN_STATUS(grad_out->ndims == 2 && grad_out->dims[0] == 1 && grad_out->dims[1] == 1, TENSOR_ERR_SHAPE, "gradient of the output must be [1, 1], got %zu dims", grad_out->ndims);
	CHECK_OR_RETURN_STATUS(input->ndims == target->ndims && input->ndims == grad_in->ndims, TENSOR_ERR_SHAPE, "input, target and the gradient of the input must have the same number of dimensions");
	for (size_t i = input->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(input->dims[i] == target->dims[i] && input->dims[i] == grad_in->dims[i], TENSOR_ERR_SHAPE, "shapes differ at dimension %zu: input %zu, target %zu, gradient of the input %zu", i, input->dims[i], target->dims[i], grad_in->dims[i]);
		CHECK_OR_RETURN_STATUS(grad_in->strides[i] != 0, TENSOR_ERR_LAYOUT, "gradient of the input is an expanded view, cannot write to it");
	}

	switch (input->dtype) {
	case DATA_TYPE_FLOAT32:
		MSE_BACKWARD_LOOP(float);
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "mse backward needs a floating type, got %d", (int)input->dtype);
	}
	return TENSOR_OK;
}

#undef MSE_BACKWARD_LOOP

#define SOFTMAX_CE_HARD_LOOP(TYPE, ACCUMULATOR)                                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *logits_data_ = (const TYPE *)logits->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
		const int64_t *labels_data_ = (const int64_t *)labels->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		TYPE *loss_data_ = (TYPE *)loss_out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                             \
		TYPE *probabilities_data_ = (probabilities_saved != NULL) ? (TYPE *)probabilities_saved->data_ptr : NULL;                                                                                                                                                                                                                                                                                                                                                                                                  \
		const size_t column_stride_ = logits->strides[1];                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
		ACCUMULATOR loss_ = 0;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
		for (size_t i_ = 0; i_ < n_labels; i_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
			const TYPE *row_ = logits_data_ + i_ * logits->strides[0];                                                                                                                                                                                                                                                                                                                                                                                                                                             \
			TYPE max_ = row_[0];                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
			for (size_t j_ = 1; j_ < n_classes; j_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
				if (row_[j_ * column_stride_] > max_) {                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
					max_ = row_[j_ * column_stride_];                                                                                                                                                                                                                                                                                                                                                                                                                                                              \
				}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			TYPE sum_ = 0;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         \
			for (size_t j_ = 0; j_ < n_classes; j_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
				sum_ += exp(row_[j_ * column_stride_] - max_);                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			const TYPE log_sum_exp_ = log(sum_);                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
			if (probabilities_data_ != NULL) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
				TYPE *probabilities_row_ = probabilities_data_ + i_ * probabilities_saved->strides[0];                                                                                                                                                                                                                                                                                                                                                                                                             \
				for (size_t j_ = 0; j_ < n_classes; j_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                        \
					probabilities_row_[j_ * probabilities_saved->strides[1]] = exp(row_[j_ * column_stride_] - max_) / sum_;                                                                                                                                                                                                                                                                                                                                                                                       \
				}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			/* loss for one row = -(z[label] - max - log_sum_exp) */                                                                                                                                                                                                                                                                                                                                                                                                                                               \
			const size_t label_ = (size_t)labels_data_[i_ * labels->strides[0]];                                                                                                                                                                                                                                                                                                                                                                                                                                   \
			loss_ += -((ACCUMULATOR)row_[label_ * column_stride_] - (ACCUMULATOR)max_ - (ACCUMULATOR)log_sum_exp_);                                                                                                                                                                                                                                                                                                                                                                                                \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
		loss_data_[0] = (TYPE)(loss_ / (ACCUMULATOR)n_labels);                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	} while (0)

/* labels: int64 [N, 1]; logits: [N, C]; loss_out: [1, 1]; probabilities_saved: [N, C] or NULL */
enum tensor_status tensor_softmax_cross_entropy_hard_labels(const struct tensor *logits, const struct tensor *labels, struct tensor *loss_out, struct tensor *probabilities_saved) {
	CHECK_OR_RETURN_STATUS(logits != NULL, TENSOR_ERR_ARGUMENT, "logits tensor set to NULL");
	CHECK_OR_RETURN_STATUS(labels != NULL, TENSOR_ERR_ARGUMENT, "labels set to NULL");
	CHECK_OR_RETURN_STATUS(loss_out != NULL, TENSOR_ERR_ARGUMENT, "loss output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(tensor_data_type_is_floating(logits->dtype), TENSOR_ERR_DTYPE, "logits must have a floating type, got %d", (int)logits->dtype);
	CHECK_OR_RETURN_STATUS(labels->dtype == DATA_TYPE_INT64, TENSOR_ERR_DTYPE, "labels must be int64, got %d", (int)labels->dtype);
	CHECK_OR_RETURN_STATUS(loss_out->dtype == logits->dtype, TENSOR_ERR_DTYPE, "loss output must have the same type as the logits");
	CHECK_OR_RETURN_STATUS(logits->ndims == 2, TENSOR_ERR_SHAPE, "logits must be [N, C], got %zu dims", logits->ndims);

	const size_t n_labels = logits->dims[0];
	const size_t n_classes = logits->dims[1];

	CHECK_OR_RETURN_STATUS(labels->ndims == 2 && labels->dims[0] == n_labels && labels->dims[1] == 1, TENSOR_ERR_SHAPE, "labels must be [%zu, 1]", n_labels);
	CHECK_OR_RETURN_STATUS(loss_out->ndims == 2 && loss_out->dims[0] == 1 && loss_out->dims[1] == 1, TENSOR_ERR_SHAPE, "loss output must be [1, 1]");
	if (probabilities_saved != NULL) {
		CHECK_OR_RETURN_STATUS(probabilities_saved->dtype == logits->dtype, TENSOR_ERR_DTYPE, "probabilities_saved must have the same type as the logits");
		CHECK_OR_RETURN_STATUS(probabilities_saved->ndims == 2 && probabilities_saved->dims[0] == n_labels && probabilities_saved->dims[1] == n_classes, TENSOR_ERR_SHAPE, "probabilities_saved must be [%zu, %zu]", n_labels, n_classes);
		CHECK_OR_RETURN_STATUS(probabilities_saved->strides[0] != 0 && probabilities_saved->strides[1] != 0, TENSOR_ERR_LAYOUT, "probabilities_saved is an expanded view, cannot write to it");
	}

	/* every label checked before anything is written */
	const int64_t *labels_data = (const int64_t *)labels->data_ptr;
	for (size_t i = 0; i < n_labels; i++) {
		const int64_t label = labels_data[i * labels->strides[0]];
		CHECK_OR_RETURN_STATUS(label >= 0 && (uint64_t)label < n_classes, TENSOR_ERR_ARGUMENT, "label %zu is %lld, must be in [0, %zu)", i, (long long)label, n_classes);
	}

	switch (logits->dtype) {
	case DATA_TYPE_FLOAT32:
		SOFTMAX_CE_HARD_LOOP(float, double);
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "softmax cross-entropy needs a floating type, got %d", (int)logits->dtype);
	}
	return TENSOR_OK;
}

#undef SOFTMAX_CE_HARD_LOOP

#define SOFTMAX_CE_HARD_BACKWARD_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                        \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *probabilities_data_ = (const TYPE *)probabilities_saved->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                             \
		const int64_t *labels_data_ = (const int64_t *)labels->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *grad_out_data_ = (const TYPE *)grad_out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                             \
		TYPE *grad_in_data_ = (TYPE *)grad_in->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		/* grad_in += grad_out * (p - one_hot(label)) / N */                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		const TYPE scale_ = grad_out_data_[0] / (TYPE)n_labels;                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
		for (size_t i_ = 0; i_ < n_labels; i_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
			const TYPE *probabilities_row_ = probabilities_data_ + i_ * probabilities_saved->strides[0];                                                                                                                                                                                                                                                                                                                                                                                                           \
			TYPE *grad_row_ = grad_in_data_ + i_ * grad_in->strides[0];                                                                                                                                                                                                                                                                                                                                                                                                                                            \
			const size_t label_ = (size_t)labels_data_[i_ * labels->strides[0]];                                                                                                                                                                                                                                                                                                                                                                                                                                   \
			for (size_t j_ = 0; j_ < n_classes; j_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
				const TYPE target_ = (j_ == label_) ? (TYPE)1 : (TYPE)0;                                                                                                                                                                                                                                                                                                                                                                                                                                           \
				grad_row_[j_ * grad_in->strides[1]] += scale_ * (probabilities_row_[j_ * probabilities_saved->strides[1]] - target_);                                                                                                                                                                                                                                                                                                                                                                              \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
	} while (0)

// labels: int64 [N, 1], probabilities_saved, grad_in: [N, C], grad_out: [1, 1], assumes the mean reduction of the forward pass
enum tensor_status tensor_softmax_cross_entropy_hard_labels_backward_add_to(const struct tensor *probabilities_saved, const struct tensor *labels, const struct tensor *grad_out, struct tensor *grad_in) {
	CHECK_OR_RETURN_STATUS(probabilities_saved != NULL, TENSOR_ERR_ARGUMENT, "saved probabilities set to NULL");
	CHECK_OR_RETURN_STATUS(labels != NULL, TENSOR_ERR_ARGUMENT, "labels set to NULL");
	CHECK_OR_RETURN_STATUS(grad_out != NULL, TENSOR_ERR_ARGUMENT, "gradient of the output set to NULL");
	CHECK_OR_RETURN_STATUS(grad_in != NULL, TENSOR_ERR_ARGUMENT, "gradient of the input set to NULL");
	CHECK_OR_RETURN_STATUS(tensor_data_type_is_floating(probabilities_saved->dtype), TENSOR_ERR_DTYPE, "saved probabilities must have a floating type, got %d", (int)probabilities_saved->dtype);
	CHECK_OR_RETURN_STATUS(labels->dtype == DATA_TYPE_INT64, TENSOR_ERR_DTYPE, "labels must be int64, got %d", (int)labels->dtype);
	CHECK_OR_RETURN_STATUS(grad_out->dtype == probabilities_saved->dtype && grad_in->dtype == probabilities_saved->dtype, TENSOR_ERR_DTYPE, "both gradients must have the same type as the saved probabilities");
	CHECK_OR_RETURN_STATUS(probabilities_saved->ndims == 2, TENSOR_ERR_SHAPE, "saved probabilities must be [N, C], got %zu dims", probabilities_saved->ndims);

	const size_t n_labels = probabilities_saved->dims[0];
	const size_t n_classes = probabilities_saved->dims[1];

	CHECK_OR_RETURN_STATUS(labels->ndims == 2 && labels->dims[0] == n_labels && labels->dims[1] == 1, TENSOR_ERR_SHAPE, "labels must be [%zu, 1]", n_labels);
	CHECK_OR_RETURN_STATUS(grad_out->ndims == 2 && grad_out->dims[0] == 1 && grad_out->dims[1] == 1, TENSOR_ERR_SHAPE, "gradient of the output must be [1, 1]");
	CHECK_OR_RETURN_STATUS(grad_in->ndims == 2 && grad_in->dims[0] == n_labels && grad_in->dims[1] == n_classes, TENSOR_ERR_SHAPE, "gradient of the input must be [%zu, %zu]", n_labels, n_classes);
	CHECK_OR_RETURN_STATUS(grad_in->strides[0] != 0 && grad_in->strides[1] != 0, TENSOR_ERR_LAYOUT, "gradient of the input is an expanded view, cannot write to it");

	const int64_t *labels_data = (const int64_t *)labels->data_ptr;
	for (size_t i = 0; i < n_labels; i++) {
		const int64_t label = labels_data[i * labels->strides[0]];
		CHECK_OR_RETURN_STATUS(label >= 0 && (uint64_t)label < n_classes, TENSOR_ERR_ARGUMENT, "label %zu is %lld, must be in [0, %zu)", i, (long long)label, n_classes);
	}

	switch (probabilities_saved->dtype) {
	case DATA_TYPE_FLOAT32:
		SOFTMAX_CE_HARD_BACKWARD_LOOP(float);
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "softmax cross-entropy backward needs a floating type, got %d", (int)probabilities_saved->dtype);
	}
	return TENSOR_OK;
}

#undef SOFTMAX_CE_HARD_BACKWARD_LOOP

// every target row must be >= 0 and sum to 1 (within 1e-4)
#define SOFT_TARGETS_VALIDATE(TYPE, ACCUMULATOR)                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *targets_data_ = (const TYPE *)targets->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		for (size_t i_ = 0; i_ < n_labels; i_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
			ACCUMULATOR row_sum_ = 0;                                                                                                                                                                                                                                                                                                                                                                                                                                                                              \
			for (size_t j_ = 0; j_ < n_classes; j_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
				const TYPE t_ = targets_data_[i_ * targets->strides[0] + j_ * targets->strides[1]];                                                                                                                                                                                                                                                                                                                                                                                                                \
				CHECK_OR_RETURN_STATUS(t_ >= (TYPE)0, TENSOR_ERR_ARGUMENT, "target row %zu column %zu is negative (%g)", i_, j_, (double)t_);                                                                                                                                                                                                                                                                                                                                                                      \
				row_sum_ += (ACCUMULATOR)t_;                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			CHECK_OR_RETURN_STATUS(fabs((double)row_sum_ - 1.0) <= 1e-4, TENSOR_ERR_ARGUMENT, "target row %zu sums to %g, expected 1 (within 1e-4)", i_, (double)row_sum_);                                                                                                                                                                                                                                                                                                                                        \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
	} while (0)

#define SOFTMAX_CE_SOFT_LOOP(TYPE, ACCUMULATOR)                                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *logits_data_ = (const TYPE *)logits->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
		const TYPE *targets_data_ = (const TYPE *)targets->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		TYPE *loss_data_ = (TYPE *)loss_out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                             \
		TYPE *probabilities_data_ = (probabilities_saved != NULL) ? (TYPE *)probabilities_saved->data_ptr : NULL;                                                                                                                                                                                                                                                                                                                                                                                                  \
		const size_t column_stride_ = logits->strides[1];                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
		ACCUMULATOR loss_ = 0;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
		for (size_t i_ = 0; i_ < n_labels; i_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
			const TYPE *row_ = logits_data_ + i_ * logits->strides[0];                                                                                                                                                                                                                                                                                                                                                                                                                                             \
			const TYPE *target_row_ = targets_data_ + i_ * targets->strides[0];                                                                                                                                                                                                                                                                                                                                                                                                                                    \
			TYPE max_ = row_[0];                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
			for (size_t j_ = 1; j_ < n_classes; j_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
				if (row_[j_ * column_stride_] > max_) {                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
					max_ = row_[j_ * column_stride_];                                                                                                                                                                                                                                                                                                                                                                                                                                                              \
				}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			TYPE sum_ = 0;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         \
			for (size_t j_ = 0; j_ < n_classes; j_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
				sum_ += exp(row_[j_ * column_stride_] - max_);                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			const TYPE log_sum_exp_ = log(sum_);                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
			if (probabilities_data_ != NULL) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
				TYPE *probabilities_row_ = probabilities_data_ + i_ * probabilities_saved->strides[0];                                                                                                                                                                                                                                                                                                                                                                                                             \
				for (size_t j_ = 0; j_ < n_classes; j_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                        \
					probabilities_row_[j_ * probabilities_saved->strides[1]] = exp(row_[j_ * column_stride_] - max_) / sum_;                                                                                                                                                                                                                                                                                                                                                                                       \
				}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			/* loss for one row = -sum_j t[j] * (z[j] - max - log_sum_exp) */                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			for (size_t j_ = 0; j_ < n_classes; j_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
				const ACCUMULATOR log_probability_ = (ACCUMULATOR)row_[j_ * column_stride_] - (ACCUMULATOR)max_ - (ACCUMULATOR)log_sum_exp_;                                                                                                                                                                                                                                                                                                                                                                       \
				loss_ += -(ACCUMULATOR)target_row_[j_ * targets->strides[1]] * log_probability_;                                                                                                                                                                                                                                                                                                                                                                                                                   \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
		loss_data_[0] = (TYPE)(loss_ / (ACCUMULATOR)n_labels);                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	} while (0)

// this accepts soft labels - [N, C] tensor - N -> number of labels, and C -> number of classes
// assumes the class axis in 1 - if not use tensor_permutation and tensor_clone to make a new contiguous tensor
// so the intended shape of the logit tensor is 2D
// only provided reduction is the mean reduction method no other option to change it is given here
// targets: [N, C] rows of probabilities, logits: [N, C], loss_out: [1, 1], probabilities_saved: [N, C] or NULL
enum tensor_status tensor_softmax_cross_entropy_soft_labels(const struct tensor *logits, const struct tensor *targets, struct tensor *loss_out, struct tensor *probabilities_saved) {
	CHECK_OR_RETURN_STATUS(logits != NULL, TENSOR_ERR_ARGUMENT, "logits tensor set to NULL");
	CHECK_OR_RETURN_STATUS(targets != NULL, TENSOR_ERR_ARGUMENT, "targets tensor set to NULL");
	CHECK_OR_RETURN_STATUS(loss_out != NULL, TENSOR_ERR_ARGUMENT, "loss output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(tensor_data_type_is_floating(logits->dtype), TENSOR_ERR_DTYPE, "logits must have a floating type, got %d", (int)logits->dtype);
	CHECK_OR_RETURN_STATUS(targets->dtype == logits->dtype && loss_out->dtype == logits->dtype, TENSOR_ERR_DTYPE, "targets and loss output must have the same type as the logits");
	CHECK_OR_RETURN_STATUS(logits->ndims == 2, TENSOR_ERR_SHAPE, "logits must be [N, C], got %zu dims", logits->ndims);

	const size_t n_labels = logits->dims[0];
	const size_t n_classes = logits->dims[1];

	CHECK_OR_RETURN_STATUS(targets->ndims == 2 && targets->dims[0] == n_labels && targets->dims[1] == n_classes, TENSOR_ERR_SHAPE, "targets must be [%zu, %zu]", n_labels, n_classes);
	CHECK_OR_RETURN_STATUS(loss_out->ndims == 2 && loss_out->dims[0] == 1 && loss_out->dims[1] == 1, TENSOR_ERR_SHAPE, "loss output must be [1, 1]");
	if (probabilities_saved != NULL) {
		CHECK_OR_RETURN_STATUS(probabilities_saved->dtype == logits->dtype, TENSOR_ERR_DTYPE, "probabilities_saved must have the same type as the logits");
		CHECK_OR_RETURN_STATUS(probabilities_saved->ndims == 2 && probabilities_saved->dims[0] == n_labels && probabilities_saved->dims[1] == n_classes, TENSOR_ERR_SHAPE, "probabilities_saved must be [%zu, %zu]", n_labels, n_classes);
		CHECK_OR_RETURN_STATUS(probabilities_saved->strides[0] != 0 && probabilities_saved->strides[1] != 0, TENSOR_ERR_LAYOUT, "probabilities_saved is an expanded view, cannot write to it");
	}

	switch (logits->dtype) {
	case DATA_TYPE_FLOAT32:
		SOFT_TARGETS_VALIDATE(float, double);
		SOFTMAX_CE_SOFT_LOOP(float, double);
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "softmax cross-entropy needs a floating type, got %d", (int)logits->dtype);
	}
	return TENSOR_OK;
}

#undef SOFTMAX_CE_SOFT_LOOP

#define SOFTMAX_CE_SOFT_BACKWARD_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                        \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *probabilities_data_ = (const TYPE *)probabilities_saved->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                             \
		const TYPE *targets_data_ = (const TYPE *)targets->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		const TYPE *grad_out_data_ = (const TYPE *)grad_out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                             \
		TYPE *grad_in_data_ = (TYPE *)grad_in->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		/* grad_in += grad_out * (p - t) / N */                                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
		const TYPE scale_ = grad_out_data_[0] / (TYPE)n_labels;                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
		for (size_t i_ = 0; i_ < n_labels; i_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
			const TYPE *probabilities_row_ = probabilities_data_ + i_ * probabilities_saved->strides[0];                                                                                                                                                                                                                                                                                                                                                                                                           \
			const TYPE *target_row_ = targets_data_ + i_ * targets->strides[0];                                                                                                                                                                                                                                                                                                                                                                                                                                    \
			TYPE *grad_row_ = grad_in_data_ + i_ * grad_in->strides[0];                                                                                                                                                                                                                                                                                                                                                                                                                                            \
			for (size_t j_ = 0; j_ < n_classes; j_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
				grad_row_[j_ * grad_in->strides[1]] += scale_ * (probabilities_row_[j_ * probabilities_saved->strides[1]] - target_row_[j_ * targets->strides[1]]);                                                                                                                                                                                                                                                                                                                                                \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
	} while (0)

// this assumes the normalized probabilities, and mean reduction from it's respective forward function
enum tensor_status tensor_softmax_cross_entropy_soft_labels_backward_add_to(const struct tensor *probabilities_saved, const struct tensor *targets, const struct tensor *grad_out, struct tensor *grad_in) {
	CHECK_OR_RETURN_STATUS(probabilities_saved != NULL, TENSOR_ERR_ARGUMENT, "saved probabilities set to NULL");
	CHECK_OR_RETURN_STATUS(targets != NULL, TENSOR_ERR_ARGUMENT, "targets tensor set to NULL");
	CHECK_OR_RETURN_STATUS(grad_out != NULL, TENSOR_ERR_ARGUMENT, "gradient of the output set to NULL");
	CHECK_OR_RETURN_STATUS(grad_in != NULL, TENSOR_ERR_ARGUMENT, "gradient of the input set to NULL");
	CHECK_OR_RETURN_STATUS(tensor_data_type_is_floating(probabilities_saved->dtype), TENSOR_ERR_DTYPE, "saved probabilities must have a floating type, got %d", (int)probabilities_saved->dtype);
	CHECK_OR_RETURN_STATUS(targets->dtype == probabilities_saved->dtype && grad_out->dtype == probabilities_saved->dtype && grad_in->dtype == probabilities_saved->dtype, TENSOR_ERR_DTYPE, "targets and both gradients must have the same type as the saved probabilities");
	CHECK_OR_RETURN_STATUS(probabilities_saved->ndims == 2, TENSOR_ERR_SHAPE, "saved probabilities must be [N, C], got %zu dims", probabilities_saved->ndims);

	const size_t n_labels = probabilities_saved->dims[0];
	const size_t n_classes = probabilities_saved->dims[1];

	CHECK_OR_RETURN_STATUS(targets->ndims == 2 && targets->dims[0] == n_labels && targets->dims[1] == n_classes, TENSOR_ERR_SHAPE, "targets must be [%zu, %zu]", n_labels, n_classes);
	CHECK_OR_RETURN_STATUS(grad_out->ndims == 2 && grad_out->dims[0] == 1 && grad_out->dims[1] == 1, TENSOR_ERR_SHAPE, "gradient of the output must be [1, 1]");
	CHECK_OR_RETURN_STATUS(grad_in->ndims == 2 && grad_in->dims[0] == n_labels && grad_in->dims[1] == n_classes, TENSOR_ERR_SHAPE, "gradient of the input must be [%zu, %zu]", n_labels, n_classes);
	CHECK_OR_RETURN_STATUS(grad_in->strides[0] != 0 && grad_in->strides[1] != 0, TENSOR_ERR_LAYOUT, "gradient of the input is an expanded view, cannot write to it");

	switch (probabilities_saved->dtype) {
	case DATA_TYPE_FLOAT32:
		SOFT_TARGETS_VALIDATE(float, double); /* checks first: returns before anything is written */
		SOFTMAX_CE_SOFT_BACKWARD_LOOP(float);
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "softmax cross-entropy backward needs a floating type, got %d", (int)probabilities_saved->dtype);
	}
	return TENSOR_OK;
}

#undef SOFTMAX_CE_SOFT_BACKWARD_LOOP
#undef SOFT_TARGETS_VALIDATE

// NaN: a NaN logit makes its whole line NaN in the output
#define SOFTMAX_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *logits_data_ptr_ = (const TYPE *)logits->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                             \
		TYPE *out_data_ptr_ = (TYPE *)out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		size_t outer_dims_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                        \
		memcpy(outer_dims_, out->dims, sizeof(size_t) * out->ndims);                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		outer_dims_[axis] = 1;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			size_t line_idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			memcpy(line_idx_, idx_, sizeof(size_t) * logits->ndims);                                                                                                                                                                                                                                                                                                                                                                                                                                               \
			line_idx_[axis] = 0;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
			double max_ = logits_data_ptr_[index_to_offset(logits->ndims, logits->strides, line_idx_)];                                                                                                                                                                                                                                                                                                                                                                                                            \
			for (size_t i = 1; i < logits->dims[axis]; i++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
				line_idx_[axis] = i;                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
				size_t logits_offset_ = index_to_offset(logits->ndims, logits->strides, line_idx_);                                                                                                                                                                                                                                                                                                                                                                                                                \
				if (logits_data_ptr_[logits_offset_] > max_) {                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
					max_ = logits_data_ptr_[logits_offset_];                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
				}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			double exp_sum_ = 0.0;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
			memcpy(line_idx_, idx_, sizeof(size_t) * logits->ndims);                                                                                                                                                                                                                                                                                                                                                                                                                                               \
			for (size_t i = 0; i < logits->dims[axis]; i++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
				line_idx_[axis] = i;                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
				double ex_ = exp((double)logits_data_ptr_[index_to_offset(logits->ndims, logits->strides, line_idx_)] - max_);                                                                                                                                                                                                                                                                                                                                                                                     \
				out_data_ptr_[index_to_offset(out->ndims, out->strides, line_idx_)] = (TYPE)ex_;                                                                                                                                                                                                                                                                                                                                                                                                                   \
				exp_sum_ += ex_;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			memcpy(line_idx_, idx_, sizeof(size_t) * logits->ndims);                                                                                                                                                                                                                                                                                                                                                                                                                                               \
			for (size_t i = 0; i < logits->dims[axis]; i++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
				line_idx_[axis] = i;                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
				size_t out_offset_ = index_to_offset(out->ndims, out->strides, line_idx_);                                                                                                                                                                                                                                                                                                                                                                                                                         \
				out_data_ptr_[out_offset_] = (TYPE)(out_data_ptr_[out_offset_] / exp_sum_);                                                                                                                                                                                                                                                                                                                                                                                                                        \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
		} while (index_advance(out->ndims, outer_dims_, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
	} while (0)

enum tensor_status tensor_softmax(const struct tensor *logits, size_t axis, struct tensor *out) {
	CHECK_OR_RETURN_STATUS(logits != NULL, TENSOR_ERR_ARGUMENT, "logits tensor set to NULL");
	CHECK_OR_RETURN_STATUS(logits->ndims > axis, TENSOR_ERR_ARGUMENT, "axis must be less than the number of dimensions in logits tensor, got: %zu", axis);
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "out tensor set to NULL");
	CHECK_OR_RETURN_STATUS(tensor_data_type_is_floating(logits->dtype), TENSOR_ERR_DTYPE, "softmax require a floating dtype, got logit tensor with %d dtype", (int)logits->dtype);
	CHECK_OR_RETURN_STATUS(logits->dtype == out->dtype, TENSOR_ERR_DTYPE, "logits tensor and the output tensor have different data types, logit tensor: %d, output tensor: %d", (int)logits->dtype, (int)out->dtype);
	CHECK_OR_RETURN_STATUS(logits->ndims == out->ndims, TENSOR_ERR_SHAPE, "logits tensor and the output tensor have different number of dimensions, logit tensor: %zu, output tensor: %zu", logits->ndims, out->ndims);
	for (size_t i = 0; i < out->ndims; i++) {
		CHECK_OR_RETURN_STATUS(out->strides[i] != 0, TENSOR_ERR_LAYOUT, "output is an expanded view, cannot write to it");
		CHECK_OR_RETURN_STATUS(out->dims[i] == logits->dims[i], TENSOR_ERR_SHAPE, "logits tensor and output tensor have different values for dimension %zu, logits: %zu, output: %zu", i, logits->dims[i], out->dims[i]);
	}
	switch (logits->dtype) {
	case DATA_TYPE_FLOAT32:
		SOFTMAX_LOOP(float);
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "softmax needs a floating dtype, got %d", (int)logits->dtype);
	}

	return TENSOR_OK;
}

#undef SOFTMAX_LOOP

#define SOFTMAX_BACKWARD_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *probabilities_data_ptr_ = (const TYPE *)probabilities->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                               \
		const TYPE *grad_out_data_ptr_ = (const TYPE *)grad_out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                         \
		TYPE *grad_in_data_ptr_ = (TYPE *)grad_in->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		size_t outer_dims_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                        \
		memcpy(outer_dims_, grad_in->dims, sizeof(size_t) * grad_in->ndims);                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		outer_dims_[axis] = 1;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			size_t line_idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			double dot_ = 0.0;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
			memcpy(line_idx_, idx_, sizeof(size_t) * probabilities->ndims);                                                                                                                                                                                                                                                                                                                                                                                                                                        \
			for (size_t i = 0; i < probabilities->dims[axis]; i++) {                                                                                                                                                                                                                                                                                                                                                                                                                                               \
				line_idx_[axis] = i;                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
				dot_ += ((double)probabilities_data_ptr_[index_to_offset(probabilities->ndims, probabilities->strides, line_idx_)] * (double)grad_out_data_ptr_[index_to_offset(grad_out->ndims, grad_out->strides, line_idx_)]);                                                                                                                                                                                                                                                                                  \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			memcpy(line_idx_, idx_, sizeof(size_t) * probabilities->ndims);                                                                                                                                                                                                                                                                                                                                                                                                                                        \
			for (size_t i = 0; i < probabilities->dims[axis]; i++) {                                                                                                                                                                                                                                                                                                                                                                                                                                               \
				line_idx_[axis] = i;                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
				grad_in_data_ptr_[index_to_offset(grad_in->ndims, grad_in->strides, line_idx_)] += (TYPE)(probabilities_data_ptr_[index_to_offset(probabilities->ndims, probabilities->strides, line_idx_)] * (grad_out_data_ptr_[index_to_offset(grad_out->ndims, grad_out->strides, line_idx_)] - dot_));                                                                                                                                                                                                        \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
		} while (index_advance(grad_in->ndims, outer_dims_, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                \
	} while (0)

enum tensor_status tensor_softmax_backward_add_to(const struct tensor *probabilities, size_t axis, const struct tensor *grad_out, struct tensor *grad_in) {
	CHECK_OR_RETURN_STATUS(probabilities != NULL, TENSOR_ERR_ARGUMENT, "probabilities tensor set to NULL");
	CHECK_OR_RETURN_STATUS(probabilities->ndims > axis, TENSOR_ERR_ARGUMENT, "axis must be less than the number of dimensions in probabilities tensor, got: %zu", axis);
	CHECK_OR_RETURN_STATUS(grad_out != NULL, TENSOR_ERR_ARGUMENT, "tensor with the gradients of the output set to NULL");
	CHECK_OR_RETURN_STATUS(grad_in != NULL, TENSOR_ERR_ARGUMENT, "tensor with the gradients of the input set to NULL");
	CHECK_OR_RETURN_STATUS(tensor_data_type_is_floating(probabilities->dtype), TENSOR_ERR_DTYPE, "back pass of softmax require a floating dtype, got probabilities tensor with %d dtype", (int)probabilities->dtype);
	CHECK_OR_RETURN_STATUS(probabilities->ndims == grad_in->ndims && probabilities->ndims == grad_out->ndims, TENSOR_ERR_SHAPE, "tensor with the probabilities, upstream gradients and the gradients of the inputs should have the same number of dimensions, probabilities: %zu, grad_out: %zu, grad_in: %zu", probabilities->ndims, grad_out->ndims, grad_in->ndims);
	CHECK_OR_RETURN_STATUS(probabilities->dtype == grad_in->dtype && probabilities->dtype == grad_out->dtype, TENSOR_ERR_DTYPE, "tensor with the probabilities, upstream gradients and the gradients of the inputs should have the same datatype, probabilities: %d, grad_out: %d, grad_in: %d", (int)probabilities->dtype, (int)grad_out->dtype, (int)grad_in->dtype);
	for (size_t i = 0; i < grad_in->ndims; i++) {
		CHECK_OR_RETURN_STATUS(grad_in->strides[i] != 0, TENSOR_ERR_LAYOUT, "tensor with the gradients of the input is an expanded view, cannot write to it");
		CHECK_OR_RETURN_STATUS(probabilities->dims[i] == grad_in->dims[i] && probabilities->dims[i] == grad_out->dims[i], TENSOR_ERR_SHAPE, "tensor with the probabilities, upstream gradients and the gradients of the inputs should have the same size of dimensions in the %zu dimension, probabilities: %zu, grad_out: %zu, grad_in: %zu", i, probabilities->dims[i], grad_out->dims[i], grad_in->dims[i]);
	}
	switch (probabilities->dtype) {
	case DATA_TYPE_FLOAT32:
		SOFTMAX_BACKWARD_LOOP(float);
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "softmax needs a floating dtype, got %d", (int)probabilities->dtype);
	}
	return TENSOR_OK;
}

#undef SOFTMAX_BACKWARD_LOOP

#define ONE_HOT_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const int64_t *labels_data_ = (const int64_t *)labels->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		TYPE *out_data_ = (TYPE *)out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
		for (size_t i_ = 0; i_ < n_labels; i_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
			const size_t label_ = (size_t)labels_data_[i_ * labels->strides[0]];                                                                                                                                                                                                                                                                                                                                                                                                                                   \
			TYPE *out_row_ = out_data_ + i_ * out->strides[0];                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
			for (size_t j_ = 0; j_ < n_classes; j_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
				out_row_[j_ * out->strides[1]] = (j_ == label_) ? (TYPE)1 : (TYPE)0;                                                                                                                                                                                                                                                                                                                                                                                                                               \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
	} while (0)

// labels: int64 [N, 1], out: a floating [N, C] tensor, which receives 1 at each row's label and 0 elsewhere
enum tensor_status tensor_one_hot_encode(const struct tensor *labels, struct tensor *out) {
	CHECK_OR_RETURN_STATUS(labels != NULL, TENSOR_ERR_ARGUMENT, "labels set to NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(labels->dtype == DATA_TYPE_INT64, TENSOR_ERR_DTYPE, "labels must be int64, got %d", (int)labels->dtype);
	CHECK_OR_RETURN_STATUS(tensor_data_type_is_floating(out->dtype), TENSOR_ERR_DTYPE, "output must have a floating type, got %d", (int)out->dtype);
	CHECK_OR_RETURN_STATUS(out->ndims == 2, TENSOR_ERR_SHAPE, "output must be [N, C], got %zu dims", out->ndims);

	const size_t n_labels = out->dims[0];
	const size_t n_classes = out->dims[1];

	CHECK_OR_RETURN_STATUS(labels->ndims == 2 && labels->dims[0] == n_labels && labels->dims[1] == 1, TENSOR_ERR_SHAPE, "labels must be [%zu, 1]", n_labels);
	CHECK_OR_RETURN_STATUS(out->strides[0] != 0 && out->strides[1] != 0, TENSOR_ERR_LAYOUT, "output is an expanded view, cannot write to it");

	const int64_t *labels_data = (const int64_t *)labels->data_ptr;
	for (size_t i = 0; i < n_labels; i++) {
		const int64_t label = labels_data[i * labels->strides[0]];
		CHECK_OR_RETURN_STATUS(label >= 0 && (uint64_t)label < n_classes, TENSOR_ERR_ARGUMENT, "label %zu is %lld, must be in [0, %zu)", i, (long long)label, n_classes);
	}

	switch (out->dtype) {
	case DATA_TYPE_FLOAT32:
		ONE_HOT_LOOP(float);
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "one-hot output needs a floating type, got %d", (int)out->dtype);
	}
	return TENSOR_OK;
}

#undef ONE_HOT_LOOP

#define ARGMAX_ALONG_AXIS_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *src_data_ = (const TYPE *)src->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		int64_t *out_data_ = (int64_t *)out->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                             \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			const size_t start_ = index_to_offset(src->ndims, src->strides, idx_);                                                                                                                                                                                                                                                                                                                                                                                                                                 \
			TYPE max_value_ = src_data_[start_];                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
			size_t max_index_ = 0;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
			for (size_t i_ = 1; i_ < src->dims[axis]; i_++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
				const TYPE value_ = src_data_[start_ + i_ * src->strides[axis]];                                                                                                                                                                                                                                                                                                                                                                                                                                   \
				if (value_ > max_value_) { /* strictly greater, the first occurrence wins ties */                                                                                                                                                                                                                                                                                                                                                                                                                  \
					max_value_ = value_;                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
					max_index_ = i_;                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
				}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			out_data_[index_to_offset(out->ndims, out->strides, idx_)] = (int64_t)max_index_;                                                                                                                                                                                                                                                                                                                                                                                                                      \
		} while (index_advance(src->ndims, line_dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
	} while (0)

// out -> int64, the same shape as src but with size 1 along `axis`, holds each line's position of its maximum
enum tensor_status tensor_argmax_along_axis(const struct tensor *src, size_t axis, struct tensor *out) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(out->dtype == DATA_TYPE_INT64, TENSOR_ERR_DTYPE, "output must be int64, got %d", (int)out->dtype);
	CHECK_OR_RETURN_STATUS(axis < src->ndims, TENSOR_ERR_ARGUMENT, "axis %zu is out of range for %zu dims", axis, src->ndims);
	CHECK_OR_RETURN_STATUS(out->ndims == src->ndims, TENSOR_ERR_SHAPE, "output has %zu dims, source has %zu", out->ndims, src->ndims);
	for (size_t i = 0; i < src->ndims; i++) {
		const size_t expected = (i == axis) ? 1 : src->dims[i];
		CHECK_OR_RETURN_STATUS(out->dims[i] == expected, TENSOR_ERR_SHAPE, "output dimension %zu is %zu, expected %zu", i, out->dims[i], expected);
		CHECK_OR_RETURN_STATUS(out->strides[i] != 0, TENSOR_ERR_LAYOUT, "output is an expanded view, cannot write to it");
	}

	/* visit the start of every line, the source's shape, set the dim of that axis to 1, so the operation assumes there is only one dimension there */
	size_t line_dims[MAX_DIMS] = {0};
	memcpy(line_dims, src->dims, src->ndims * sizeof(size_t));
	line_dims[axis] = 1;

	switch (src->dtype) {
	case DATA_TYPE_FLOAT32:
		ARGMAX_ALONG_AXIS_LOOP(float);
		break;
	case DATA_TYPE_INT64:
		ARGMAX_ALONG_AXIS_LOOP(int64_t);
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "argmax does not support data type %d", (int)src->dtype);
	}
	return TENSOR_OK;
}

#undef ARGMAX_ALONG_AXIS_LOOP

#define ARGMAX_GLOBAL_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *src_data_ = (const TYPE *)src->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		size_t position_ = 0;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
		size_t max_position_ = 0;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
		TYPE max_value_ = src_data_[0]; /* data_ptr points at the tensor's first element */                                                                                                                                                                                                                                                                                                                                                                                                                        \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			const TYPE value_ = src_data_[index_to_offset(src->ndims, src->strides, idx_)];                                                                                                                                                                                                                                                                                                                                                                                                                        \
			if (value_ > max_value_) { /* strictly greater: the first occurrence wins ties */                                                                                                                                                                                                                                                                                                                                                                                                                      \
				max_value_ = value_;                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
				max_position_ = position_;                                                                                                                                                                                                                                                                                                                                                                                                                                                                         \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			position_++;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		} while (index_advance(src->ndims, src->dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
		*index_out = max_position_;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                \
	} while (0)

// the position of the largest element, counted as if the tensor were flattened in row-major order
enum tensor_status tensor_argmax_global(const struct tensor *src, size_t *index_out) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(index_out != NULL, TENSOR_ERR_ARGUMENT, "index output set to NULL");

	switch (src->dtype) {
	case DATA_TYPE_FLOAT32:
		ARGMAX_GLOBAL_LOOP(float);
		break;
	case DATA_TYPE_INT64:
		ARGMAX_GLOBAL_LOOP(int64_t);
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "argmax does not support data type %d", (int)src->dtype);
	}
	return TENSOR_OK;
}

#undef ARGMAX_GLOBAL_LOOP

#define SGD_UPDATE_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		const TYPE *grad_data_ = (const TYPE *)grad->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
		TYPE *param_data_ = (TYPE *)param->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		const TYPE learning_rate_ = (TYPE)learning_rate;                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			param_data_[index_to_offset(param->ndims, param->strides, idx_)] -= learning_rate_ * grad_data_[index_to_offset(grad->ndims, grad->strides, idx_)];                                                                                                                                                                                                                                                                                                                                                    \
		} while (index_advance(param->ndims, param->dims, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
	} while (0)

// param -= learning_rate * grad, in place
enum tensor_status tensor_sgd_update(const struct tensor *grad, double learning_rate, struct tensor *param) {
	CHECK_OR_RETURN_STATUS(grad != NULL, TENSOR_ERR_ARGUMENT, "gradient tensor set to NULL");
	CHECK_OR_RETURN_STATUS(param != NULL, TENSOR_ERR_ARGUMENT, "parameter tensor set to NULL");
	CHECK_OR_RETURN_STATUS(isfinite(learning_rate) && learning_rate > 0.0f, TENSOR_ERR_ARGUMENT, "learning rate must be positive and finite, got %g", (double)learning_rate);
	CHECK_OR_RETURN_STATUS(tensor_data_type_is_floating(param->dtype), TENSOR_ERR_DTYPE, "parameters must have a floating type, got %d", (int)param->dtype);
	CHECK_OR_RETURN_STATUS(grad->dtype == param->dtype, TENSOR_ERR_DTYPE, "gradient and parameters must have the same type, got %d and %d", (int)grad->dtype, (int)param->dtype);
	CHECK_OR_RETURN_STATUS(param->ndims == grad->ndims, TENSOR_ERR_SHAPE, "gradient (%zu dims) and parameters (%zu dims) differ", grad->ndims, param->ndims);
	for (size_t i = 0; i < param->ndims; i++) {
		CHECK_OR_RETURN_STATUS(param->dims[i] == grad->dims[i], TENSOR_ERR_SHAPE, "gradient and parameters differ at dimension %zu: %zu vs %zu", i, grad->dims[i], param->dims[i]);
		CHECK_OR_RETURN_STATUS(param->strides[i] != 0, TENSOR_ERR_LAYOUT, "parameters are an expanded view, cannot write to them");
	}

	switch (param->dtype) {
	case DATA_TYPE_FLOAT32:
		SGD_UPDATE_LOOP(float);
		break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "sgd update needs a floating type, got %d", (int)param->dtype);
	}
	return TENSOR_OK;
}

#undef SGD_UPDATE_LOOP

enum tensor_status tensor_get_flat_f32(const struct tensor *t, size_t flat_index, float *value_out) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "input tensor set to NULL");
	CHECK_OR_RETURN_STATUS(value_out != NULL, TENSOR_ERR_ARGUMENT, "output value set to NULL");
	CHECK_OR_RETURN_STATUS(t->n_elements > flat_index, TENSOR_ERR_ARGUMENT, "input flat index is out of bounds, tensor has elements: %zu, index: %zu", t->n_elements, flat_index);
	CHECK_OR_RETURN_STATUS(t->dtype == DATA_TYPE_FLOAT32, TENSOR_ERR_DTYPE, "input tensor is of a different data type, required %d got: %d", (int)DATA_TYPE_FLOAT32, (int)t->dtype);
	size_t idx[MAX_DIMS] = {0};
	unroll_flat_index(flat_index, t->ndims, t->dims, idx);
	size_t offset = index_to_offset(t->ndims, t->strides, idx);
	float *data_ptr = tensor_f32(t);
	*value_out = data_ptr[offset];
	return TENSOR_OK;
}

enum tensor_status tensor_set_flat_f32(struct tensor *t, size_t flat_index, float value) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "input tensor set to NULL");
	CHECK_OR_RETURN_STATUS(t->dtype == DATA_TYPE_FLOAT32, TENSOR_ERR_DTYPE, "input tensor is of a different data type, required %d got: %d", (int)DATA_TYPE_FLOAT32, (int)t->dtype);
	CHECK_OR_RETURN_STATUS(t->n_elements > flat_index, TENSOR_ERR_ARGUMENT, "input flat index is out of bounds, tensor has elements: %zu, index: %zu", t->n_elements, flat_index);
	for (size_t i = 0; i < t->ndims; i++) {
		CHECK_OR_RETURN_STATUS(t->strides[i] != 0, TENSOR_ERR_LAYOUT, "tensor is an expanded view, cannot write to it");
	}
	size_t idx[MAX_DIMS] = {0};
	unroll_flat_index(flat_index, t->ndims, t->dims, idx);
	size_t offset = index_to_offset(t->ndims, t->strides, idx);
	float *data_ptr = tensor_f32(t);
	data_ptr[offset] = value;
	return TENSOR_OK;
}

enum tensor_status tensor_get_flat_i64(const struct tensor *t, size_t flat_index, int64_t *value_out) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "input tensor set to NULL");
	CHECK_OR_RETURN_STATUS(value_out != NULL, TENSOR_ERR_ARGUMENT, "output value set to NULL");
	CHECK_OR_RETURN_STATUS(t->dtype == DATA_TYPE_INT64, TENSOR_ERR_DTYPE, "input tensor is of a different data type, required %d got: %d", (int)DATA_TYPE_INT64, (int)t->dtype);
	CHECK_OR_RETURN_STATUS(t->n_elements > flat_index, TENSOR_ERR_ARGUMENT, "input flat index is out of bounds, tensor has elements: %zu, index: %zu", t->n_elements, flat_index);
	size_t idx[MAX_DIMS] = {0};
	unroll_flat_index(flat_index, t->ndims, t->dims, idx);
	size_t offset = index_to_offset(t->ndims, t->strides, idx);
	int64_t *data_ptr = tensor_i64(t);
	*value_out = data_ptr[offset];
	return TENSOR_OK;
}

enum tensor_status tensor_set_flat_i64(struct tensor *t, size_t flat_index, int64_t value) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "input tensor set to NULL");
	CHECK_OR_RETURN_STATUS(t->n_elements > flat_index, TENSOR_ERR_ARGUMENT, "input flat index is out of bounds, tensor has elements: %zu, index: %zu", t->n_elements, flat_index);
	CHECK_OR_RETURN_STATUS(t->dtype == DATA_TYPE_INT64, TENSOR_ERR_DTYPE, "input tensor is of a different data type, required %d got: %d", (int)DATA_TYPE_INT64, (int)t->dtype);
	for (size_t i = 0; i < t->ndims; i++) {
		CHECK_OR_RETURN_STATUS(t->strides[i] != 0, TENSOR_ERR_LAYOUT, "tensor is an expanded view, cannot write to it");
	}
	size_t idx[MAX_DIMS] = {0};
	unroll_flat_index(flat_index, t->ndims, t->dims, idx);
	size_t offset = index_to_offset(t->ndims, t->strides, idx);
	int64_t *data_ptr = tensor_i64(t);
	data_ptr[offset] = value;
	return TENSOR_OK;
}

enum tensor_status tensor_get_flat_u8(const struct tensor *t, size_t flat_index, uint8_t *value_out) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "input tensor set to NULL");
	CHECK_OR_RETURN_STATUS(value_out != NULL, TENSOR_ERR_ARGUMENT, "output value set to NULL");
	CHECK_OR_RETURN_STATUS(t->dtype == DATA_TYPE_UINT8, TENSOR_ERR_DTYPE, "input tensor is of a different data type, required %d got: %d", (int)DATA_TYPE_UINT8, (int)t->dtype);
	CHECK_OR_RETURN_STATUS(t->n_elements > flat_index, TENSOR_ERR_ARGUMENT, "input flat index is out of bounds, tensor has elements: %zu, index: %zu", t->n_elements, flat_index);
	size_t idx[MAX_DIMS] = {0};
	unroll_flat_index(flat_index, t->ndims, t->dims, idx);
	size_t offset = index_to_offset(t->ndims, t->strides, idx);
	uint8_t *data_ptr = tensor_u8(t);
	*value_out = data_ptr[offset];
	return TENSOR_OK;
}

enum tensor_status tensor_set_flat_u8(struct tensor *t, size_t flat_index, uint8_t value) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "input tensor set to NULL");
	CHECK_OR_RETURN_STATUS(t->n_elements > flat_index, TENSOR_ERR_ARGUMENT, "input flat index is out of bounds, tensor has elements: %zu, index: %zu", t->n_elements, flat_index);
	CHECK_OR_RETURN_STATUS(t->dtype == DATA_TYPE_UINT8, TENSOR_ERR_DTYPE, "input tensor is of a different data type, required %d got: %d", (int)DATA_TYPE_UINT8, (int)t->dtype);
	for (size_t i = 0; i < t->ndims; i++) {
		CHECK_OR_RETURN_STATUS(t->strides[i] != 0, TENSOR_ERR_LAYOUT, "tensor is an expanded view, cannot write to it");
	}
	size_t idx[MAX_DIMS] = {0};
	unroll_flat_index(flat_index, t->ndims, t->dims, idx);
	size_t offset = index_to_offset(t->ndims, t->strides, idx);
	uint8_t *data_ptr = tensor_u8(t);
	data_ptr[offset] = value;
	return TENSOR_OK;
}

enum tensor_status tensor_get_flat_as_f64(const struct tensor *t, size_t flat_index, double *value_out) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "input tensor set to NULL");
	CHECK_OR_RETURN_STATUS(value_out != NULL, TENSOR_ERR_ARGUMENT, "output value set to NULL");
	CHECK_OR_RETURN_STATUS(t->n_elements > flat_index, TENSOR_ERR_ARGUMENT, "input flat index is out of bounds, tensor has elements: %zu, index: %zu", t->n_elements, flat_index);
	size_t idx[MAX_DIMS] = {0};
	unroll_flat_index(flat_index, t->ndims, t->dims, idx);
	size_t offset = index_to_offset(t->ndims, t->strides, idx);
	switch (t->dtype) {
	case DATA_TYPE_UINT8: {
		uint8_t *data_ptr = tensor_u8(t);
		*value_out = (double)data_ptr[offset];
	}; break;
	case DATA_TYPE_FLOAT32: {
		float *data_ptr = tensor_f32(t);
		*value_out = (double)data_ptr[offset];
	}; break;
	case DATA_TYPE_INT64: {
		int64_t *data_ptr = tensor_i64(t);
		*value_out = (double)data_ptr[offset];
	}; break;
	default: {
		INTERNAL_ASSERT(false, "unsupported data type %d", (int)(t->dtype));
	};
	}
	return TENSOR_OK;
}

enum tensor_status tensor_set_flat_from_f64(struct tensor *t, size_t flat_index, double value) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "input tensor set to NULL");
	CHECK_OR_RETURN_STATUS(t->n_elements > flat_index, TENSOR_ERR_ARGUMENT, "input flat index is out of bounds, tensor has elements: %zu, index: %zu", t->n_elements, flat_index);
	for (size_t i = 0; i < t->ndims; i++) {
		CHECK_OR_RETURN_STATUS(t->strides[i] != 0, TENSOR_ERR_LAYOUT, "tensor is an expanded view, cannot write to it");
	}
	size_t idx[MAX_DIMS] = {0};
	unroll_flat_index(flat_index, t->ndims, t->dims, idx);
	size_t offset = index_to_offset(t->ndims, t->strides, idx);

	switch (t->dtype) {
	case DATA_TYPE_UINT8: {
		CHECK_OR_RETURN_STATUS(double_fits_u8(value) == true, TENSOR_ERR_RANGE, "given value %lf does not fit uint8 type, conversion can not be performed safely", value);
		uint8_t *data_ptr = tensor_u8(t);
		data_ptr[offset] = (uint8_t)value;
	}; break;
	case DATA_TYPE_FLOAT32: {
		CHECK_OR_RETURN_STATUS(isnan(value) == true || double_fits_f32(value) == true, TENSOR_ERR_RANGE, "given value %lf does not fit float32 type, conversion can not be performed safely", value);
		float *data_ptr = tensor_f32(t);
		data_ptr[offset] = (float)value;
	}; break;
	case DATA_TYPE_INT64: {
		CHECK_OR_RETURN_STATUS(double_fits_i64(value) == true, TENSOR_ERR_RANGE, "given value %lf does not fit int64 type, conversion can not be performed safely", value);
		int64_t *data_ptr = tensor_i64(t);
		data_ptr[offset] = (int64_t)value;
	}; break;
	default: {
		INTERNAL_ASSERT(false, "unsupported data type %d", (int)(t->dtype));
	};
	}
	return TENSOR_OK;
}

static void print_value_f32(float x) { printf("%10.4f ", (double)x); }
static void print_value_f64(double x) { printf("%10.4f ", x); }
static void print_value_i64(int64_t x) { printf("%10lld ", (long long)x); }
static void print_value_u8(uint8_t x) { printf("%10ld ", (long)x); }

#define TENSOR_PRINT_SINGLE_VALUE(x) _Generic((x), float: print_value_f32, double: print_value_f64, int64_t: print_value_i64, uint8_t: print_value_u8)(x)
#define TENSOR_PRINT_LOOP(TYPE)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
	size_t op_dims_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
	memcpy(op_dims_, t->dims, t->ndims * sizeof(size_t));                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
	op_dims_[t->ndims - 1] = 1;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
	op_dims_[t->ndims - 2] = 1;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
	size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
	const TYPE *data_ptr_ = (TYPE *)(t->data_ptr);                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
	printf("%s [ ", #TYPE);                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        \
	for (size_t i = 0; i < t->ndims; i++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                        \
		printf("%zu ", t->dims[i]);                                                                                                                                                                                                                                                                                                                                                                                                                                                                                \
	}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              \
	printf("]\n");                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			size_t batch_offset_ = index_to_offset(t->ndims, t->strides, idx_);                                                                                                                                                                                                                                                                                                                                                                                                                                    \
			printf("[");                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
			for (size_t i = 0; i < t->ndims; i++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                \
				if (i < t->ndims - 2) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
					printf("%zu", idx_[i]);                                                                                                                                                                                                                                                                                                                                                                                                                                                                        \
				} else {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
					printf("%zu", t->dims[i]);                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
				}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
				if (i < t->ndims - 1) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
					printf(", ");                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
				}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			printf("]\n");                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         \
			for (size_t i = 0; i < t->dims[t->ndims - 2]; i++) {                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
				for (size_t j = 0; j < t->dims[t->ndims - 1]; j++) {                                                                                                                                                                                                                                                                                                                                                                                                                                               \
					TENSOR_PRINT_SINGLE_VALUE(data_ptr_[batch_offset_ + (i * t->strides[t->ndims - 2]) + (j * t->strides[t->ndims - 1])]);                                                                                                                                                                                                                                                                                                                                                                         \
				}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
				printf("\n\n");                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
			}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
		} while (index_advance(t->ndims, op_dims_, idx_));                                                                                                                                                                                                                                                                                                                                                                                                                                                         \
	} while (false);

void tensor_print(const struct tensor *t, const char *label) {
	CHECK_OR_RETURN(t != NULL, TENSOR_ERR_ARGUMENT, "input tensor set to NULL");
	CHECK_OR_RETURN(t->ndims >= 2, TENSOR_ERR_SHAPE, "input tensor must have at least 2 dimensions");
	if (label == NULL) {
		printf("tensor: ");
	} else {
		printf("%s: ", label);
	}

	switch (t->dtype) {
	case DATA_TYPE_FLOAT32: {
		TENSOR_PRINT_LOOP(float);
	}; break;
	case DATA_TYPE_INT64: {
		TENSOR_PRINT_LOOP(int64_t);
	}; break;
	case DATA_TYPE_UINT8: {
		TENSOR_PRINT_LOOP(uint8_t);
	}; break;
	}
}

#undef TENSOR_PRINT_LOOP
#undef TENSOR_PRINT_SINGLE_VALUE

#define MAGIC_BYTES "\x93NUMPY"
#define META_DATA_HEADER_PREFIX_SIZE 10
#define META_DATA_HEADER_ALIGNMENT 64
#define MAX_META_DATA_HEADER_SIZE (META_DATA_HEADER_PREFIX_SIZE + UINT16_MAX)
#define MAJOR_VERSION 1
#define MINOR_VERSION 0
#define TENSOR_FORTRAN_ORDER "False"
#define TENSOR_LITTLE_ENDIAN_BYTE_ORDER '<'
#define TENSOR_BIG_ENDIAN_BYTE_ORDER '>'
#define TENSOR_BYTE_ORDER_DO_NOT_MATTER '|'
#define TENSOR_FLOAT_DTYPE_TAG 'f'
#define TENSOR_INTEGER_DTYPE_TAG 'i'
#define TENSOR_UNSIGNED_INTEGER_DTYPE_TAG 'u'
#define TENSOR_F32_SIZE_TAG '4'
#define TENSOR_F64_SIZE_TAG '8'
#define TENSOR_I32_SIZE_TAG '4'
#define TENSOR_I64_SIZE_TAG '8'
#define TENSOR_U8_SIZE_TAG '1'

// {'descr': '<f4', 'fortran_order': False, 'shape': (3, 1), }

enum tensor_status tensor_save_npy(const struct tensor *t, const char *path) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "input tensor set to NULL");
	CHECK_OR_RETURN_STATUS(path != NULL, TENSOR_ERR_ARGUMENT, "path of the file is set to NULL");
	CHECK_OR_RETURN_STATUS(path[0] != '\0', TENSOR_ERR_ARGUMENT, "path of the file is empty");

	FILE *fp = fopen(path, "wb");
	CHECK_OR_RETURN_STATUS(fp != NULL, TENSOR_ERR_IO, "cannot open file %s for saving the tensor", path);

	size_t element_size = 0;

	uint8_t hdr[MAX_META_DATA_HEADER_SIZE];
	char *config_ptr = (char *)(hdr + META_DATA_HEADER_PREFIX_SIZE);
	size_t max_config_str_size_cap = UINT16_MAX;

	size_t pos = 0;
	size_t n = 0;
	switch (t->dtype) {
	case DATA_TYPE_FLOAT32: {
		element_size = sizeof(float);
		n = snprintf(config_ptr + pos, max_config_str_size_cap - pos, "{ 'descr': '%c%c%c', 'fortran_order': %s, 'shape': (", TENSOR_LITTLE_ENDIAN_BYTE_ORDER, TENSOR_FLOAT_DTYPE_TAG, TENSOR_F32_SIZE_TAG, TENSOR_FORTRAN_ORDER);
	}; break;
	case DATA_TYPE_INT64: {
		element_size = sizeof(int64_t);
		n = snprintf(config_ptr + pos, max_config_str_size_cap - pos, "{ 'descr': '%c%c%c', 'fortran_order': %s, 'shape': (", TENSOR_LITTLE_ENDIAN_BYTE_ORDER, TENSOR_INTEGER_DTYPE_TAG, TENSOR_I64_SIZE_TAG, TENSOR_FORTRAN_ORDER);
	}; break;
	case DATA_TYPE_UINT8: {
		element_size = sizeof(uint8_t);
		n = snprintf(config_ptr + pos, max_config_str_size_cap - pos, "{ 'descr': '%c%c%c', 'fortran_order': %s, 'shape': (", TENSOR_BYTE_ORDER_DO_NOT_MATTER, TENSOR_UNSIGNED_INTEGER_DTYPE_TAG, TENSOR_U8_SIZE_TAG, TENSOR_FORTRAN_ORDER);
	}; break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "tensor data type not knows, got: %d", (int)t->dtype);
	};

	INTERNAL_ASSERT(n > 0 || n <= max_config_str_size_cap - pos, "writing to the hdr buffer overflowed");

	pos += (size_t)n;

	for (size_t i = 0; i < t->ndims; i++) {
		n = snprintf(config_ptr + pos, max_config_str_size_cap - pos, "%zu%s", t->dims[i], (i < t->ndims - 1) ? ", " : "");
		INTERNAL_ASSERT(n > 0 || n <= max_config_str_size_cap - pos, "writing to the hdr buffer overflowed");
		pos += (size_t)n;
	}

	n = snprintf(config_ptr + pos, max_config_str_size_cap - pos, "), }");
	INTERNAL_ASSERT(n > 0 || n <= max_config_str_size_cap - pos, "writing to the hdr buffer overflowed");
	pos += (size_t)n;

	size_t min_header_size = META_DATA_HEADER_PREFIX_SIZE + pos + 1;
	size_t rem = min_header_size % ALIGNMENT_WIDTH;
	size_t pad_spaces = (rem == 0) ? 0 : ALIGNMENT_WIDTH - rem;

	size_t config_str_len = pos + pad_spaces + 1;
	INTERNAL_ASSERT(config_str_len <= UINT16_MAX, "writing the config string to the hdr buffer overflowed");

	memset(config_ptr + pos, ' ', pad_spaces);
	config_ptr[pos + pad_spaces] = '\n';

	memcpy(hdr, MAGIC_BYTES, 6);
	hdr[6] = MAJOR_VERSION;
	hdr[7] = MINOR_VERSION;
	hdr[8] = (uint8_t)(config_str_len & 0xFFu);
	hdr[9] = (uint8_t)((config_str_len >> 8) & 0xFFu);

	size_t total_header_bytes = META_DATA_HEADER_PREFIX_SIZE + config_str_len;
	CHECK_OR_GOTO(fwrite(hdr, sizeof(uint8_t), total_header_bytes, fp) == total_header_bytes, cleanup, TENSOR_ERR_IO, "cannot write to file %s for saving the tensor", path);

	if ((t->flags & FLAG_TENSOR_CONTIGUOUS) == true) {
		CHECK_OR_GOTO(fwrite(t->data_ptr, element_size, t->n_elements, fp) == t->n_elements, cleanup, TENSOR_ERR_IO, "error while writing the tensor content to the file %s", path);
	} else {
		size_t idx[MAX_DIMS] = {0};
		do {
			size_t offset = index_to_offset(t->ndims, t->strides, idx);
			CHECK_OR_GOTO(fwrite(((char *)t->data_ptr + offset), element_size, 1, fp) == 1, cleanup, TENSOR_ERR_IO, "error while writing the tensor content to the file %s", path);
		} while (index_advance(t->ndims, t->dims, idx));
	}
	fclose(fp);
	return TENSOR_OK;

cleanup:
	fclose(fp);
	return TENSOR_ERR_IO;
}

struct tensor *tensor_load_npy(const char *path) {
	CHECK_OR_RETURN_NULL(path != NULL, TENSOR_ERR_ARGUMENT, "path of the file is set to NULL");
	CHECK_OR_RETURN_NULL(path[0] != '\0', TENSOR_ERR_ARGUMENT, "path of the file is empty");

	FILE *fp = NULL;
	struct tensor *t = NULL;
	char *config = NULL;

	fp = fopen(path, "rb");
	CHECK_OR_RETURN_NULL(fp != NULL, TENSOR_ERR_IO, "cannot open file %s for saving the tensor", path);

	char magic[6];
	CHECK_OR_GOTO(fread(magic, sizeof(uint8_t), 6, fp) == 6, cleanup, TENSOR_ERR_FORMAT, "error file reading the magic from the meta data header of the file");
	CHECK_OR_GOTO(memcmp(magic, MAGIC_BYTES, 6) == 0, cleanup, TENSOR_ERR_FORMAT, "the file isn't in valid npy v1.0.0 format, magic bytes required %s, got %s", MAGIC_BYTES, magic);

	uint8_t version[2] = {0};
	CHECK_OR_GOTO(fread(version, sizeof(uint8_t), 2, fp) == 2, cleanup, TENSOR_ERR_FORMAT, "error file reading the npy version from the meta data header of the file");
	CHECK_OR_GOTO(version[0] == 1 && version[1] == 0, cleanup, TENSOR_ERR_ARGUMENT, "the file isn't in valid npy v1.0.0 format, version miss match, got major version: %x minor version: %x", version[0], version[1]);

	uint16_t config_length = 0;
	CHECK_OR_GOTO(fread(&config_length, sizeof(uint8_t), 2, fp) == 2, cleanup, TENSOR_ERR_FORMAT, "error file reading the config length from the meta data header of the file");
	CHECK_OR_GOTO(config_length > 0, cleanup, TENSOR_ERR_ARGUMENT, "length of the configuration string must be greater than zero, got %u", config_length);
	CHECK_OR_GOTO(config_length < UINT16_MAX, cleanup, TENSOR_ERR_ARGUMENT, "length of the configuration string must be less than %u, got %u", UINT16_MAX, config_length);

	config = (char *)malloc(config_length + 1);
	CHECK_OR_GOTO(config != NULL, cleanup, TENSOR_ERR_ALLOC, "failed to allocate config buffer");
	CHECK_OR_GOTO(fread(config, 1, config_length, fp) == config_length, cleanup, TENSOR_ERR_IO, "error reading config string from header");
	config[config_length] = '\0';

	char *p = strstr(config, "'descr'");
	CHECK_OR_GOTO(p != NULL, cleanup, TENSOR_ERR_FORMAT, "config doesn't contain descr field");
	p = strchr(p, ':');
	CHECK_OR_GOTO(p != NULL, cleanup, TENSOR_ERR_FORMAT, "malformed descr field");

	char descr[16] = {0};
	CHECK_OR_GOTO(sscanf(p + 1, " '%15[^']'", descr) == 1 || sscanf(p + 1, " \"%15[^\"]\"", descr) == 1, cleanup, TENSOR_ERR_IO, "failed to parse descr value");

	enum tensor_data_type dtype;
	size_t element_size;
	if (strcmp(descr, "<f4") == 0) {
		element_size = sizeof(float);
		dtype = DATA_TYPE_FLOAT32;
	} else if (strcmp(descr, "<i8") == 0) {
		element_size = sizeof(int64_t);
		dtype = DATA_TYPE_INT64;
	} else if (strcmp(descr, "|u1") == 0) {
		element_size = sizeof(uint8_t);
		dtype = DATA_TYPE_UINT8;
	} else {
		free(config);
		SET_ERROR_AND_RETURN_VALUE(TENSOR_ERR_DTYPE, NULL, "unknown data type found in the file: %s", descr);
	}

	p = strstr(config, "'fortran_order'");
	CHECK_OR_GOTO(p != NULL, cleanup, TENSOR_ERR_FORMAT, "config doesn't contain fortran_order field");
	p = strchr(p, ':');
	CHECK_OR_GOTO(p != NULL, cleanup, TENSOR_ERR_FORMAT, "malformed fortran_order field");

	char order[16] = {0};
	CHECK_OR_GOTO(sscanf(p + 1, " %15[A-Za-z]", order) == 1 && strcmp(order, "False") == 0, cleanup, TENSOR_ERR_FORMAT, "unsupported or malformed fortran_order");

	p = strstr(config, "'shape'");
	CHECK_OR_GOTO(p != NULL, cleanup, TENSOR_ERR_FORMAT, "config doesn't contain shape field");
	p = strchr(p, '(');
	CHECK_OR_GOTO(p != NULL, cleanup, TENSOR_ERR_FORMAT, "malformed shape field");
	p++;

	size_t dims[MAX_DIMS];
	size_t ndim = 0;
	while (*p != '\0') {
		while (*p == ' ' || *p == ',')
			p++;
		if (*p == ')')
			break;

		CHECK_OR_GOTO(ndim < MAX_DIMS, cleanup, TENSOR_ERR_FORMAT, "too many dimensions");
		CHECK_OR_GOTO(*p >= '0' && *p <= '9', cleanup, TENSOR_ERR_FORMAT, "invalid shape dimension");

		char *end = NULL;
		dims[ndim++] = (size_t)strtoull(p, &end, 10);
		CHECK_OR_GOTO(end != p, cleanup, TENSOR_ERR_FORMAT, "failed to parse shape dimension");
		p = end;
	}
	CHECK_OR_GOTO(*p == ')', cleanup, TENSOR_ERR_FORMAT, "unterminated shape tuple");

	CHECK_OR_GOTO(config[config_length - 1] == '\n', cleanup, TENSOR_ERR_FORMAT, "config block on the header is missing the new line separator");

	size_t n_elements = 0;
	CHECK_OR_GOTO(calculate_total_elements(ndim, dims, &n_elements) == TENSOR_OK, cleanup, TENSOR_ERR_SHAPE, "cannot allocate a tensor, total number of element count exceed the size_t max: %zu", SIZE_MAX);

	t = tensor_init_zero(dtype, ndim, dims);
	CHECK_OR_GOTO(t != NULL, cleanup, TENSOR_ERR_ALLOC, "failed to allocate the tensor of size ");
	size_t n = fread(t->data_ptr, element_size, n_elements, fp);
	CHECK_OR_GOTO(n == n_elements, cleanup, TENSOR_ERR_SHAPE, "tensor dimension have more elements than the actual bytes in the file, expected: %zu got: %d", n_elements, (int)(n / element_size));

	fclose(fp);
	return t;

cleanup:
	free(config);
	if (fp != NULL) {
		fclose(fp);
	}
	tensor_free(t);
	return NULL;
}

#undef TENSOR_I64_SIZE_TAG
#undef TENSOR_I32_SIZE_TAG
#undef TENSOR_F64_SIZE_TAG
#undef TENSOR_F32_SIZE_TAG
#undef TENSOR_U8_SIZE_TAG
#undef TENSOR_UNSIGNED_INTEGER_DTYPE_TAG
#undef TENSOR_INTEGER_DTYPE_TAG
#undef TENSOR_FLOAT_DTYPE_TAG
#undef TENSOR_LITTLE_ENDIAN_BYTE_ORDER
#undef TENSOR_BIG_ENDIAN_BYTE_ORDER
#undef TENSOR_BYTE_ORDER_DO_NOT_MATTER
#undef TENSOR_FORTRAN_ORDER
#undef MINOR_VERSION
#undef MAJOR_VERSION
#undef MAX_META_DATA_HEADER_SIZE
#undef META_DATA_HEADER_ALIGNMENT
#undef META_DATA_HEADER_PREFIX_SIZE
#undef MAGIC_BYTES

#define CAST_AFFINE_LOOP(FROM_TYPE, TO_TYPE, FITS_CHECK)                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
	size_t idx_[MAX_DIMS] = {0};                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
	const FROM_TYPE *from_data_ptr_ = (const FROM_TYPE *)from->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                           \
	TO_TYPE *to_data_ptr_ = (TO_TYPE *)to->data_ptr;                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		size_t from_offset_ = index_to_offset(from->ndims, from->strides, idx_);                                                                                                                                                                                                                                                                                                                                                                                                                                   \
		size_t to_offset_ = index_to_offset(to->ndims, to->strides, idx_);                                                                                                                                                                                                                                                                                                                                                                                                                                         \
		double scaled_ = (double)from_data_ptr_[from_offset_] * scale + offset;                                                                                                                                                                                                                                                                                                                                                                                                                                    \
		if (FITS_CHECK(scaled_) == false) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                        \
			SET_ERROR(TENSOR_ERR_RANGE, "cast from %s to %s: value out of range", #FROM_TYPE, #TO_TYPE);                                                                                                                                                                                                                                                                                                                                                                                                           \
			s = TENSOR_ERR_RANGE;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
			goto cleanup;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
		to_data_ptr_[to_offset_] = (TO_TYPE)scaled_;                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
	} while (index_advance(from->ndims, from->dims, idx_));

enum tensor_status tensor_cast(const struct tensor *from, struct tensor *to) {
	CHECK_OR_RETURN_STATUS(from != NULL, TENSOR_ERR_ARGUMENT, "input tensor from is set to NULL");
	CHECK_OR_RETURN_STATUS(to != NULL, TENSOR_ERR_ARGUMENT, "input tensor to is set to NULL");
	if (from->dtype == to->dtype) {
		return tensor_copy_to(from, to);
	}
	return tensor_cast_affine(from, 1.0, 0.0, to);
}

enum tensor_status tensor_cast_affine(const struct tensor *from, double scale, double offset, struct tensor *to) {
	CHECK_OR_RETURN_STATUS(from != NULL, TENSOR_ERR_ARGUMENT, "input tensor from is set to NULL");
	CHECK_OR_RETURN_STATUS(isfinite(scale) == true, TENSOR_ERR_ARGUMENT, "input scale must be a finite value");
	CHECK_OR_RETURN_STATUS(isfinite(offset) == true, TENSOR_ERR_ARGUMENT, "input offset must be a finite value");
	CHECK_OR_RETURN_STATUS(to != NULL, TENSOR_ERR_ARGUMENT, "input tensor to is set to NULL");
	CHECK_OR_RETURN_STATUS(from->ndims == to->ndims, TENSOR_ERR_SHAPE, "input tensor 'from' and 'to' have different dimensions");
	for (size_t j = to->ndims; j-- > 0;) {
		CHECK_OR_RETURN_STATUS(to->strides[j] != 0, TENSOR_ERR_LAYOUT, "input tensor 'to' is an expanded view, cannot write to an expanded tensor");
		CHECK_OR_RETURN_STATUS(to->dims[j] == from->dims[j], TENSOR_ERR_SHAPE, "input tensor 'from' and 'to' have different dimensions at %zu, from: %zu, and to: %zu", j, from->dims[j], to->dims[j]);
	}

	enum tensor_status s = TENSOR_OK;

	switch (from->dtype) {
	case DATA_TYPE_UINT8: {
		switch (to->dtype) {
		case DATA_TYPE_UINT8: {
			CAST_AFFINE_LOOP(uint8_t, uint8_t, double_fits_u8);
		}; break;
		case DATA_TYPE_INT64: {
			CAST_AFFINE_LOOP(uint8_t, int64_t, double_fits_i64);
		}; break;
		case DATA_TYPE_FLOAT32: {
			CAST_AFFINE_LOOP(uint8_t, float, double_fits_f32);
		}; break;
		default: {
			INTERNAL_ASSERT(false, "unsupported data type %d in the tensor cast function - cast 'to' tensor", (int)(to->dtype));
		};
		}
	}; break;
	case DATA_TYPE_INT64: {
		switch (to->dtype) {
		case DATA_TYPE_UINT8: {
			CAST_AFFINE_LOOP(int64_t, uint8_t, double_fits_u8);
		}; break;
		case DATA_TYPE_INT64: {
			CAST_AFFINE_LOOP(int64_t, int64_t, double_fits_i64);
		}; break;
		case DATA_TYPE_FLOAT32: {
			CAST_AFFINE_LOOP(int64_t, float, double_fits_f32);
		}; break;
		default: {
			INTERNAL_ASSERT(false, "unsupported data type %d in the tensor cast function - cast 'to' tensor", (int)(to->dtype));
		};
		}
	}; break;
	case DATA_TYPE_FLOAT32: {
		switch (to->dtype) {
		case DATA_TYPE_UINT8: {
			CAST_AFFINE_LOOP(float, uint8_t, double_fits_u8);
		}; break;
		case DATA_TYPE_INT64: {
			CAST_AFFINE_LOOP(float, int64_t, double_fits_i64);
		}; break;
		case DATA_TYPE_FLOAT32: {
			CAST_AFFINE_LOOP(float, float, double_fits_f32);
		}; break;
		default: {
			INTERNAL_ASSERT(false, "unsupported data type %d in the tensor cast function - cast 'to' tensor", (int)(to->dtype));
		};
		}
	}; break;
	default: {
		INTERNAL_ASSERT(false, "unsupported data type %d in the tensor cast function - cast 'from' tensor", (int)(from->dtype));
	};
	}
	return TENSOR_OK;

cleanup:
	tensor_fill_zero_in_place(to);
	return s;
}

#undef CAST_AFFINE_LOOP

static bool double_fits_u8(double value) { return value > -1.0 && value < 256.0; }
static bool double_fits_i64(double value) { return value >= -9223372036854775808.0 && value < 9223372036854775808.0; }
static bool double_fits_f32(double value) { return value >= -FLT_MAX && value <= FLT_MAX; }

static inline float sigmoid_f32(float x) {
	if (x >= 0.0f) {
		return 1.0f / (1.0f + expf(-x));
	}
	const float z = expf(x);
	return z / (1.0f + z);
}

static inline double sigmoid_f64(double x) {
	if (x >= 0.0) {
		return 1.0 / (1.0 + exp(-x));
	}
	const double z = exp(x);
	return z / (1.0 + z);
}

/* ------------------------------------------------------------------------------------------------------------------------ */
/* ------------------------------------------------------------------------------------------------------------------------ */

// clang-format off
static void mm_2d_kernel(
  size_t m, size_t n, size_t k, 
  const float *a, size_t a_row_stride, size_t a_col_stride, 
  const float *b, size_t b_row_stride, size_t b_col_stride, 
  float *o, size_t o_row_stride, size_t o_col_stride
) {
	// clang-format on
	for (size_t i = 0; i < m; i++) {
		for (size_t j = 0; j < n; j++) {
			for (size_t l = 0; l < k; l++) {
				o[i * o_row_stride + l * o_col_stride] += a[i * a_row_stride + j * a_col_stride] * b[j * b_row_stride + l * b_col_stride];
			}
		}
	}
}

// clang-format off
static void gemm_2d_kernel(
  size_t m, size_t n, size_t k, 
  const float *a, size_t a_row_stride, size_t a_col_stride, 
  const float *b, size_t b_row_stride, size_t b_col_stride, 
  float *o, size_t o_row_stride, size_t o_col_stride,
  float alpha, float beta
) {
	// clang-format on

	// beta out the cells of the output - beta = 0 mean zeroing out
	for (size_t i = 0; i < m; i++) {
		for (size_t l = 0; l < k; l++) {
			float *cell = o + i * o_row_stride + l * o_col_stride;
			*cell = (beta == 0.0f) ? 0.0f : *cell * beta;
		}
	}

	for (size_t i = 0; i < m; i++) {
		for (size_t j = 0; j < n; j++) {
			float a_value = alpha * a[i * a_row_stride + j * a_col_stride];
			for (size_t l = 0; l < k; l++) {
				o[i * o_row_stride + l * o_col_stride] += a_value * b[j * b_row_stride + l * b_col_stride];
			}
		}
	}
}

// clang-format off
static void gemm_2d_kernel_f32(
  size_t m, size_t n, size_t k, 
  const float *a, size_t a_row_stride, size_t a_col_stride, 
  const float *b, size_t b_row_stride, size_t b_col_stride, 
  float *o, size_t o_row_stride, size_t o_col_stride,
  float alpha, float beta
) {
	// clang-format on

	// beta out the cells of the output - beta = 0 mean zeroing out
	for (size_t i = 0; i < m; i++) {
		for (size_t l = 0; l < k; l++) {
			float *cell = o + i * o_row_stride + l * o_col_stride;
			*cell = (beta == 0.0f) ? 0.0f : *cell * beta;
		}
	}

	for (size_t i = 0; i < m; i++) {
		for (size_t j = 0; j < n; j++) {
			float a_value = alpha * a[i * a_row_stride + j * a_col_stride];
			for (size_t l = 0; l < k; l++) {
				o[i * o_row_stride + l * o_col_stride] += a_value * b[j * b_row_stride + l * b_col_stride];
			}
		}
	}
}

// clang-format off
static void gemm_2d_kernel_i64(
  size_t m, size_t n, size_t k, 
  const int64_t *a, size_t a_row_stride, size_t a_col_stride, 
  const int64_t *b, size_t b_row_stride, size_t b_col_stride, 
  int64_t *o, size_t o_row_stride, size_t o_col_stride,
  int64_t alpha, int64_t beta
) {
	// clang-format on

	// beta out the cells of the output - beta = 0 mean zeroing out
	for (size_t i = 0; i < m; i++) {
		for (size_t l = 0; l < k; l++) {
			int64_t *cell = o + i * o_row_stride + l * o_col_stride;
			*cell = (beta == (int64_t)0) ? (int64_t)0 : *cell * beta;
		}
	}

	for (size_t i = 0; i < m; i++) {
		for (size_t j = 0; j < n; j++) {
			int64_t a_value = alpha * a[i * a_row_stride + j * a_col_stride];
			for (size_t l = 0; l < k; l++) {
				o[i * o_row_stride + l * o_col_stride] += a_value * b[j * b_row_stride + l * b_col_stride];
			}
		}
	}
}

static bool index_advance(const size_t ndims, const size_t *dims, size_t *idx) {
	for (size_t j = ndims; j-- > 0;) {
		idx[j]++;
		if (idx[j] < dims[j]) {
			return true;
		}
		idx[j] = 0;
	}
	return false;
}

static size_t index_to_offset(const size_t ndims, const size_t *strides, const size_t *idx) {
	size_t tmp = 0;
	for (size_t j = ndims; j-- > 0;) {
		tmp += strides[j] * idx[j];
	}
	return tmp;
}

// a tensor is contiguous if a flat loop (data_ptr[0], data_ptr[1], ..., data_ptr[n - 1]) visits the exact same elements in the exact same order as your strided odometer (index_advance + index_to_offset)
static bool is_tensor_contiguous(const size_t ndims, const size_t *dims, const size_t *strides) {
	size_t expected_stride = 1;
	for (size_t i = ndims; i-- > 0;) {
		if (dims[i] == 1) {
			continue;
		}
		if (strides[i] != expected_stride) {
			return false;
		}
		expected_stride *= dims[i];
	}
	return true;
}

enum tensor_status compute_matmul_shape(const struct tensor *a, const struct tensor *b, size_t *out_ndims, size_t *out_dims) {
	CHECK_OR_RETURN_STATUS(a != NULL, TENSOR_ERR_ARGUMENT, "input tensor 'a' set to NULL");
	CHECK_OR_RETURN_STATUS(b != NULL, TENSOR_ERR_ARGUMENT, "input tensor 'b' set to NULL");
	CHECK_OR_RETURN_STATUS(out_ndims != NULL, TENSOR_ERR_ARGUMENT, "input 'out_ndims' set to NULL");
	CHECK_OR_RETURN_STATUS(out_dims != NULL, TENSOR_ERR_ARGUMENT, "input 'out_dims' set to NULL");
	CHECK_OR_RETURN_STATUS(a->ndims >= 2, TENSOR_ERR_SHAPE, "tensor 'a' must have two or more dimensions");
	CHECK_OR_RETURN_STATUS(b->ndims >= 2, TENSOR_ERR_SHAPE, "tensor 'b' must have two or more dimensions");
	CHECK_OR_RETURN_STATUS(a->dims[a->ndims - 1] == b->dims[b->ndims - 2], TENSOR_ERR_SHAPE, "tensors'a' and 'b' have incompatible dimensions, inner dimensions differ: 'a' has %zu columns, 'b' has %zu rows", a->dims[a->ndims - 1], b->dims[b->ndims - 2]);

	size_t resulting_ndims = 0;
	size_t resulting_dims[MAX_DIMS] = {0};

	enum tensor_status s = compute_broadcast_shape(a->ndims - 2, a->dims, b->ndims - 2, b->dims, &resulting_ndims, resulting_dims);
	if (s != TENSOR_OK) {
		return s;
	}
	resulting_ndims = resulting_ndims + 2;
	resulting_dims[resulting_ndims - 2] = a->dims[a->ndims - 2];
	resulting_dims[resulting_ndims - 1] = b->dims[b->ndims - 1];

	memcpy(out_dims, resulting_dims, resulting_ndims * sizeof(size_t));
	*out_ndims = resulting_ndims;

	return TENSOR_OK;
}

/* writes the number 1, in the given type's format, into `out` */
static void write_one(enum tensor_data_type dtype, unsigned char *out) {
	switch (dtype) {
	case DATA_TYPE_FLOAT32: {
		float one = 1.0f;
		memcpy(out, &one, sizeof(one)); /* 4 bytes */
	} break;
	case DATA_TYPE_INT64: {
		int64_t one = 1;
		memcpy(out, &one, sizeof(one)); /* 8 bytes */
	} break;
	case DATA_TYPE_UINT8: {
		uint8_t one = 1;
		memcpy(out, &one, sizeof(one)); /* 1 bytes */
	} break;
	}
}

// writes the same element (given as raw bytes) into every position of t tensor
static void fill_with_bytes(struct tensor *t, const void *value_bytes, size_t element_size) {
	size_t idx[MAX_DIMS] = {0};
	do {
		memcpy((char *)t->data_ptr + index_to_offset(t->ndims, t->strides, idx) * element_size, value_bytes, element_size);
	} while (index_advance(t->ndims, t->dims, idx));
}

/* ------------------------------------------------------------------------------------------------------------------------ */
/* ------------------------------------------------------------------------------------------------------------------------ */
// kept as references since their logic is now inlined through macros

/* the max and the sum of exp(x - max) over one row: everything softmax and log-sum-exp need - online softmax format - flash attention */
static void row_softmax_statistics(const float *row, size_t length, size_t stride, float *max_out, float *sum_out) {
	float max = row[0];
	float sum = 1.0f;
	for (size_t j = 1; j < length; j++) {
		if (max > row[j * stride]) {
			sum += expf(row[j * stride] - max);
		} else {
			sum = sum * expf(max - row[j * stride]) + 1;
			max = row[j * stride];
		}
	}
	*max_out = max;
	*sum_out = sum;
}

/* writes p = exp(x - max) / sum for each element of the row */
static void row_write_probabilities(const float *row, size_t length, size_t stride, float max, float sum, float *probabilities_row, size_t probabilities_stride) {
	for (size_t j = 0; j < length; j++) {
		probabilities_row[j * probabilities_stride] = expf(row[j * stride] - max) / sum;
	}
}

/* the soft-target loss for one row: -sum of target * (logit - max - log_sum_exp) */
static double row_soft_cross_entropy(const float *logits_row, size_t logits_stride, const float *targets_row, size_t targets_stride, size_t length, float max, float sum) {
	double log_loss = 0.0;
	float log_sum_exp = logf(sum);
	for (size_t j = 0; j < length; j++) {
		log_loss += -((targets_row[j * targets_stride]) * ((logits_row[j * logits_stride]) - max - log_sum_exp));
	}
	return log_loss;
}
/* ------------------------------------------------------------------------------------------------------------------------ */
/* ------------------------------------------------------------------------------------------------------------------------ */

/* ------------------------------------------------------------------------------------------------------------------------ */
/* ------------------------------------------------------------------------------------------------------------------------ */
/* ------------------------------------------------------------------------------------------------------------------------ */
/* ------------------------------------------------------------------------------------------------------------------------ */

#ifdef TENSOR_CORE_TEST

#include "test.h"

/* ============================== test helpers ============================== */

/* a contiguous [rows, cols] float32 tensor, filled row-major from `values` (NULL leaves it uninitialized) */
static struct tensor *make_f32(size_t rows, size_t cols, const float *values) {
	const size_t dims[] = {rows, cols};
	struct tensor *t = tensor_init(DATA_TYPE_FLOAT32, 2, dims);
	if (t != NULL && values != NULL) {
		memcpy(t->data_ptr, values, rows * cols * sizeof(float));
	}
	return t;
}

/* a contiguous [rows, cols] int64 tensor, filled row-major from `values` (NULL leaves it uninitialized) */
static struct tensor *make_i64(size_t rows, size_t cols, const int64_t *values) {
	const size_t dims[] = {rows, cols};
	struct tensor *t = tensor_init(DATA_TYPE_INT64, 2, dims);
	if (t != NULL && values != NULL) {
		memcpy(t->data_ptr, values, rows * cols * sizeof(int64_t));
	}
	return t;
}

/* element [i][j] of a 2-D tensor, read through its strides (works for views) */
static float at_f32(const struct tensor *t, size_t i, size_t j) { return ((const float *)t->data_ptr)[i * t->strides[0] + j * t->strides[1]]; }
static int64_t at_i64(const struct tensor *t, size_t i, size_t j) { return ((const int64_t *)t->data_ptr)[i * t->strides[0] + j * t->strides[1]]; }

/* compares a 2-D tensor (any strides) with row-major expected values */
static void assert_f32_2d(const struct tensor *t, const float *expected, double tolerance) {
	for (size_t i = 0; i < t->dims[0]; i++) {
		for (size_t j = 0; j < t->dims[1]; j++) {
			ASSERT_EQ_FLOAT(at_f32(t, i, j), expected[i * t->dims[1] + j], tolerance);
		}
	}
}

static void assert_i64_2d(const struct tensor *t, const int64_t *expected) {
	for (size_t i = 0; i < t->dims[0]; i++) {
		for (size_t j = 0; j < t->dims[1]; j++) {
			ASSERT_TRUE(at_i64(t, i, j) == expected[i * t->dims[1] + j]);
		}
	}
}

/* ============================== HLP: helpers ============================== */

/* HLP-01: element sizes */
static void test_data_type_size(void) {
	ASSERT_EQ_SIZE_T(tensor_data_type_size(DATA_TYPE_FLOAT32), sizeof(float));
	ASSERT_EQ_SIZE_T(tensor_data_type_size(DATA_TYPE_INT64), sizeof(int64_t));
}

/* HLP-02: which types count as floating */
static void test_data_type_is_floating(void) {
	ASSERT_TRUE(tensor_data_type_is_floating(DATA_TYPE_FLOAT32));
	ASSERT_FALSE(tensor_data_type_is_floating(DATA_TYPE_INT64));
}

/* HLP-03: row-major strides, in elements */
static void test_calculate_strides(void) {
	size_t strides[MAX_DIMS] = {0};

	const size_t dims_3d[] = {2, 3, 4};
	const size_t expected_3d[] = {12, 4, 1};
	ASSERT_STATUS(calculate_strides(3, dims_3d, strides), TENSOR_OK);
	ASSERT_EQ_SIZE_T_ARRAY(strides, expected_3d, 3);

	const size_t dims_4d[] = {3, 3, 3, 3};
	const size_t expected_4d[] = {27, 9, 3, 1};
	ASSERT_STATUS(calculate_strides(4, dims_4d, strides), TENSOR_OK);
	ASSERT_EQ_SIZE_T_ARRAY(strides, expected_4d, 4);

	const size_t dims_column[] = {5, 1};
	const size_t expected_column[] = {1, 1};
	ASSERT_STATUS(calculate_strides(2, dims_column, strides), TENSOR_OK);
	ASSERT_EQ_SIZE_T_ARRAY(strides, expected_column, 2);
}

/* HLP-04: element counts */
static void test_calculate_total_elements(void) {
	size_t total = 0;

	const size_t dims[] = {2, 3, 4};
	ASSERT_STATUS(calculate_total_elements(3, dims, &total), TENSOR_OK);
	ASSERT_EQ_SIZE_T(total, 24);

	const size_t ones[] = {1, 1};
	ASSERT_STATUS(calculate_total_elements(2, ones, &total), TENSOR_OK);
	ASSERT_EQ_SIZE_T(total, 1);
}

/* HLP-05: zero dims, overflow, and ndims out of range are all rejected */
static void test_calculate_total_elements_errors(void) {
	const size_t zero_dims[] = {2, 0};
	const size_t huge_dims[] = {SIZE_MAX, 2};
	const size_t any_dims[] = {2, 3, 4, 5, 6, 7, 8, 9, 10};
	size_t total = 0;
	test_silence_errors();

	tensor_clear_error();
	ASSERT_STATUS(calculate_total_elements(2, zero_dims, &total), TENSOR_ERR_ARGUMENT);

	tensor_clear_error();
	ASSERT_STATUS(calculate_total_elements(2, huge_dims, &total), TENSOR_ERR_OVERFLOW);

	tensor_clear_error();
	ASSERT_STATUS(calculate_total_elements(1, any_dims, &total), TENSOR_ERR_ARGUMENT); /* fewer than 2 dims */

	tensor_clear_error();
	ASSERT_STATUS(calculate_total_elements(9, any_dims, &total), TENSOR_ERR_ARGUMENT); /* more than MAX_DIMS */

	test_restore_errors();
}

/* HLP-06: flat index -> multi-dimensional index (the last dim ticks first) */
static void test_unroll_flat_index(void) {
	const size_t dims[] = {20, 3, 3};
	size_t index[MAX_DIMS] = {0};

	const size_t expected_first[] = {0, 0, 0};
	unroll_flat_index(0, 3, dims, index);
	ASSERT_EQ_SIZE_T_ARRAY(index, expected_first, 3);

	const size_t expected_99[] = {11, 0, 0}; /* 99 = 11*9 + 0 */
	unroll_flat_index(99, 3, dims, index);
	ASSERT_EQ_SIZE_T_ARRAY(index, expected_99, 3);

	const size_t expected_100[] = {11, 0, 1};
	unroll_flat_index(100, 3, dims, index);
	ASSERT_EQ_SIZE_T_ARRAY(index, expected_100, 3);

	const size_t expected_last[] = {19, 2, 2};
	unroll_flat_index(179, 3, dims, index);
	ASSERT_EQ_SIZE_T_ARRAY(index, expected_last, 3);
}

/* HLP-07: fan-in and fan-out for linear and conv weights */
static void test_calculate_fans(void) {
	size_t fan_in = 0;
	size_t fan_out = 0;

	const size_t linear_weight[] = {784, 128};
	ASSERT_STATUS(calculate_fans(2, linear_weight, &fan_in, &fan_out), TENSOR_OK);
	ASSERT_EQ_SIZE_T(fan_in, 784);
	ASSERT_EQ_SIZE_T(fan_out, 128);

	const size_t conv_weight[] = {3, 16, 3, 3}; /* receptive field 3*3 = 9 */
	ASSERT_STATUS(calculate_fans(4, conv_weight, &fan_in, &fan_out), TENSOR_OK);
	ASSERT_EQ_SIZE_T(fan_in, 27);
	ASSERT_EQ_SIZE_T(fan_out, 144);
}

/* HLP-08 */
static void test_calculate_fans_rejects_zero_dim(void) {
	const size_t dims[] = {784, 0};
	size_t fan_in = 0;
	size_t fan_out = 0;
	tensor_clear_error();
	test_silence_errors();
	ASSERT_STATUS(calculate_fans(2, dims, &fan_in, &fan_out), TENSOR_ERR_ARGUMENT);
	test_restore_errors();
}

/* HLP-09: the broadcast shape of two shapes */
static void test_compute_broadcast_shape(void) {
	size_t out_ndims = 0;
	size_t out_dims[MAX_DIMS] = {0};

	const size_t row_a[] = {2, 3};
	const size_t row_b[] = {1, 3};
	const size_t row_expected[] = {2, 3};
	ASSERT_STATUS(compute_broadcast_shape(2, row_a, 2, row_b, &out_ndims, out_dims), TENSOR_OK);
	ASSERT_EQ_SIZE_T(out_ndims, 2);
	ASSERT_EQ_SIZE_T_ARRAY(out_dims, row_expected, 2);

	const size_t both_a[] = {2, 1};
	const size_t both_b[] = {1, 4};
	const size_t both_expected[] = {2, 4};
	ASSERT_STATUS(compute_broadcast_shape(2, both_a, 2, both_b, &out_ndims, out_dims), TENSOR_OK);
	ASSERT_EQ_SIZE_T(out_ndims, 2);
	ASSERT_EQ_SIZE_T_ARRAY(out_dims, both_expected, 2);

	const size_t larger_a[] = {5, 1, 1};
	const size_t larger_b[] = {2, 3};
	const size_t larger_expected[] = {5, 2, 3};
	ASSERT_STATUS(compute_broadcast_shape(3, larger_a, 2, larger_b, &out_ndims, out_dims), TENSOR_OK);
	ASSERT_EQ_SIZE_T(out_ndims, 3);
	ASSERT_EQ_SIZE_T_ARRAY(out_dims, larger_expected, 3);

	const size_t missing_a[] = {2, 3};
	const size_t missing_b[] = {4, 2, 3};
	const size_t missing_expected[] = {4, 2, 3};
	ASSERT_STATUS(compute_broadcast_shape(2, missing_a, 3, missing_b, &out_ndims, out_dims), TENSOR_OK);
	ASSERT_EQ_SIZE_T(out_ndims, 3);
	ASSERT_EQ_SIZE_T_ARRAY(out_dims, missing_expected, 3);
}

/* HLP-10: zero batch dims (matmul's 2-D case) */
static void test_compute_broadcast_shape_zero_dims(void) {
	size_t out_ndims = 99;
	size_t out_dims[MAX_DIMS] = {0};
	const size_t batch_a[] = {4};
	const size_t no_batch[] = {0}; /* not read when ndims is 0, but must not be NULL */

	ASSERT_STATUS(compute_broadcast_shape(0, no_batch, 0, no_batch, &out_ndims, out_dims), TENSOR_OK);
	ASSERT_EQ_SIZE_T(out_ndims, 0);

	const size_t expected[] = {4};
	ASSERT_STATUS(compute_broadcast_shape(1, batch_a, 0, no_batch, &out_ndims, out_dims), TENSOR_OK);
	ASSERT_EQ_SIZE_T(out_ndims, 1);
	ASSERT_EQ_SIZE_T_ARRAY(out_dims, expected, 1);
}

/* HLP-11 */
static void test_compute_broadcast_shape_conflict(void) {
	const size_t a[] = {2, 3};
	const size_t b[] = {2, 2};
	size_t out_ndims = 0;
	size_t out_dims[MAX_DIMS] = {0};
	tensor_clear_error();
	test_silence_errors();
	ASSERT_STATUS(compute_broadcast_shape(2, a, 2, b, &out_ndims, out_dims), TENSOR_ERR_SHAPE);
	test_restore_errors();
}

/* HLP-12: stride 0 on new and stretched dims */
static void test_compute_expanded_strides(void) {
	size_t strides[MAX_DIMS] = {0};

	const size_t row_dims[] = {1, 3};
	const size_t row_strides[] = {3, 1};
	const size_t row_target[] = {4, 1, 3};
	const size_t row_expected[] = {0, 3, 1}; /* a new leading dim gets stride 0 */
	ASSERT_STATUS(compute_expanded_strides(2, row_dims, row_strides, 3, row_target, strides), TENSOR_OK);
	ASSERT_EQ_SIZE_T_ARRAY(strides, row_expected, 3);

	const size_t column_dims[] = {2, 1};
	const size_t column_strides[] = {1, 1};
	const size_t column_target[] = {2, 3};
	const size_t column_expected[] = {1, 0}; /* the stretched dim gets stride 0 */
	ASSERT_STATUS(compute_expanded_strides(2, column_dims, column_strides, 2, column_target, strides), TENSOR_OK);
	ASSERT_EQ_SIZE_T_ARRAY(strides, column_expected, 2);
}

/* HLP-13: the tensor version of the same helper, for both types */
static void test_compute_expanded_tensor_strides(void) {
	const size_t dims[] = {1, 3};
	const size_t target[] = {4, 1, 3};
	const size_t expected[] = {0, 3, 1};
	const enum tensor_data_type types[] = {DATA_TYPE_FLOAT32, DATA_TYPE_INT64};

	for (size_t k = 0; k < 2; k++) {
		size_t strides[MAX_DIMS] = {0};
		struct tensor *t = tensor_init(types[k], 2, dims);
		REQUIRE_NOT_NULL(t);
		ASSERT_STATUS(compute_expanded_tensor_strides(t, 3, target, strides), TENSOR_OK);
		ASSERT_EQ_SIZE_T_ARRAY(strides, expected, 3); /* strides count elements, so the type doesn't change them */
		tensor_free(t);
	}
}

/* HLP-14 */
static void test_compute_expanded_strides_conflict(void) {
	const size_t dims[] = {2, 3};
	const size_t src_strides[] = {3, 1};
	const size_t target[] = {2, 2};
	size_t strides[MAX_DIMS] = {0};
	tensor_clear_error();
	test_silence_errors();
	ASSERT_STATUS(compute_expanded_strides(2, dims, src_strides, 2, target, strides), TENSOR_ERR_SHAPE);
	test_restore_errors();
}

/* HLP-15: plain, batched, and broadcast-batched result shapes */
static void test_compute_matmul_shape(void) {
	size_t out_ndims = 0;
	size_t out_dims[MAX_DIMS] = {0};

	struct tensor *a2 = make_f32(2, 3, NULL);
	struct tensor *b2 = make_f32(3, 5, NULL);
	REQUIRE_NOT_NULL(a2);
	REQUIRE_NOT_NULL(b2);
	const size_t expected_2d[] = {2, 5};
	ASSERT_STATUS(compute_matmul_shape(a2, b2, &out_ndims, out_dims), TENSOR_OK);
	ASSERT_EQ_SIZE_T(out_ndims, 2);
	ASSERT_EQ_SIZE_T_ARRAY(out_dims, expected_2d, 2);

	const size_t a3_dims[] = {4, 2, 3}; /* a batch of 4, times a single shared [3, 5] */
	struct tensor *a3 = tensor_init(DATA_TYPE_FLOAT32, 3, a3_dims);
	REQUIRE_NOT_NULL(a3);
	const size_t expected_batched[] = {4, 2, 5};
	ASSERT_STATUS(compute_matmul_shape(a3, b2, &out_ndims, out_dims), TENSOR_OK);
	ASSERT_EQ_SIZE_T(out_ndims, 3);
	ASSERT_EQ_SIZE_T_ARRAY(out_dims, expected_batched, 3);

	const size_t a_one_dims[] = {1, 2, 3}; /* batch 1 broadcasts against batch 6 */
	const size_t b_six_dims[] = {6, 3, 5};
	struct tensor *a_one = tensor_init(DATA_TYPE_FLOAT32, 3, a_one_dims);
	struct tensor *b_six = tensor_init(DATA_TYPE_FLOAT32, 3, b_six_dims);
	REQUIRE_NOT_NULL(a_one);
	REQUIRE_NOT_NULL(b_six);
	const size_t expected_broadcast[] = {6, 2, 5};
	ASSERT_STATUS(compute_matmul_shape(a_one, b_six, &out_ndims, out_dims), TENSOR_OK);
	ASSERT_EQ_SIZE_T(out_ndims, 3);
	ASSERT_EQ_SIZE_T_ARRAY(out_dims, expected_broadcast, 3);

	tensor_free(b_six);
	tensor_free(a_one);
	tensor_free(a3);
	tensor_free(b2);
	tensor_free(a2);
}

/* HLP-16: inner dims that don't match, and batch dims that can't broadcast */
static void test_compute_matmul_shape_errors(void) {
	size_t out_ndims = 0;
	size_t out_dims[MAX_DIMS] = {0};

	const size_t a_batch_dims[] = {2, 2, 3};
	const size_t b_batch_dims[] = {3, 3, 5};
	struct tensor *a = make_f32(2, 3, NULL);
	struct tensor *b_wrong_inner = make_f32(4, 5, NULL);
	struct tensor *a_batch = tensor_init(DATA_TYPE_FLOAT32, 3, a_batch_dims);
	struct tensor *b_batch = tensor_init(DATA_TYPE_FLOAT32, 3, b_batch_dims);
	REQUIRE_NOT_NULL(a);
	REQUIRE_NOT_NULL(b_wrong_inner);
	REQUIRE_NOT_NULL(a_batch);
	REQUIRE_NOT_NULL(b_batch);

	test_silence_errors();

	tensor_clear_error();
	ASSERT_STATUS(compute_matmul_shape(a, b_wrong_inner, &out_ndims, out_dims), TENSOR_ERR_SHAPE); /* 3 vs 4 */

	tensor_clear_error();
	ASSERT_STATUS(compute_matmul_shape(a_batch, b_batch, &out_ndims, out_dims), TENSOR_ERR_SHAPE); /* batch 2 vs 3 */

	test_restore_errors();

	tensor_free(b_batch);
	tensor_free(a_batch);
	tensor_free(b_wrong_inner);
	tensor_free(a);
}

/* HLP-17: the odometer */
static void test_index_advance(void) {
	const size_t dims[] = {2, 3, 4};
	size_t idx[MAX_DIMS] = {0};
	const size_t expected_after_1[] = {0, 0, 1};
	const size_t expected_after_4[] = {0, 1, 0};  /* the last dim rolled over */
	const size_t expected_after_12[] = {1, 0, 0}; /* two dims rolled over */
	const size_t expected_after_23[] = {1, 2, 3}; /* the very last index */
	const size_t expected_wrapped[] = {0, 0, 0};
	size_t advances = 0;

	while (index_advance(3, dims, idx)) {
		advances++;
		if (advances == 1) {
			ASSERT_EQ_SIZE_T_ARRAY(idx, expected_after_1, 3);
		} else if (advances == 4) {
			ASSERT_EQ_SIZE_T_ARRAY(idx, expected_after_4, 3);
		} else if (advances == 12) {
			ASSERT_EQ_SIZE_T_ARRAY(idx, expected_after_12, 3);
		} else if (advances == 23) {
			ASSERT_EQ_SIZE_T_ARRAY(idx, expected_after_23, 3);
		}
	}
	ASSERT_EQ_SIZE_T(advances, 23); /* 24 cells = the start + 23 advances */
	ASSERT_EQ_SIZE_T_ARRAY(idx, expected_wrapped, 3);
}

/* HLP-18: index -> offset, in elements */
static void test_index_to_offset(void) {
	const size_t strides[] = {12, 4, 1};
	const size_t idx[] = {1, 2, 3};
	ASSERT_EQ_SIZE_T(index_to_offset(3, strides, idx), 23); /* 12 + 8 + 3 */

	const size_t expanded_strides[] = {0, 3, 1}; /* the stride-0 dim adds nothing */
	const size_t expanded_idx[] = {3, 0, 2};
	ASSERT_EQ_SIZE_T(index_to_offset(3, expanded_strides, expanded_idx), 2);
}

/* HLP-19: contiguity */
static void test_is_tensor_contiguous(void) {
	const size_t dims[] = {2, 3};
	const size_t normal_strides[] = {3, 1};
	ASSERT_TRUE(is_tensor_contiguous(2, dims, normal_strides));

	const size_t transposed_dims[] = {3, 2};
	const size_t transposed_strides[] = {1, 3};
	ASSERT_FALSE(is_tensor_contiguous(2, transposed_dims, transposed_strides));

	const size_t expanded_dims[] = {4, 1, 3};
	const size_t expanded_strides[] = {0, 3, 1};
	ASSERT_FALSE(is_tensor_contiguous(3, expanded_dims, expanded_strides));

	const size_t stepped_dims[] = {2, 2};
	const size_t stepped_strides[] = {8, 2}; /* every other column */
	ASSERT_FALSE(is_tensor_contiguous(2, stepped_dims, stepped_strides));
}

/* HLP-20: a size-1 dim's stride never matters */
static void test_is_tensor_contiguous_ignores_size_one_dims(void) {
	const size_t column_dims[] = {5, 1};
	const size_t odd_strides[] = {1, 7}; /* the 7 is never used: there's only one column */
	ASSERT_TRUE(is_tensor_contiguous(2, column_dims, odd_strides));

	const size_t row_dims[] = {1, 4};
	const size_t odd_row_strides[] = {99, 1};
	ASSERT_TRUE(is_tensor_contiguous(2, row_dims, odd_row_strides));
}

/* HLP-21: the float32 matmul kernel on its own */
static void test_gemm_2d_kernel_f32(void) {
	const float a[] = {1, 2, 3, 4, 5, 6};	 /* [2, 3] */
	const float b[] = {7, 8, 9, 10, 11, 12}; /* [3, 2] */
	const float expected[] = {58, 64, 139, 154};
	float out[4] = {0};

	/* plain product: alpha 1, beta 0 */
	gemm_2d_kernel_f32(2, 3, 2, a, 3, 1, b, 2, 1, out, 2, 1, 1.0f, 0.0f);
	for (size_t i = 0; i < 4; i++) {
		ASSERT_EQ_FLOAT(out[i], expected[i], 0.0);
	}

	/* beta 1 adds to what's already there (how gradients accumulate) */
	for (size_t i = 0; i < 4; i++) {
		out[i] = 1.0f;
	}
	gemm_2d_kernel_f32(2, 3, 2, a, 3, 1, b, 2, 1, out, 2, 1, 1.0f, 1.0f);
	const float expected_accumulated[] = {59, 65, 140, 155};
	for (size_t i = 0; i < 4; i++) {
		ASSERT_EQ_FLOAT(out[i], expected_accumulated[i], 0.0);
	}

	/* alpha 2 scales the product; beta 0 must ignore the garbage already there */
	for (size_t i = 0; i < 4; i++) {
		out[i] = 12345.0f;
	}
	gemm_2d_kernel_f32(2, 3, 2, a, 3, 1, b, 2, 1, out, 2, 1, 2.0f, 0.0f);
	const float expected_doubled[] = {116, 128, 278, 308};
	for (size_t i = 0; i < 4; i++) {
		ASSERT_EQ_FLOAT(out[i], expected_doubled[i], 0.0);
	}

	/* a stored transposed: the same matrix, read through swapped strides */
	const float a_transposed[] = {1, 4, 2, 5, 3, 6}; /* [3, 2] in memory */
	gemm_2d_kernel_f32(2, 3, 2, a_transposed, 1, 2, b, 2, 1, out, 2, 1, 1.0f, 0.0f);
	for (size_t i = 0; i < 4; i++) {
		ASSERT_EQ_FLOAT(out[i], expected[i], 0.0);
	}
}

/* ============================== CRE: creation ============================== */

/* CRE-01: both types get the right metadata */
static void test_init_both_dtypes(void) {
	const enum tensor_data_type types[] = {DATA_TYPE_FLOAT32, DATA_TYPE_INT64};
	const size_t dims[] = {2, 3};
	const size_t expected_strides[] = {3, 1};
	for (size_t k = 0; k < 2; k++) {
		struct tensor *t = tensor_init(types[k], 2, dims);
		REQUIRE_NOT_NULL(t);
		struct tensor_info info;
		ASSERT_STATUS(tensor_info(t, &info), TENSOR_OK);
		ASSERT_TRUE(info.dtype == types[k]);
		ASSERT_EQ_SIZE_T(info.n_elements, 6);
		ASSERT_EQ_SIZE_T_ARRAY(info.strides, expected_strides, 2);
		ASSERT_TRUE(info.is_contiguous);
		ASSERT_FALSE(info.is_view);
		ASSERT_TRUE(t->st->size_in_bytes >= 6 * tensor_data_type_size(types[k]));
		tensor_free(t);
	}
}

/* CRE-02: zero and one, for both types */
static void test_init_zero_and_one(void) {
	const size_t dims[] = {2, 2};
	struct tensor *zero_f = tensor_init_zero(DATA_TYPE_FLOAT32, 2, dims);
	struct tensor *one_f = tensor_init_one(DATA_TYPE_FLOAT32, 2, dims);
	struct tensor *zero_i = tensor_init_zero(DATA_TYPE_INT64, 2, dims);
	struct tensor *one_i = tensor_init_one(DATA_TYPE_INT64, 2, dims);
	REQUIRE_NOT_NULL(zero_f);
	REQUIRE_NOT_NULL(one_f);
	REQUIRE_NOT_NULL(zero_i);
	REQUIRE_NOT_NULL(one_i);

	const float zeros_f[] = {0, 0, 0, 0};
	const float ones_f[] = {1, 1, 1, 1};
	const int64_t zeros_i[] = {0, 0, 0, 0};
	const int64_t ones_i[] = {1, 1, 1, 1};
	assert_f32_2d(zero_f, zeros_f, 0.0);
	assert_f32_2d(one_f, ones_f, 0.0);
	assert_i64_2d(zero_i, zeros_i);
	assert_i64_2d(one_i, ones_i);

	tensor_free(one_i);
	tensor_free(zero_i);
	tensor_free(one_f);
	tensor_free(zero_f);
}

/* CRE-03: typed fills */
static void test_init_fill(void) {
	const size_t dims[] = {2, 2};
	struct tensor *f = tensor_init_fill_f32(2, dims, 2.5f);
	struct tensor *i = tensor_init_fill_i64(2, dims, -7);
	REQUIRE_NOT_NULL(f);
	REQUIRE_NOT_NULL(i);
	const float expected_f[] = {2.5f, 2.5f, 2.5f, 2.5f};
	const int64_t expected_i[] = {-7, -7, -7, -7};
	assert_f32_2d(f, expected_f, 0.0);
	assert_i64_2d(i, expected_i);
	tensor_free(i);
	tensor_free(f);
}

/* CRE-04: eye, for both types */
static void test_init_eye(void) {
	const size_t dims[] = {3, 3};
	struct tensor *f = tensor_init_eye(DATA_TYPE_FLOAT32, 2, dims);
	struct tensor *i = tensor_init_eye(DATA_TYPE_INT64, 2, dims);
	REQUIRE_NOT_NULL(f);
	REQUIRE_NOT_NULL(i);
	const float expected_f[] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
	const int64_t expected_i[] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
	assert_f32_2d(f, expected_f, 0.0);
	assert_i64_2d(i, expected_i);
	tensor_free(i);
	tensor_free(f);
}

/* CRE-05: the element count fits in size_t, but its size in bytes does not */
static void test_init_rejects_byte_overflow(void) {
	const size_t dims[] = {SIZE_MAX / 8 + 1, 1};
	tensor_clear_error();
	test_silence_errors();
	struct tensor *t = tensor_init(DATA_TYPE_INT64, 2, dims);
	test_restore_errors();
	ASSERT_TRUE(t == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_OVERFLOW);
	tensor_free(t);
}

/* CRE-06: an unknown data type is rejected */
static void test_init_rejects_unknown_dtype(void) {
	const size_t dims[] = {2, 2};
	tensor_clear_error();
	test_silence_errors();
	struct tensor *t = tensor_init((enum tensor_data_type)99, 2, dims);
	test_restore_errors();
	ASSERT_TRUE(t == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_DTYPE);
	tensor_free(t);
}

/* CRE-07: bias is a floating [1, n] of zeros, and refuses integer types */
static void test_init_bias(void) {
	struct tensor *bias = tensor_init_bias(DATA_TYPE_FLOAT32, 4);
	REQUIRE_NOT_NULL(bias);
	ASSERT_EQ_SIZE_T(bias->dims[0], 1);
	ASSERT_EQ_SIZE_T(bias->dims[1], 4);
	const float zeros[] = {0, 0, 0, 0};
	assert_f32_2d(bias, zeros, 0.0);
	tensor_free(bias);

	tensor_clear_error();
	test_silence_errors();
	struct tensor *integer_bias = tensor_init_bias(DATA_TYPE_INT64, 4);
	test_restore_errors();
	ASSERT_TRUE(integer_bias == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_DTYPE);
	tensor_free(integer_bias);
}

/* CRE-08: Kaiming uniform stays inside +-sqrt(6 / fan_in) */
static void test_init_kaiming_uniform_range(void) {
	struct rand_state *rng = rng_from_seed(42);
	REQUIRE_NOT_NULL(rng);
	const size_t dims[] = {50, 10};
	struct tensor *w = tensor_init_rand_kaiming_uniform_f32(rng, 2, dims);
	REQUIRE_NOT_NULL(w);
	const float limit = sqrtf(6.0f / 50.0f);
	bool any_nonzero = false;
	for (size_t k = 0; k < w->n_elements; k++) {
		const float value = ((const float *)w->data_ptr)[k];
		ASSERT_TRUE(value >= -limit && value <= limit);
		if (value != 0.0f) {
			any_nonzero = true;
		}
	}
	ASSERT_TRUE(any_nonzero);
	tensor_free(w);
	rng_free(rng);
}

/* ============================== CPY: copies and fills ============================== */

/* CPY-01: clone keeps the type and the values, in new storage */
static void test_clone_int64(void) {
	const int64_t values[] = {0, 1000000000000LL, 2000000000000LL, 3000000000000LL, 4000000000000LL, 5000000000000LL};
	struct tensor *src = make_i64(2, 3, values);
	REQUIRE_NOT_NULL(src);
	struct tensor *copy = tensor_clone(src);
	REQUIRE_NOT_NULL(copy);
	ASSERT_TRUE(copy->dtype == DATA_TYPE_INT64);
	ASSERT_TRUE(copy->st != src->st);
	assert_i64_2d(copy, values); /* values beyond float32's exact range */
	tensor_free(copy);
	tensor_free(src);
}

/* CPY-02: cloning a transposed view produces a contiguous tensor in the view's order */
static void test_clone_of_transposed_view(void) {
	const float values[] = {0, 1, 2, 3, 4, 5};
	struct tensor *src = make_f32(2, 3, values);
	REQUIRE_NOT_NULL(src);
	struct tensor *transposed = tensor_transpose(src);
	REQUIRE_NOT_NULL(transposed);
	struct tensor *copy = tensor_clone(transposed);
	REQUIRE_NOT_NULL(copy);

	struct tensor_info info;
	ASSERT_STATUS(tensor_info(copy, &info), TENSOR_OK);
	ASSERT_TRUE(info.is_contiguous);
	const float expected[] = {0, 3, 1, 4, 2, 5};
	for (size_t k = 0; k < 6; k++) {
		ASSERT_EQ_FLOAT(((const float *)copy->data_ptr)[k], expected[k], 0.0);
	}

	tensor_free(copy);
	tensor_free(transposed);
	tensor_free(src);
}

/* CPY-03: copy_to refuses to copy between different types */
static void test_copy_to_rejects_dtype_mismatch(void) {
	struct tensor *integers = make_i64(2, 2, NULL);
	struct tensor *floats = make_f32(2, 2, NULL);
	REQUIRE_NOT_NULL(integers);
	REQUIRE_NOT_NULL(floats);
	tensor_clear_error();
	test_silence_errors();
	ASSERT_STATUS(tensor_copy_to(integers, floats), TENSOR_ERR_DTYPE);
	test_restore_errors();
	tensor_free(floats);
	tensor_free(integers);
}

/* CPY-04: copy_to writes through the destination's strides */
static void test_copy_to_strided_destination(void) {
	const size_t base_dims[] = {2, 3};
	const struct tensor_slice_range middle_column[] = {{0, 2, 1}, {1, 2, 1}};
	const float source_values[] = {7, 8};
	struct tensor *base = tensor_init_fill_f32(2, base_dims, -1.0f);
	struct tensor *src = make_f32(2, 1, source_values);
	REQUIRE_NOT_NULL(base);
	REQUIRE_NOT_NULL(src);
	struct tensor *column = tensor_slice(base, 2, middle_column);
	REQUIRE_NOT_NULL(column);

	ASSERT_STATUS(tensor_copy_to(src, column), TENSOR_OK);
	const float expected[] = {-1, 7, -1, -1, 8, -1};
	assert_f32_2d(base, expected, 0.0);

	tensor_free(column);
	tensor_free(src);
	tensor_free(base);
}

/* CPY-05: the dtype-agnostic fills */
static void test_fill_zero_and_one_in_place(void) {
	struct tensor *f = make_f32(2, 2, NULL);
	struct tensor *i = make_i64(2, 2, NULL);
	REQUIRE_NOT_NULL(f);
	REQUIRE_NOT_NULL(i);

	ASSERT_STATUS(tensor_fill_one_in_place(f), TENSOR_OK);
	ASSERT_STATUS(tensor_fill_one_in_place(i), TENSOR_OK);
	const float ones_f[] = {1, 1, 1, 1};
	const int64_t ones_i[] = {1, 1, 1, 1};
	assert_f32_2d(f, ones_f, 0.0);
	assert_i64_2d(i, ones_i);

	ASSERT_STATUS(tensor_fill_zero_in_place(f), TENSOR_OK);
	ASSERT_STATUS(tensor_fill_zero_in_place(i), TENSOR_OK);
	const float zeros_f[] = {0, 0, 0, 0};
	const int64_t zeros_i[] = {0, 0, 0, 0};
	assert_f32_2d(f, zeros_f, 0.0);
	assert_i64_2d(i, zeros_i);

	tensor_free(i);
	tensor_free(f);
}

/* CPY-06: a typed fill refuses the other type */
static void test_fill_f32_rejects_int64(void) {
	struct tensor *i = make_i64(2, 2, NULL);
	REQUIRE_NOT_NULL(i);
	tensor_clear_error();
	test_silence_errors();
	ASSERT_STATUS(tensor_fill_in_place_f32(i, 1.0f), TENSOR_ERR_DTYPE);
	test_restore_errors();
	tensor_free(i);
}

/* ============================== VIEW: views ============================== */

/* VIEW-01: a view lands on the same element for both types (catches byte-vs-element offset bugs) */
static void test_view_offsets_both_dtypes(void) {
	const struct tensor_slice_range ranges[] = {{1, 3, 1}, {1, 4, 1}}; /* rows 1-2, columns 1-3 */
	struct tensor *f = make_f32(3, 4, NULL);
	struct tensor *i = make_i64(3, 4, NULL);
	REQUIRE_NOT_NULL(f);
	REQUIRE_NOT_NULL(i);
	for (size_t k = 0; k < 12; k++) {
		((float *)f->data_ptr)[k] = (float)k;
		((int64_t *)i->data_ptr)[k] = (int64_t)k;
	}

	struct tensor *f_view = tensor_slice(f, 2, ranges);
	struct tensor *i_view = tensor_slice(i, 2, ranges);
	REQUIRE_NOT_NULL(f_view);
	REQUIRE_NOT_NULL(i_view);
	ASSERT_TRUE(i_view->dtype == DATA_TYPE_INT64);
	ASSERT_EQ_FLOAT(at_f32(f_view, 0, 0), 5.0f, 0.0);
	ASSERT_TRUE(at_i64(i_view, 0, 0) == 5);
	ASSERT_TRUE(at_i64(i_view, 1, 2) == 11); /* the view's [1][2] is the original's [2][3] */

	tensor_free(i_view);
	tensor_free(f_view);
	tensor_free(i);
	tensor_free(f);
}

/* VIEW-02: a view reaching past the end of its storage is rejected */
static void test_view_rejects_out_of_bounds(void) {
	struct tensor *t = make_i64(2, 2, NULL); /* 32 bytes: exactly 4 int64 elements, no padding */
	REQUIRE_NOT_NULL(t);
	const size_t dims[] = {2, 1};
	const size_t strides[] = {1, 1};
	tensor_clear_error();
	test_silence_errors();
	struct tensor *view = tensor_view(t, 3, 2, dims, strides); /* would reach element 4 */
	test_restore_errors();
	ASSERT_TRUE(view == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_LAYOUT);
	tensor_free(view);
	tensor_free(t);
}

/* VIEW-03: reshaping a non-contiguous view is rejected */
static void test_reshape_rejects_non_contiguous(void) {
	struct tensor *t = make_f32(2, 3, NULL);
	REQUIRE_NOT_NULL(t);
	struct tensor *transposed = tensor_transpose(t);
	REQUIRE_NOT_NULL(transposed);
	const size_t dims[] = {3, 2};
	tensor_clear_error();
	test_silence_errors();
	struct tensor *reshaped = tensor_reshape(transposed, 2, dims);
	test_restore_errors();
	ASSERT_TRUE(reshaped == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_LAYOUT);
	tensor_free(reshaped);
	tensor_free(transposed);
	tensor_free(t);
}

/* VIEW-04: an expanded view cannot be written to */
static void test_expanded_view_is_read_only(void) {
	struct tensor *row = make_f32(1, 3, NULL);
	REQUIRE_NOT_NULL(row);
	const size_t dims[] = {2, 3};
	struct tensor *expanded = tensor_expand(row, 2, dims);
	REQUIRE_NOT_NULL(expanded);
	tensor_clear_error();
	test_silence_errors();
	ASSERT_STATUS(tensor_fill_one_in_place(expanded), TENSOR_ERR_LAYOUT);
	test_restore_errors();
	tensor_free(expanded);
	tensor_free(row);
}

/* ============================== OPS: elementwise ============================== */

/* OPS-01: same-shape add (the contiguous path) */
static void test_add_same_shape(void) {
	const float a_values[] = {1, 2, 3, 4};
	const float b_values[] = {10, 20, 30, 40};
	struct tensor *a = make_f32(2, 2, a_values);
	struct tensor *b = make_f32(2, 2, b_values);
	struct tensor *out = make_f32(2, 2, NULL);
	REQUIRE_NOT_NULL(a);
	REQUIRE_NOT_NULL(b);
	REQUIRE_NOT_NULL(out);
	ASSERT_STATUS(tensor_add(a, b, out), TENSOR_OK);
	const float expected[] = {11, 22, 33, 44};
	assert_f32_2d(out, expected, 0.0);
	tensor_free(out);
	tensor_free(b);
	tensor_free(a);
}

/* OPS-02: adding a bias row (the broadcast path) */
static void test_add_broadcast_bias(void) {
	const float a_values[] = {1, 2, 3, 4, 5, 6};
	const float bias_values[] = {10, 20, 30};
	struct tensor *a = make_f32(2, 3, a_values);
	struct tensor *bias = make_f32(1, 3, bias_values);
	struct tensor *out = make_f32(2, 3, NULL);
	REQUIRE_NOT_NULL(a);
	REQUIRE_NOT_NULL(bias);
	REQUIRE_NOT_NULL(out);
	ASSERT_STATUS(tensor_add(a, bias, out), TENSOR_OK);
	const float expected[] = {11, 22, 33, 14, 25, 36};
	assert_f32_2d(out, expected, 0.0);
	tensor_free(out);
	tensor_free(bias);
	tensor_free(a);
}

/* OPS-03: int64 addition is exact, even beyond float32's range */
static void test_add_int64_exact(void) {
	const int64_t a_values[] = {1000000000000LL, 2};
	const int64_t b_values[] = {3, 4000000000000LL};
	struct tensor *a = make_i64(1, 2, a_values);
	struct tensor *b = make_i64(1, 2, b_values);
	struct tensor *out = make_i64(1, 2, NULL);
	REQUIRE_NOT_NULL(a);
	REQUIRE_NOT_NULL(b);
	REQUIRE_NOT_NULL(out);
	ASSERT_STATUS(tensor_add(a, b, out), TENSOR_OK);
	const int64_t expected[] = {1000000000003LL, 4000000000002LL};
	assert_i64_2d(out, expected);
	tensor_free(out);
	tensor_free(b);
	tensor_free(a);
}

/* OPS-04: integer division is refused */
static void test_div_rejects_int64(void) {
	struct tensor *a = make_i64(1, 2, NULL);
	struct tensor *out = make_i64(1, 2, NULL);
	REQUIRE_NOT_NULL(a);
	REQUIRE_NOT_NULL(out);
	tensor_clear_error();
	test_silence_errors();
	ASSERT_STATUS(tensor_div(a, a, out), TENSOR_ERR_DTYPE);
	test_restore_errors();
	tensor_free(out);
	tensor_free(a);
}

/* OPS-05: maximum propagates NaN instead of dropping it */
static void test_maximum_propagates_nan(void) {
	const float a_values[] = {NAN, 1};
	const float b_values[] = {0, 2};
	struct tensor *a = make_f32(1, 2, a_values);
	struct tensor *b = make_f32(1, 2, b_values);
	struct tensor *out = make_f32(1, 2, NULL);
	REQUIRE_NOT_NULL(a);
	REQUIRE_NOT_NULL(b);
	REQUIRE_NOT_NULL(out);
	ASSERT_STATUS(tensor_maximum(a, b, out), TENSOR_OK);
	ASSERT_TRUE(isnan(at_f32(out, 0, 0)));
	ASSERT_EQ_FLOAT(at_f32(out, 0, 1), 2.0f, 0.0);
	tensor_free(out);
	tensor_free(b);
	tensor_free(a);
}

/* OPS-06: mixed types are refused */
static void test_binary_rejects_mixed_dtypes(void) {
	struct tensor *a = make_f32(1, 2, NULL);
	struct tensor *b = make_i64(1, 2, NULL);
	struct tensor *out = make_f32(1, 2, NULL);
	REQUIRE_NOT_NULL(a);
	REQUIRE_NOT_NULL(b);
	REQUIRE_NOT_NULL(out);
	tensor_clear_error();
	test_silence_errors();
	ASSERT_STATUS(tensor_add(a, b, out), TENSOR_ERR_DTYPE);
	test_restore_errors();
	tensor_free(out);
	tensor_free(b);
	tensor_free(a);
}

/* OPS-07: relu and tanh, with NaN passing through relu */
static void test_relu_and_tanh(void) {
	const float values[] = {-1, 0, 2, NAN};
	struct tensor *x = make_f32(1, 4, values);
	struct tensor *relu_out = make_f32(1, 4, NULL);
	REQUIRE_NOT_NULL(x);
	REQUIRE_NOT_NULL(relu_out);
	ASSERT_STATUS(tensor_relu(x, relu_out), TENSOR_OK);
	ASSERT_EQ_FLOAT(at_f32(relu_out, 0, 0), 0.0f, 0.0);
	ASSERT_EQ_FLOAT(at_f32(relu_out, 0, 1), 0.0f, 0.0);
	ASSERT_EQ_FLOAT(at_f32(relu_out, 0, 2), 2.0f, 0.0);
	ASSERT_TRUE(isnan(at_f32(relu_out, 0, 3)));

	const float tanh_values[] = {0, 1};
	struct tensor *y = make_f32(1, 2, tanh_values);
	struct tensor *tanh_out = make_f32(1, 2, NULL);
	REQUIRE_NOT_NULL(y);
	REQUIRE_NOT_NULL(tanh_out);
	ASSERT_STATUS(tensor_tanh(y, tanh_out), TENSOR_OK);
	const float expected_tanh[] = {0.0f, 0.761594f};
	assert_f32_2d(tanh_out, expected_tanh, 1e-5);

	tensor_free(tanh_out);
	tensor_free(y);
	tensor_free(relu_out);
	tensor_free(x);
}

/* OPS-08: unary ops refuse int64 instead of silently doing nothing */
static void test_unary_rejects_int64(void) {
	struct tensor *x = make_i64(1, 2, NULL);
	struct tensor *out = make_i64(1, 2, NULL);
	REQUIRE_NOT_NULL(x);
	REQUIRE_NOT_NULL(out);
	tensor_clear_error();
	test_silence_errors();
	ASSERT_STATUS(tensor_tanh(x, out), TENSOR_ERR_DTYPE);
	test_restore_errors();
	tensor_free(out);
	tensor_free(x);
}

/* OPS-09: a zero scalar is fine for every float operation */
static void test_scalar_ops_allow_zero(void) {
	const float values[] = {1, -2};
	struct tensor *x = make_f32(1, 2, values);
	struct tensor *out = make_f32(1, 2, NULL);
	REQUIRE_NOT_NULL(x);
	REQUIRE_NOT_NULL(out);

	ASSERT_STATUS(tensor_scalar_op_f32(x, out, 0.0f, TENSOR_BINARY_OP_ADD), TENSOR_OK);
	assert_f32_2d(out, values, 0.0);

	ASSERT_STATUS(tensor_scalar_op_f32(x, out, 0.0f, TENSOR_BINARY_OP_MUL), TENSOR_OK);
	const float zeros[] = {0, 0};
	for (size_t j = 0; j < 2; j++) {
		ASSERT_TRUE(at_f32(out, 0, j) == 0.0f); /* -0.0 and 0.0 compare equal */
	}
	(void)zeros;

	ASSERT_STATUS(tensor_scalar_op_f32(x, out, 0.0f, TENSOR_BINARY_OP_MAXIMUM), TENSOR_OK);
	const float expected_max[] = {1, 0};
	assert_f32_2d(out, expected_max, 0.0);

	tensor_free(out);
	tensor_free(x);
}

/* OPS-10: integer scalar division is refused */
static void test_scalar_div_rejects_int64(void) {
	struct tensor *x = make_i64(1, 2, NULL);
	struct tensor *out = make_i64(1, 2, NULL);
	REQUIRE_NOT_NULL(x);
	REQUIRE_NOT_NULL(out);
	tensor_clear_error();
	test_silence_errors();
	ASSERT_STATUS(tensor_scalar_op_i64(x, out, 2, TENSOR_BINARY_OP_DIV), TENSOR_ERR_DTYPE);
	test_restore_errors();
	tensor_free(out);
	tensor_free(x);
}

/* OPS-11: a unary op reading a transposed view (the strided path) */
static void test_relu_on_transposed_view(void) {
	const float values[] = {-1, 2, -3, 4, -5, 6};
	struct tensor *x = make_f32(2, 3, values);
	REQUIRE_NOT_NULL(x);
	struct tensor *transposed = tensor_transpose(x); /* [[-1, 4], [2, -5], [-3, 6]] */
	struct tensor *out = make_f32(3, 2, NULL);
	REQUIRE_NOT_NULL(transposed);
	REQUIRE_NOT_NULL(out);
	ASSERT_STATUS(tensor_relu(transposed, out), TENSOR_OK);
	const float expected[] = {0, 4, 2, 0, 0, 6};
	assert_f32_2d(out, expected, 0.0);
	tensor_free(out);
	tensor_free(transposed);
	tensor_free(x);
}

/* ============================== RED: reductions ============================== */

/* RED-01: sum_all, for both types */
static void test_sum_all_both_dtypes(void) {
	const float f_values[] = {1, 2, 3, 4};
	const int64_t i_values[] = {1, 2, 3, 4};
	struct tensor *f = make_f32(2, 2, f_values);
	struct tensor *i = make_i64(2, 2, i_values);
	struct tensor *f_out = make_f32(1, 1, NULL);
	struct tensor *i_out = make_i64(1, 1, NULL);
	REQUIRE_NOT_NULL(f);
	REQUIRE_NOT_NULL(i);
	REQUIRE_NOT_NULL(f_out);
	REQUIRE_NOT_NULL(i_out);
	ASSERT_STATUS(tensor_sum_all(f, f_out), TENSOR_OK);
	ASSERT_STATUS(tensor_sum_all(i, i_out), TENSOR_OK);
	ASSERT_EQ_FLOAT(at_f32(f_out, 0, 0), 10.0f, 0.0);
	ASSERT_TRUE(at_i64(i_out, 0, 0) == 10);
	tensor_free(i_out);
	tensor_free(f_out);
	tensor_free(i);
	tensor_free(f);
}

/* RED-02: sum_all refuses mixed types */
static void test_sum_all_rejects_mixed_dtypes(void) {
	struct tensor *f = make_f32(2, 2, NULL);
	struct tensor *i_out = make_i64(1, 1, NULL);
	REQUIRE_NOT_NULL(f);
	REQUIRE_NOT_NULL(i_out);
	tensor_clear_error();
	test_silence_errors();
	ASSERT_STATUS(tensor_sum_all(f, i_out), TENSOR_ERR_DTYPE);
	test_restore_errors();
	tensor_free(i_out);
	tensor_free(f);
}

/* RED-03: summing along each axis */
static void test_sum_along_axis(void) {
	const float values[] = {1, 2, 3, 4, 5, 6};
	struct tensor *src = make_f32(2, 3, values);
	REQUIRE_NOT_NULL(src);
	const size_t rows_dims[] = {1, 3};
	const size_t columns_dims[] = {2, 1};
	struct tensor *down_columns = tensor_init_zero(DATA_TYPE_FLOAT32, 2, rows_dims);
	struct tensor *across_rows = tensor_init_zero(DATA_TYPE_FLOAT32, 2, columns_dims);
	REQUIRE_NOT_NULL(down_columns);
	REQUIRE_NOT_NULL(across_rows);

	ASSERT_STATUS(tensor_sum_along_axis_and_add_to(src, 0, down_columns), TENSOR_OK);
	ASSERT_STATUS(tensor_sum_along_axis_and_add_to(src, 1, across_rows), TENSOR_OK);
	const float expected_axis_0[] = {5, 7, 9};
	const float expected_axis_1[] = {6, 15};
	assert_f32_2d(down_columns, expected_axis_0, 0.0);
	assert_f32_2d(across_rows, expected_axis_1, 0.0);

	tensor_free(across_rows);
	tensor_free(down_columns);
	tensor_free(src);
}

/* RED-04: the broadcast backward sums down to the bias shape, and accumulates */
static void test_sum_over_broadcast_axes(void) {
	const float values[] = {1, 2, 3, 4, 5, 6};
	struct tensor *grad = make_f32(2, 3, values);
	const size_t bias_dims[] = {1, 3};
	struct tensor *bias_grad = tensor_init_zero(DATA_TYPE_FLOAT32, 2, bias_dims);
	REQUIRE_NOT_NULL(grad);
	REQUIRE_NOT_NULL(bias_grad);

	ASSERT_STATUS(tensor_sum_over_broadcast_axes_add_to(grad, bias_grad), TENSOR_OK);
	const float expected_once[] = {5, 7, 9};
	assert_f32_2d(bias_grad, expected_once, 0.0);

	ASSERT_STATUS(tensor_sum_over_broadcast_axes_add_to(grad, bias_grad), TENSOR_OK);
	const float expected_twice[] = {10, 14, 18};
	assert_f32_2d(bias_grad, expected_twice, 0.0);

	tensor_free(bias_grad);
	tensor_free(grad);
}

/* ============================== MM: matmul ============================== */

/* MM-01, MM-02: plain matmul, then matmul_add_to accumulating */
static void test_matmul_and_add_to(void) {
	const float a_values[] = {1, 2, 3, 4, 5, 6};
	const float b_values[] = {7, 8, 9, 10, 11, 12};
	struct tensor *a = make_f32(2, 3, a_values);
	struct tensor *b = make_f32(3, 2, b_values);
	struct tensor *out = make_f32(2, 2, NULL);
	REQUIRE_NOT_NULL(a);
	REQUIRE_NOT_NULL(b);
	REQUIRE_NOT_NULL(out);

	ASSERT_STATUS(tensor_matmul(a, b, out), TENSOR_OK);
	const float expected[] = {58, 64, 139, 154};
	assert_f32_2d(out, expected, 0.0);

	ASSERT_STATUS(tensor_fill_one_in_place(out), TENSOR_OK);
	ASSERT_STATUS(tensor_matmul_add_to(a, b, out), TENSOR_OK);
	const float expected_accumulated[] = {59, 65, 140, 155};
	assert_f32_2d(out, expected_accumulated, 0.0);

	tensor_free(out);
	tensor_free(b);
	tensor_free(a);
}

/* MM-03: a batch of 2 against one shared matrix (catches wrong batch offsets) */
static void test_matmul_batched_shared_weight(void) {
	const size_t a_dims[] = {2, 2, 3};
	const size_t out_dims[] = {2, 2, 2};
	const float a_values[] = {1, 2, 3, 4, 5, 6,	 /* batch 0 */
							  1, 1, 1, 1, 1, 1}; /* batch 1 */
	const float b_values[] = {7, 8, 9, 10, 11, 12};
	struct tensor *a = tensor_init(DATA_TYPE_FLOAT32, 3, a_dims);
	struct tensor *b = make_f32(3, 2, b_values);
	struct tensor *out = tensor_init(DATA_TYPE_FLOAT32, 3, out_dims);
	REQUIRE_NOT_NULL(a);
	REQUIRE_NOT_NULL(b);
	REQUIRE_NOT_NULL(out);
	memcpy(a->data_ptr, a_values, sizeof(a_values));

	ASSERT_STATUS(tensor_matmul(a, b, out), TENSOR_OK);
	const float expected[] = {58, 64, 139, 154, /* batch 0 */
							  27, 30, 27,  30}; /* batch 1: column sums of b */
	for (size_t k = 0; k < 8; k++) {
		ASSERT_EQ_FLOAT(((const float *)out->data_ptr)[k], expected[k], 0.0);
	}

	tensor_free(out);
	tensor_free(b);
	tensor_free(a);
}

/* MM-04: an input given as a transposed view gives the same product */
static void test_matmul_transposed_input(void) {
	const float a_stored_transposed[] = {1, 4, 2, 5, 3, 6}; /* [3, 2]; its transpose is [[1,2,3],[4,5,6]] */
	const float b_values[] = {7, 8, 9, 10, 11, 12};
	struct tensor *a_storage = make_f32(3, 2, a_stored_transposed);
	struct tensor *b = make_f32(3, 2, b_values);
	struct tensor *out = make_f32(2, 2, NULL);
	REQUIRE_NOT_NULL(a_storage);
	REQUIRE_NOT_NULL(b);
	REQUIRE_NOT_NULL(out);
	struct tensor *a = tensor_transpose(a_storage);
	REQUIRE_NOT_NULL(a);

	ASSERT_STATUS(tensor_matmul(a, b, out), TENSOR_OK);
	const float expected[] = {58, 64, 139, 154};
	assert_f32_2d(out, expected, 0.0);

	tensor_free(a);
	tensor_free(out);
	tensor_free(b);
	tensor_free(a_storage);
}

/* MM-05: an output sharing storage with an input is refused */
static void test_matmul_rejects_aliasing(void) {
	struct tensor *a = make_f32(2, 2, NULL);
	struct tensor *b = make_f32(2, 2, NULL);
	REQUIRE_NOT_NULL(a);
	REQUIRE_NOT_NULL(b);
	struct tensor *alias = tensor_copy(a); /* a new struct over a's storage */
	REQUIRE_NOT_NULL(alias);
	tensor_clear_error();
	test_silence_errors();
	ASSERT_STATUS(tensor_matmul(a, b, alias), TENSOR_ERR_LAYOUT);
	test_restore_errors();
	tensor_free(alias);
	tensor_free(b);
	tensor_free(a);
}

/* ============================== LOSS: losses and activation backwards ============================== */

/* LOSS-01, LOSS-02: mse and its backward (accumulating) */
static void test_mse_forward_and_backward(void) {
	const float prediction_values[] = {1, 3};
	const float target_values[] = {0, 1};
	struct tensor *prediction = make_f32(2, 1, prediction_values);
	struct tensor *target = make_f32(2, 1, target_values);
	struct tensor *loss = make_f32(1, 1, NULL);
	struct tensor *grad_out = tensor_init_fill_f32(2, (const size_t[]){1, 1}, 1.0f);
	struct tensor *grad_in = tensor_init_zero(DATA_TYPE_FLOAT32, 2, (const size_t[]){2, 1});
	REQUIRE_NOT_NULL(prediction);
	REQUIRE_NOT_NULL(target);
	REQUIRE_NOT_NULL(loss);
	REQUIRE_NOT_NULL(grad_out);
	REQUIRE_NOT_NULL(grad_in);

	ASSERT_STATUS(tensor_mse(prediction, target, loss), TENSOR_OK);
	ASSERT_EQ_FLOAT(at_f32(loss, 0, 0), 2.5f, 1e-6);

	ASSERT_STATUS(tensor_mse_backward_add_to(prediction, target, grad_out, grad_in), TENSOR_OK);
	const float expected_once[] = {1, 2};
	assert_f32_2d(grad_in, expected_once, 1e-6);

	ASSERT_STATUS(tensor_mse_backward_add_to(prediction, target, grad_out, grad_in), TENSOR_OK);
	const float expected_twice[] = {2, 4};
	assert_f32_2d(grad_in, expected_twice, 1e-6);

	tensor_free(grad_in);
	tensor_free(grad_out);
	tensor_free(loss);
	tensor_free(target);
	tensor_free(prediction);
}

/* LOSS-03, LOSS-04: hard-label cross-entropy on [[2, 0]] with label 0 */
static void test_softmax_ce_hard_known_values(void) {
	const float logits_values[] = {2, 0};
	const int64_t label_values[] = {0};
	struct tensor *logits = make_f32(1, 2, logits_values);
	struct tensor *labels = make_i64(1, 1, label_values);
	struct tensor *loss = make_f32(1, 1, NULL);
	struct tensor *probabilities = make_f32(1, 2, NULL);
	struct tensor *grad_out = tensor_init_fill_f32(2, (const size_t[]){1, 1}, 1.0f);
	struct tensor *grad_in = tensor_init_zero(DATA_TYPE_FLOAT32, 2, (const size_t[]){1, 2});
	REQUIRE_NOT_NULL(logits);
	REQUIRE_NOT_NULL(labels);
	REQUIRE_NOT_NULL(loss);
	REQUIRE_NOT_NULL(probabilities);
	REQUIRE_NOT_NULL(grad_out);
	REQUIRE_NOT_NULL(grad_in);

	ASSERT_STATUS(tensor_softmax_cross_entropy_hard_labels(logits, labels, loss, probabilities), TENSOR_OK);
	ASSERT_EQ_FLOAT(at_f32(loss, 0, 0), 0.126928f, 1e-5);
	const float expected_probabilities[] = {0.880797f, 0.119203f};
	assert_f32_2d(probabilities, expected_probabilities, 1e-5);

	ASSERT_STATUS(tensor_softmax_cross_entropy_hard_labels_backward_add_to(probabilities, labels, grad_out, grad_in), TENSOR_OK);
	const float expected_grad[] = {-0.119203f, 0.119203f};
	assert_f32_2d(grad_in, expected_grad, 1e-5);

	tensor_free(grad_in);
	tensor_free(grad_out);
	tensor_free(probabilities);
	tensor_free(loss);
	tensor_free(labels);
	tensor_free(logits);
}

/* LOSS-05: hard labels and one-hot soft labels give exactly the same loss and gradient */
static void test_softmax_ce_hard_matches_soft(void) {
	const float logits_values[] = {2.0f, 0.0f, 1.0f, 0.5f, 1.5f, -1.0f};
	const int64_t label_values[] = {2, 1};
	struct tensor *logits = make_f32(2, 3, logits_values);
	struct tensor *labels = make_i64(2, 1, label_values);
	struct tensor *targets = make_f32(2, 3, NULL);
	struct tensor *loss_hard = make_f32(1, 1, NULL);
	struct tensor *loss_soft = make_f32(1, 1, NULL);
	struct tensor *probabilities_hard = make_f32(2, 3, NULL);
	struct tensor *probabilities_soft = make_f32(2, 3, NULL);
	struct tensor *grad_out = tensor_init_fill_f32(2, (const size_t[]){1, 1}, 1.0f);
	struct tensor *grad_hard = tensor_init_zero(DATA_TYPE_FLOAT32, 2, (const size_t[]){2, 3});
	struct tensor *grad_soft = tensor_init_zero(DATA_TYPE_FLOAT32, 2, (const size_t[]){2, 3});
	REQUIRE_NOT_NULL(logits);
	REQUIRE_NOT_NULL(labels);
	REQUIRE_NOT_NULL(targets);
	REQUIRE_NOT_NULL(loss_hard);
	REQUIRE_NOT_NULL(loss_soft);
	REQUIRE_NOT_NULL(probabilities_hard);
	REQUIRE_NOT_NULL(probabilities_soft);
	REQUIRE_NOT_NULL(grad_out);
	REQUIRE_NOT_NULL(grad_hard);
	REQUIRE_NOT_NULL(grad_soft);

	ASSERT_STATUS(tensor_one_hot_encode(labels, targets), TENSOR_OK);
	ASSERT_STATUS(tensor_softmax_cross_entropy_hard_labels(logits, labels, loss_hard, probabilities_hard), TENSOR_OK);
	ASSERT_STATUS(tensor_softmax_cross_entropy_soft_labels(logits, targets, loss_soft, probabilities_soft), TENSOR_OK);
	ASSERT_EQ_FLOAT(at_f32(loss_hard, 0, 0), at_f32(loss_soft, 0, 0), 0.0);

	ASSERT_STATUS(tensor_softmax_cross_entropy_hard_labels_backward_add_to(probabilities_hard, labels, grad_out, grad_hard), TENSOR_OK);
	ASSERT_STATUS(tensor_softmax_cross_entropy_soft_labels_backward_add_to(probabilities_soft, targets, grad_out, grad_soft), TENSOR_OK);
	for (size_t i = 0; i < 2; i++) {
		for (size_t j = 0; j < 3; j++) {
			ASSERT_EQ_FLOAT(at_f32(grad_hard, i, j), at_f32(grad_soft, i, j), 0.0);
		}
	}

	tensor_free(grad_soft);
	tensor_free(grad_hard);
	tensor_free(grad_out);
	tensor_free(probabilities_soft);
	tensor_free(probabilities_hard);
	tensor_free(loss_soft);
	tensor_free(loss_hard);
	tensor_free(targets);
	tensor_free(labels);
	tensor_free(logits);
}

/* LOSS-06: a negative label is rejected before anything is written */
static void test_softmax_ce_rejects_negative_label(void) {
	const int64_t label_values[] = {-1, 0};
	struct tensor *logits = tensor_init_zero(DATA_TYPE_FLOAT32, 2, (const size_t[]){2, 2});
	struct tensor *labels = make_i64(2, 1, label_values);
	struct tensor *loss = tensor_init_fill_f32(2, (const size_t[]){1, 1}, 7.0f);
	struct tensor *probabilities = tensor_init_fill_f32(2, (const size_t[]){2, 2}, 7.0f);
	REQUIRE_NOT_NULL(logits);
	REQUIRE_NOT_NULL(labels);
	REQUIRE_NOT_NULL(loss);
	REQUIRE_NOT_NULL(probabilities);

	tensor_clear_error();
	test_silence_errors();
	ASSERT_STATUS(tensor_softmax_cross_entropy_hard_labels(logits, labels, loss, probabilities), TENSOR_ERR_ARGUMENT);
	test_restore_errors();

	ASSERT_EQ_FLOAT(at_f32(loss, 0, 0), 7.0f, 0.0);
	const float untouched[] = {7, 7, 7, 7};
	assert_f32_2d(probabilities, untouched, 0.0);

	tensor_free(probabilities);
	tensor_free(loss);
	tensor_free(labels);
	tensor_free(logits);
}

/* LOSS-07: labels given as a view (a batch sliced from the full set) read the right values */
static void test_softmax_ce_labels_as_view(void) {
	const float logits_values[] = {2.0f, 0.0f, 1.0f, 0.5f, 1.5f, -1.0f};
	const int64_t all_label_values[] = {0, 1, 2, 1};
	const int64_t fresh_label_values[] = {2, 1};
	const struct tensor_slice_range last_two_rows[] = {{2, 4, 1}, {0, 1, 1}};
	struct tensor *logits = make_f32(2, 3, logits_values);
	struct tensor *all_labels = make_i64(4, 1, all_label_values);
	struct tensor *fresh_labels = make_i64(2, 1, fresh_label_values);
	struct tensor *loss_from_view = make_f32(1, 1, NULL);
	struct tensor *loss_from_fresh = make_f32(1, 1, NULL);
	REQUIRE_NOT_NULL(logits);
	REQUIRE_NOT_NULL(all_labels);
	REQUIRE_NOT_NULL(fresh_labels);
	REQUIRE_NOT_NULL(loss_from_view);
	REQUIRE_NOT_NULL(loss_from_fresh);

	struct tensor *batch_labels = tensor_slice(all_labels, 2, last_two_rows); /* [[2], [1]] */
	REQUIRE_NOT_NULL(batch_labels);
	ASSERT_STATUS(tensor_softmax_cross_entropy_hard_labels(logits, batch_labels, loss_from_view, NULL), TENSOR_OK);
	ASSERT_STATUS(tensor_softmax_cross_entropy_hard_labels(logits, fresh_labels, loss_from_fresh, NULL), TENSOR_OK);
	ASSERT_EQ_FLOAT(at_f32(loss_from_view, 0, 0), at_f32(loss_from_fresh, 0, 0), 0.0);

	tensor_free(batch_labels);
	tensor_free(loss_from_fresh);
	tensor_free(loss_from_view);
	tensor_free(fresh_labels);
	tensor_free(all_labels);
	tensor_free(logits);
}

/* LOSS-08: soft targets whose row doesn't sum to 1 are rejected */
static void test_softmax_ce_soft_rejects_bad_targets(void) {
	const float target_values[] = {0.5f, 0.4f};
	struct tensor *logits = tensor_init_zero(DATA_TYPE_FLOAT32, 2, (const size_t[]){1, 2});
	struct tensor *targets = make_f32(1, 2, target_values);
	struct tensor *loss = make_f32(1, 1, NULL);
	REQUIRE_NOT_NULL(logits);
	REQUIRE_NOT_NULL(targets);
	REQUIRE_NOT_NULL(loss);
	tensor_clear_error();
	test_silence_errors();
	ASSERT_STATUS(tensor_softmax_cross_entropy_soft_labels(logits, targets, loss, NULL), TENSOR_ERR_ARGUMENT);
	test_restore_errors();
	tensor_free(loss);
	tensor_free(targets);
	tensor_free(logits);
}

/* LOSS-09: tanh backward uses tanh's own output: grad * (1 - y^2) */
static void test_tanh_backward(void) {
	const float output_values[] = {0.0f, 0.5f};
	struct tensor *output = make_f32(1, 2, output_values);
	struct tensor *grad_out = tensor_init_fill_f32(2, (const size_t[]){1, 2}, 1.0f);
	struct tensor *grad_in = tensor_init_zero(DATA_TYPE_FLOAT32, 2, (const size_t[]){1, 2});
	REQUIRE_NOT_NULL(output);
	REQUIRE_NOT_NULL(grad_out);
	REQUIRE_NOT_NULL(grad_in);
	ASSERT_STATUS(tensor_tanh_backward_add_to(output, grad_out, grad_in), TENSOR_OK);
	const float expected[] = {1.0f, 0.75f};
	assert_f32_2d(grad_in, expected, 1e-6);
	tensor_free(grad_in);
	tensor_free(grad_out);
	tensor_free(output);
}

/* LOSS-10: relu backward passes the gradient only where the input was positive */
static void test_relu_backward(void) {
	const float input_values[] = {-1.0f, 2.0f};
	struct tensor *input = make_f32(1, 2, input_values);
	struct tensor *grad_out = tensor_init_fill_f32(2, (const size_t[]){1, 2}, 5.0f);
	struct tensor *grad_in = tensor_init_zero(DATA_TYPE_FLOAT32, 2, (const size_t[]){1, 2});
	REQUIRE_NOT_NULL(input);
	REQUIRE_NOT_NULL(grad_out);
	REQUIRE_NOT_NULL(grad_in);
	ASSERT_STATUS(tensor_relu_backward_add_to(input, grad_out, grad_in), TENSOR_OK);
	const float expected[] = {0.0f, 5.0f};
	assert_f32_2d(grad_in, expected, 0.0);
	tensor_free(grad_in);
	tensor_free(grad_out);
	tensor_free(input);
}

/* ============================== MISC: one-hot, argmax, count, sgd, item ============================== */

/* MISC-01: one-hot, and an out-of-range label leaving the output untouched */
static void test_one_hot(void) {
	const int64_t label_values[] = {2, 0};
	struct tensor *labels = make_i64(2, 1, label_values);
	struct tensor *out = make_f32(2, 3, NULL);
	REQUIRE_NOT_NULL(labels);
	REQUIRE_NOT_NULL(out);
	ASSERT_STATUS(tensor_one_hot_encode(labels, out), TENSOR_OK);
	const float expected[] = {0, 0, 1, 1, 0, 0};
	assert_f32_2d(out, expected, 0.0);

	const int64_t bad_label_values[] = {3, 0};
	struct tensor *bad_labels = make_i64(2, 1, bad_label_values);
	REQUIRE_NOT_NULL(bad_labels);
	ASSERT_STATUS(tensor_fill_in_place_f32(out, 7.0f), TENSOR_OK);
	tensor_clear_error();
	test_silence_errors();
	ASSERT_STATUS(tensor_one_hot_encode(bad_labels, out), TENSOR_ERR_ARGUMENT);
	test_restore_errors();
	const float untouched[] = {7, 7, 7, 7, 7, 7};
	assert_f32_2d(out, untouched, 0.0);

	tensor_free(bad_labels);
	tensor_free(out);
	tensor_free(labels);
}

/* MISC-02: argmax writes through the output's strides (one column of a wider tensor) */
static void test_argmax_into_strided_view(void) {
	const float src_values[] = {1, 9, 3,  /* max at 1 */
								7, 2, 5}; /* max at 0 */
	const struct tensor_slice_range middle_column[] = {{0, 2, 1}, {1, 2, 1}};
	struct tensor *src = make_f32(2, 3, src_values);
	struct tensor *base = tensor_init_fill_i64(2, (const size_t[]){2, 3}, -9);
	REQUIRE_NOT_NULL(src);
	REQUIRE_NOT_NULL(base);
	struct tensor *out = tensor_slice(base, 2, middle_column); /* [2, 1], strides {3, 1} */
	REQUIRE_NOT_NULL(out);

	ASSERT_STATUS(tensor_argmax_along_axis(src, 1, out), TENSOR_OK);
	const int64_t expected[] = {-9, 1, -9, -9, 0, -9}; /* only the middle column changed */
	assert_i64_2d(base, expected);

	tensor_free(out);
	tensor_free(base);
	tensor_free(src);
}

/* MISC-03: argmax along axis 0 */
static void test_argmax_axis_0(void) {
	const float src_values[] = {1, 9, 5, 2, 3, 8};
	struct tensor *src = make_f32(3, 2, src_values);
	struct tensor *out = make_i64(1, 2, NULL);
	REQUIRE_NOT_NULL(src);
	REQUIRE_NOT_NULL(out);
	ASSERT_STATUS(tensor_argmax_along_axis(src, 0, out), TENSOR_OK);
	const int64_t expected[] = {1, 0}; /* column 0: 5 is largest; column 1: 9 */
	assert_i64_2d(out, expected);
	tensor_free(out);
	tensor_free(src);
}

/* MISC-04: global argmax: first occurrence wins ties, positions in the view's own order */
static void test_argmax_global(void) {
	const float tie_values[] = {1, 5, 5, 2};
	struct tensor *ties = make_f32(2, 2, tie_values);
	REQUIRE_NOT_NULL(ties);
	size_t position = 99;
	ASSERT_STATUS(tensor_argmax_global(ties, &position), TENSOR_OK);
	ASSERT_EQ_SIZE_T(position, 1);

	const float values[] = {1, 2, 3, 9};
	struct tensor *t = make_f32(2, 2, values);
	REQUIRE_NOT_NULL(t);
	struct tensor *transposed = tensor_transpose(t); /* [[1, 3], [2, 9]] */
	REQUIRE_NOT_NULL(transposed);
	ASSERT_STATUS(tensor_argmax_global(transposed, &position), TENSOR_OK);
	ASSERT_EQ_SIZE_T(position, 3);

	tensor_free(transposed);
	tensor_free(t);
	tensor_free(ties);
}

/* MISC-05: count_equal, with one side a view */
static void test_count_equal(void) {
	const int64_t prediction_values[] = {7, 2, 1};
	const int64_t all_label_values[] = {7, 2, 4, 9};
	const struct tensor_slice_range first_three_rows[] = {{0, 3, 1}, {0, 1, 1}};
	struct tensor *predictions = make_i64(3, 1, prediction_values);
	struct tensor *all_labels = make_i64(4, 1, all_label_values);
	REQUIRE_NOT_NULL(predictions);
	REQUIRE_NOT_NULL(all_labels);
	struct tensor *labels = tensor_slice(all_labels, 2, first_three_rows);
	REQUIRE_NOT_NULL(labels);

	size_t count = 99;
	ASSERT_STATUS(tensor_count_equal(predictions, labels, &count), TENSOR_OK);
	ASSERT_EQ_SIZE_T(count, 2);

	tensor_free(labels);
	tensor_free(all_labels);
	tensor_free(predictions);
}

/* MISC-06: sgd, plus its argument and dtype checks */
static void test_sgd_update(void) {
	const float param_values[] = {1.0f, 2.0f};
	const float grad_values[] = {0.5f, 1.0f};
	struct tensor *param = make_f32(1, 2, param_values);
	struct tensor *grad = make_f32(1, 2, grad_values);
	REQUIRE_NOT_NULL(param);
	REQUIRE_NOT_NULL(grad);
	ASSERT_STATUS(tensor_sgd_update(grad, 0.1f, param), TENSOR_OK);
	const float expected[] = {0.95f, 1.9f};
	assert_f32_2d(param, expected, 1e-6);

	struct tensor *integer_param = make_i64(1, 2, NULL);
	struct tensor *integer_grad = make_i64(1, 2, NULL);
	REQUIRE_NOT_NULL(integer_param);
	REQUIRE_NOT_NULL(integer_grad);
	test_silence_errors();
	tensor_clear_error();
	ASSERT_STATUS(tensor_sgd_update(grad, 0.0f, param), TENSOR_ERR_ARGUMENT);
	tensor_clear_error();
	ASSERT_STATUS(tensor_sgd_update(integer_grad, 0.1f, integer_param), TENSOR_ERR_DTYPE);
	test_restore_errors();

	tensor_free(integer_grad);
	tensor_free(integer_param);
	tensor_free(grad);
	tensor_free(param);
}

/* MISC-07: item reads a single element, and refuses the wrong shape or type */
static void test_item(void) {
	const float value[] = {3.5f};
	struct tensor *single = make_f32(1, 1, value);
	struct tensor *two = make_f32(2, 1, NULL);
	struct tensor *integer_single = make_i64(1, 1, NULL);
	REQUIRE_NOT_NULL(single);
	REQUIRE_NOT_NULL(two);
	REQUIRE_NOT_NULL(integer_single);

	float result = 0.0f;
	ASSERT_STATUS(tensor_item_f32(single, &result), TENSOR_OK);
	ASSERT_EQ_FLOAT(result, 3.5f, 0.0);

	test_silence_errors();
	tensor_clear_error();
	ASSERT_STATUS(tensor_item_f32(two, &result), TENSOR_ERR_SHAPE);
	tensor_clear_error();
	ASSERT_STATUS(tensor_item_f32(integer_single, &result), TENSOR_ERR_DTYPE);
	test_restore_errors();

	tensor_free(integer_single);
	tensor_free(two);
	tensor_free(single);
}

/* ============================== runner ============================== */

void tensor_run_tests(void) {
	/* HLP: helpers */
	RUN_TEST(test_data_type_size);
	RUN_TEST(test_data_type_is_floating);
	RUN_TEST(test_calculate_strides);
	RUN_TEST(test_calculate_total_elements);
	RUN_TEST(test_calculate_total_elements_errors);
	RUN_TEST(test_unroll_flat_index);
	RUN_TEST(test_calculate_fans);
	RUN_TEST(test_calculate_fans_rejects_zero_dim);
	RUN_TEST(test_compute_broadcast_shape);
	RUN_TEST(test_compute_broadcast_shape_zero_dims);
	RUN_TEST(test_compute_broadcast_shape_conflict);
	RUN_TEST(test_compute_expanded_strides);
	RUN_TEST(test_compute_expanded_tensor_strides);
	RUN_TEST(test_compute_expanded_strides_conflict);
	RUN_TEST(test_compute_matmul_shape);
	RUN_TEST(test_compute_matmul_shape_errors);
	RUN_TEST(test_index_advance);
	RUN_TEST(test_index_to_offset);
	RUN_TEST(test_is_tensor_contiguous);
	RUN_TEST(test_is_tensor_contiguous_ignores_size_one_dims);
	RUN_TEST(test_gemm_2d_kernel_f32);
	/* CRE: creation */
	RUN_TEST(test_init_both_dtypes);
	RUN_TEST(test_init_zero_and_one);
	RUN_TEST(test_init_fill);
	RUN_TEST(test_init_eye);
	RUN_TEST(test_init_rejects_byte_overflow);
	RUN_TEST(test_init_rejects_unknown_dtype);
	RUN_TEST(test_init_bias);
	RUN_TEST(test_init_kaiming_uniform_range);
	/* CPY: copies and fills */
	RUN_TEST(test_clone_int64);
	RUN_TEST(test_clone_of_transposed_view);
	RUN_TEST(test_copy_to_rejects_dtype_mismatch);
	RUN_TEST(test_copy_to_strided_destination);
	RUN_TEST(test_fill_zero_and_one_in_place);
	RUN_TEST(test_fill_f32_rejects_int64);
	/* VIEW: views */
	RUN_TEST(test_view_offsets_both_dtypes);
	RUN_TEST(test_view_rejects_out_of_bounds);
	RUN_TEST(test_reshape_rejects_non_contiguous);
	RUN_TEST(test_expanded_view_is_read_only);
	/* OPS: elementwise */
	RUN_TEST(test_add_same_shape);
	RUN_TEST(test_add_broadcast_bias);
	RUN_TEST(test_add_int64_exact);
	RUN_TEST(test_div_rejects_int64);
	RUN_TEST(test_maximum_propagates_nan);
	RUN_TEST(test_binary_rejects_mixed_dtypes);
	RUN_TEST(test_relu_and_tanh);
	RUN_TEST(test_unary_rejects_int64);
	RUN_TEST(test_scalar_ops_allow_zero);
	RUN_TEST(test_scalar_div_rejects_int64);
	RUN_TEST(test_relu_on_transposed_view);
	/* RED: reductions */
	RUN_TEST(test_sum_all_both_dtypes);
	RUN_TEST(test_sum_all_rejects_mixed_dtypes);
	RUN_TEST(test_sum_along_axis);
	RUN_TEST(test_sum_over_broadcast_axes);
	/* MM: matmul */
	RUN_TEST(test_matmul_and_add_to);
	RUN_TEST(test_matmul_batched_shared_weight);
	RUN_TEST(test_matmul_transposed_input);
	RUN_TEST(test_matmul_rejects_aliasing);
	/* LOSS: losses and activation backwards */
	RUN_TEST(test_mse_forward_and_backward);
	RUN_TEST(test_softmax_ce_hard_known_values);
	RUN_TEST(test_softmax_ce_hard_matches_soft);
	RUN_TEST(test_softmax_ce_rejects_negative_label);
	RUN_TEST(test_softmax_ce_labels_as_view);
	RUN_TEST(test_softmax_ce_soft_rejects_bad_targets);
	RUN_TEST(test_tanh_backward);
	RUN_TEST(test_relu_backward);
	/* MISC: one-hot, argmax, count, sgd, item */
	RUN_TEST(test_one_hot);
	RUN_TEST(test_argmax_into_strided_view);
	RUN_TEST(test_argmax_axis_0);
	RUN_TEST(test_argmax_global);
	RUN_TEST(test_count_equal);
	RUN_TEST(test_sgd_update);
	RUN_TEST(test_item);
}

#endif /* TENSOR_CORE_TEST */

/* ------------------------------------------------------------------------------------------------------------------------ */
/* ------------------------------------------------------------------------------------------------------------------------ */
/* ------------------------------------------------------------------------------------------------------------------------ */
/* ------------------------------------------------------------------------------------------------------------------------ */
