#include "internal.h"
#include "lib.h"
#include <iso646.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------------------------------------------------------ */

#define FLAG_TENSOR_CONTIGUOUS (1u << 0) // (0000 0001)
#define FLAG_TENSOR_VIEW (1u << 1)		 // (0000 0010)

static enum tensor_status calculate_strides(const size_t ndims, const size_t *dims, size_t *strides_out);
static enum tensor_status calculate_fans(const size_t ndims, const size_t *dims, size_t *fan_in, size_t *fan_out);
static enum tensor_status calculate_total_elements(const size_t ndims, const size_t *dims, size_t *n_elements);
// need this guy for multi-thread cases, when giving blocks of starting points to threads as starting points.
static void unroll_flat_index(const size_t index, const size_t ndims, const size_t *dims, size_t *out_index);
static enum tensor_status matmul_op(const struct tensor *a, const struct tensor *b, struct tensor *out, float alpha, float beta);
static void mm_2d_kernel(size_t m, size_t n, size_t k, const float *a, size_t a_row_stride, size_t a_col_stride, const float *b, size_t b_row_stride, size_t b_col_stride, float *o, size_t o_row_stride, size_t o_col_stride);
static void gemm_2d_kernel(size_t m, size_t n, size_t k, const float *a, size_t a_row_stride, size_t a_col_stride, const float *b, size_t b_row_stride, size_t b_col_stride, float *o, size_t o_row_stride, size_t o_col_stride, float alpha, float beta);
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

static float op_add(float a, float b);
static float op_sub(float a, float b);
static float op_mul(float a, float b);
static float op_div(float a, float b);
static float op_maximum(float a, float b);
static float op_minimum(float a, float b);

static float op_tanh(float x);
static float op_power(float x, float y); // x raised to the power y

struct tensor *tensor_init(const size_t ndims, const size_t *dims) {
	CHECK_OR_RETURN_NULL(ndims > 1, TENSOR_ERR_ARGUMENT, "number of dimension should be greater than one, got %zu", ndims);
	CHECK_OR_RETURN_NULL(dims != NULL, TENSOR_ERR_ARGUMENT, "dimensions array set to NULL");

	struct storage *s = NULL;
	struct tensor *t = NULL;
	size_t total_elements = 0;

	enum tensor_status status = calculate_total_elements(ndims, dims, &total_elements);
	if (status != TENSOR_OK) {
		return NULL;
	}

	s = storage_init(total_elements);
	if (!s) {
		goto cleanup;
	}

	t = (struct tensor *)calloc(1, sizeof(struct tensor));
	CHECK_OR_GOTO(t != NULL, cleanup, TENSOR_ERR_ALLOC, "cannot allocate memory for a new tensor");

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
	out->ndims = t->ndims;
	out->n_elements = t->n_elements;
	out->data_ptr = (const float *)t->data_ptr;
	out->is_contiguous = t->flags & FLAG_TENSOR_CONTIGUOUS;
	out->is_view = t->flags & FLAG_TENSOR_VIEW;
	memcpy(out->dims, t->dims, sizeof(size_t) * t->ndims);
	memcpy(out->strides, t->strides, sizeof(size_t) * t->ndims);
	return TENSOR_OK;
}

struct tensor *tensor_init_bias(size_t n_outputs) {
	CHECK_OR_RETURN_NULL(n_outputs > 0, TENSOR_ERR_ARGUMENT, "number of elements in the tensor set to zero");
	size_t dims[2] = {1, n_outputs};
	return tensor_init_zero(2, dims);
}

struct tensor *tensor_init_fill(const size_t ndims, const size_t *dims, float value) {
	struct tensor *t = tensor_init(ndims, dims);
	if (!t) {
		return NULL;
	}
	for (size_t i = 0; i < t->n_elements; i++)
		*(t->data_ptr + i) = value;
	return t;
}

struct tensor *tensor_init_zero(const size_t ndims, const size_t *dims) { return tensor_init_fill(ndims, dims, 0.0f); }

struct tensor *tensor_init_one(const size_t ndims, const size_t *dims) { return tensor_init_fill(ndims, dims, 1.0f); }

struct tensor *tensor_init_eye(const size_t ndims, const size_t *dims) {
	CHECK_OR_RETURN_NULL(dims != NULL, TENSOR_ERR_ARGUMENT, "dimension array set to NULL");
	CHECK_OR_RETURN_NULL(ndims == 2, TENSOR_ERR_ARGUMENT, "only 2 dimensional tensors are permitted for allocation using eye, given %zu", ndims);
	CHECK_OR_RETURN_NULL(dims[ndims - 1] == dims[ndims - 2], TENSOR_ERR_SHAPE, "last two dimensions of the tensors must be equal for eye, got %zu as last dimension and %zu as second to last dimension", dims[ndims - 1], dims[ndims - 2]);
	struct tensor *t = tensor_init_zero(ndims, dims);
	if (!t) {
		return NULL;
	}
	size_t col_stride = t->strides[ndims - 1];
	size_t row_stride = t->strides[ndims - 2];
	for (size_t i = 0; i < t->dims[ndims - 1]; i++) {
		*(t->data_ptr + (row_stride * i) + (col_stride * i)) = 1.0f;
	}
	return t;
}

struct tensor *tensor_init_rand_uniform(struct rand_state *rs, size_t ndims, const size_t *dims, float range_start, float range_end) {
	CHECK_OR_RETURN_NULL(rs != NULL, TENSOR_ERR_ARGUMENT, "requires a random number generator");
	CHECK_OR_RETURN_NULL(range_start != range_end, TENSOR_ERR_ARGUMENT, "range start and range end set to the same number");
	CHECK_OR_RETURN_NULL(range_start < range_end, TENSOR_ERR_ARGUMENT, "range start must be less than range end");
	struct tensor *t = tensor_init(ndims, dims);
	if (!t)
		return NULL;
	rng_linear_block_fill_uniform_f32(rs, t->data_ptr, t->n_elements, range_start, range_end);
	return t;
}

struct tensor *tensor_init_rand_normal(struct rand_state *rs, size_t ndims, const size_t *dims, float mean, float stddev) {
	CHECK_OR_RETURN_NULL(rs != NULL, TENSOR_ERR_ARGUMENT, "requires a random number generator");
	CHECK_OR_RETURN_NULL(stddev > 0, TENSOR_ERR_ARGUMENT, "standard deviation should be great than zero");
	struct tensor *t = tensor_init(ndims, dims);
	if (!t)
		return NULL;
	rng_linear_block_fill_normal_f32(rs, t->data_ptr, t->n_elements, mean, stddev);
	return t;
}

struct tensor *tensor_init_rand_kaiming_uniform(struct rand_state *rs, size_t ndims, const size_t *dims) {
	size_t fan_in, fan_out;
	if (calculate_fans(ndims, dims, &fan_in, &fan_out) != TENSOR_OK) {
		return NULL;
	}
	float limit = (float)sqrt(6.0 / (double)fan_in);
	return tensor_init_rand_uniform(rs, ndims, dims, -limit, limit);
}

struct tensor *tensor_init_rand_kaiming_normal(struct rand_state *rs, size_t ndims, const size_t *dims) {
	size_t fan_in, fan_out;
	if (calculate_fans(ndims, dims, &fan_in, &fan_out) != TENSOR_OK) {
		return NULL;
	}
	float stddev = (float)sqrt(2.0 / (double)fan_in);
	return tensor_init_rand_normal(rs, ndims, dims, 0.0f, stddev);
}

struct tensor *tensor_init_rand_glorot_uniform(struct rand_state *rs, size_t ndims, const size_t *dims) {
	size_t fan_in, fan_out;
	if (calculate_fans(ndims, dims, &fan_in, &fan_out) != TENSOR_OK) {
		return NULL;
	}
	double fan_sum = (double)fan_in + (double)fan_out;
	float limit = (float)sqrt(6.0 / fan_sum);
	return tensor_init_rand_uniform(rs, ndims, dims, -limit, limit);
}

struct tensor *tensor_init_rand_glorot_normal(struct rand_state *rs, size_t ndims, const size_t *dims) {
	size_t fan_in, fan_out;
	if (calculate_fans(ndims, dims, &fan_in, &fan_out) != TENSOR_OK) {
		return NULL;
	}
	double fan_sum = (double)fan_in + (double)fan_out;
	float stddev = (float)sqrt(2.0 / fan_sum);
	return tensor_init_rand_normal(rs, ndims, dims, 0.0f, stddev);
}

enum tensor_status tensor_fill_in_place(struct tensor *t, float value) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "input tensor set to NULL");
	for (size_t j = t->ndims; j-- > 0;) {
		CHECK_OR_RETURN_STATUS(t->strides[j] != 0, TENSOR_ERR_LAYOUT, "input tensor is an expanded view, cannot write to an expanded tensor");
	}
	size_t idx[MAX_DIMS] = {0};
	for (size_t i = 0; i < t->n_elements; i++) {
		size_t tmp = 0;
		for (size_t j = t->ndims; j-- > 0;) {
			tmp += t->strides[j] * idx[j];
		}
		*(t->data_ptr + tmp) = value;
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
	struct tensor *t = tensor_init(src->ndims, src->dims);
	if (!t) {
		return NULL;
	}
	size_t src_idx = 0;
	size_t counter[MAX_DIMS] = {0};

	for (size_t i = 0; i < src->n_elements; i++) {
		t->data_ptr[i] = src->data_ptr[src_idx];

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

	for (size_t i = 0; i < src->n_elements; i++) {
		dst->data_ptr[dst_offset] = src->data_ptr[src_offset];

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
	return TENSOR_OK;
}

struct tensor *tensor_wrap(float *block, size_t n_elements, size_t size, size_t ndims, const size_t *dims, const size_t *strides) {
	size_t total_elements = 0;
	if (calculate_total_elements(ndims, dims, &total_elements) != TENSOR_OK) {
		return NULL;
	}

	if (strides == NULL) {
		CHECK_OR_RETURN_NULL(total_elements <= n_elements, TENSOR_ERR_LAYOUT, "wrapped buffer has %zu elements, but shape requires %zu", n_elements, total_elements);
	} else {
		size_t max_offset = 0;
		for (size_t i = 0; i < ndims; i++) {
			size_t span = dims[i] - 1;
			CHECK_OR_RETURN_NULL(span == 0 || strides[i] <= (SIZE_MAX - max_offset) / span, TENSOR_ERR_OVERFLOW, "stride offset overflows size_t");
			max_offset += span * strides[i];
		}
		CHECK_OR_RETURN_NULL(max_offset < n_elements, TENSOR_ERR_LAYOUT, "strided view exceeds wrapped buffer bounds (%zu >= %zu)", max_offset, n_elements);
	}

	struct storage *s = storage_wrap(block, n_elements, size);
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

/* ------------------------------------------------------------------------------------------------------------------------ */

enum tensor_status tensor_add(const struct tensor *a, const struct tensor *b, struct tensor *out) { return tensor_binary_op(a, b, out, op_add); }

enum tensor_status tensor_sub(const struct tensor *a, const struct tensor *b, struct tensor *out) { return tensor_binary_op(a, b, out, op_sub); }

enum tensor_status tensor_mul(const struct tensor *a, const struct tensor *b, struct tensor *out) { return tensor_binary_op(a, b, out, op_mul); }

enum tensor_status tensor_div(const struct tensor *a, const struct tensor *b, struct tensor *out) { return tensor_binary_op(a, b, out, op_div); }

enum tensor_status tensor_maximum(const struct tensor *a, const struct tensor *b, struct tensor *out) { return tensor_binary_op(a, b, out, op_maximum); }

enum tensor_status tensor_minimum(const struct tensor *a, const struct tensor *b, struct tensor *out) { return tensor_binary_op(a, b, out, op_minimum); }

enum tensor_status tensor_binary_op(const struct tensor *a, const struct tensor *b, struct tensor *out, tensor_binary_op_fn fn) {
	CHECK_OR_RETURN_STATUS(a != NULL, TENSOR_ERR_ARGUMENT, "input tensor 'a' cannot be NULL");
	CHECK_OR_RETURN_STATUS(b != NULL, TENSOR_ERR_ARGUMENT, "input tensor 'b' cannot be NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor 'out' cannot be NULL");
	CHECK_OR_RETURN_STATUS(fn != NULL, TENSOR_ERR_ARGUMENT, "binary operation function 'fn' cannot be NULL");

	bool fast_path_check = a->ndims == b->ndims && a->ndims == out->ndims && a->flags & FLAG_TENSOR_CONTIGUOUS && b->flags & FLAG_TENSOR_CONTIGUOUS && out->flags & FLAG_TENSOR_CONTIGUOUS;

	for (size_t i = a->ndims; fast_path_check && (i-- > 0);) {
		fast_path_check &= (a->dims[i] == b->dims[i] && a->dims[i] == out->dims[i]);
	}

	if (fast_path_check) {
		for (size_t i = 0; i < a->n_elements; i++) {
			out->data_ptr[i] = fn(a->data_ptr[i], b->data_ptr[i]);
		}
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

		size_t idx[MAX_DIMS] = {0};
		size_t a_expanded_strides[MAX_DIMS] = {0};
		size_t b_expanded_strides[MAX_DIMS] = {0};
		size_t total_elements = 0;
		compute_expanded_tensor_strides(a, broadcast_ndims, broadcast_dims, a_expanded_strides);
		compute_expanded_tensor_strides(b, broadcast_ndims, broadcast_dims, b_expanded_strides);
		enum tensor_status s = calculate_total_elements(broadcast_ndims, broadcast_dims, &total_elements);
		if (s != TENSOR_OK) {
			return s;
		}

		for (size_t i = 0; i < total_elements; i++) {
			size_t pos_a = 0;
			size_t pos_b = 0;
			size_t pos_out = 0;
			for (size_t j = broadcast_ndims; j-- > 0;) {
				pos_a += a_expanded_strides[j] * idx[j];
				pos_b += b_expanded_strides[j] * idx[j];
				pos_out += out->strides[j] * idx[j];
			}

			out->data_ptr[pos_out] = fn(a->data_ptr[pos_a], b->data_ptr[pos_b]);

			idx[broadcast_ndims - 1]++;

			for (size_t j = broadcast_ndims; j-- > 1;) {
				if (idx[j] == out->dims[j]) {
					idx[j] = 0;
					idx[j - 1]++;
				}
			}
		}
	}
	return TENSOR_OK;
}

enum tensor_status tensor_unary_op(const struct tensor *a, struct tensor *out, tensor_unary_op_fn fn) {
	CHECK_OR_RETURN_STATUS(a != NULL, TENSOR_ERR_ARGUMENT, "input tensor 'source' set to NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor 'out' set to NULL");
	CHECK_OR_RETURN_STATUS(out->ndims == a->ndims, TENSOR_ERR_SHAPE, "source tensor and output tensor have different dimensions, source %zu and destination %zu", a->ndims, out->ndims);
	CHECK_OR_RETURN_STATUS(fn != NULL, TENSOR_ERR_ARGUMENT, "tensor unary operation function is set to NULL");

	for (size_t i = a->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(out->dims[i] == a->dims[i], TENSOR_ERR_SHAPE, "source tensor and output tensor have different dimensions for %zu dimension, source: %zu and destination: %zu", i, a->dims[i], out->dims[i]);
		CHECK_OR_RETURN_STATUS(out->strides[i] != 0, TENSOR_ERR_LAYOUT, "output tensor is an expanded view, cannot write to an expanded view");
	}

	size_t index[MAX_DIMS] = {0};

	for (size_t i = 0; i < a->n_elements; i++) {
		size_t pos_a = 0;
		size_t pos_out = 0;
		for (size_t j = a->ndims; j-- > 0;) {
			pos_a += a->strides[j] * index[j];
			pos_out += out->strides[j] * index[j];
		}

		out->data_ptr[pos_out] = fn(a->data_ptr[pos_a]);

		index[a->ndims - 1]++;

		for (size_t j = a->ndims; j-- > 1;) {
			if (index[j] == a->dims[j]) {
				index[j] = 0;
				index[j - 1]++;
			}
		}
	}
	return TENSOR_OK;
}

enum tensor_status tensor_add_scalar(const struct tensor *src, float scalar, struct tensor *out) { return tensor_scalar_op(src, out, scalar, op_add); }

enum tensor_status tensor_sub_scalar(const struct tensor *src, float scalar, struct tensor *out) { return tensor_scalar_op(src, out, scalar, op_sub); }

enum tensor_status tensor_div_scalar(const struct tensor *src, float scalar, struct tensor *out) { return tensor_scalar_op(src, out, scalar, op_div); }

enum tensor_status tensor_mul_scalar(const struct tensor *src, float scalar, struct tensor *out) { return tensor_scalar_op(src, out, scalar, op_mul); }

enum tensor_status tensor_maximum_scalar(const struct tensor *src, float scalar, struct tensor *out) { return tensor_scalar_op(src, out, scalar, op_maximum); }

enum tensor_status tensor_minimum_scalar(const struct tensor *src, float scalar, struct tensor *out) { return tensor_scalar_op(src, out, scalar, op_minimum); }

enum tensor_status tensor_scalar_op(const struct tensor *src, struct tensor *out, float scalar, tensor_scalar_op_fn fn) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor is set to NULL");
	CHECK_OR_RETURN_STATUS(out->ndims == src->ndims, TENSOR_ERR_SHAPE, "source tensor and output tensor have different number of dimensions, source %zu destination %zu", src->ndims, out->ndims);
	CHECK_OR_RETURN_STATUS(fn != NULL, TENSOR_ERR_ARGUMENT, "tensor unary operation function is set to NULL");

	for (size_t i = src->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(src->dims[i] == out->dims[i], TENSOR_ERR_SHAPE, "source tensor and output tensor have different dimensions for %zu dimension, source: %zu and destination: %zu", i, src->dims[i], out->dims[i]);
	}
	for (size_t i = 0; i < out->ndims; i++) {
		CHECK_OR_RETURN_STATUS(out->strides[i] != 0, TENSOR_ERR_LAYOUT, "output tensor is an expanded view, cannot write to a view");
	}

	size_t index[MAX_DIMS] = {0};

	for (size_t i = 0; i < src->n_elements; i++) {
		size_t pos_src = 0;
		size_t pos_out = 0;
		for (size_t j = src->ndims; j-- > 0;) {
			pos_src += src->strides[j] * index[j];
			pos_out += out->strides[j] * index[j];
		}

		out->data_ptr[pos_out] = fn(src->data_ptr[pos_src], scalar);

		index[src->ndims - 1]++;

		for (size_t j = src->ndims; j-- > 1;) {
			if (index[j] == src->dims[j]) {
				index[j] = 0;
				index[j - 1]++;
			}
		}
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
	if (!t->st) {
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

static float op_add(float a, float b) { return a + b; }

static float op_sub(float a, float b) { return a - b; }

static float op_mul(float a, float b) { return a * b; }

static float op_div(float a, float b) { return a / b; }

static float op_maximum(float a, float b) {
	if (isnan(a) || isnan(b)) {
		return NAN;
	} else {
		return a > b ? a : b;
	}
}

static float op_minimum(float a, float b) {
	if (isnan(a) || isnan(b)) {
		return NAN;
	} else {
		return a < b ? a : b;
	}
}

static float op_tanh(float x) { return tanhf(x); }

static float op_power(float x, float y) { return powf(x, y); }

/* ------------------------------------------------------------------------------------------------------------------------ */

struct tensor *tensor_view(const struct tensor *src, size_t offset, const size_t ndims, const size_t *dims, const size_t *strides) {
	CHECK_OR_RETURN_NULL(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_NULL(ndims >= 2 && ndims <= MAX_DIMS, TENSOR_ERR_ARGUMENT, "number of dimensions should be greater than or equal to 2 and less than or equal to 8, given %zu", ndims);
	CHECK_OR_RETURN_NULL(dims != NULL, TENSOR_ERR_ARGUMENT, "dimensions array set to NULL");
	CHECK_OR_RETURN_NULL(strides != NULL, TENSOR_ERR_ARGUMENT, "strides array set to NULL");
	for (size_t i = ndims; i-- > 0;) {
		CHECK_OR_RETURN_NULL(dims[i] != 0, TENSOR_ERR_SHAPE, "dimension %zu set to zero", i);
	}

	// this fixes the potential overflow errors, while adding the nearest cell and the furthest point checks
	INTERNAL_ASSERT(src->data_ptr >= src->st->block_ptr, "source tensor data_ptr precedes storage block");
	size_t nearest_cell_idx = (size_t)(src->data_ptr - src->st->block_ptr); // in case src is a view itself
	INTERNAL_ASSERT(nearest_cell_idx < src->st->n_elements, "source tensor data_ptr is out of storage bounds");

	CHECK_OR_RETURN_NULL(offset < src->st->n_elements - nearest_cell_idx, TENSOR_ERR_LAYOUT, "memory out of bounds reached, view cannot be created");

	size_t start_idx = nearest_cell_idx + offset;
	size_t remaining = (src->st->n_elements - 1) - start_idx;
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
	t->data_ptr = src->data_ptr + offset;
	t->ndims = ndims;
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

struct tensor *tensor_sum_along_axis(const struct tensor *src, size_t axis) {
	CHECK_OR_RETURN_NULL(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_NULL(axis < src->ndims, TENSOR_ERR_ARGUMENT, "axis cannot exceed the total number of dimensions in the source tensor");

	size_t new_ndims = src->ndims;
	size_t new_dims[MAX_DIMS] = {0};
	memcpy(new_dims, src->dims, src->ndims * sizeof(size_t));
	new_dims[axis] = 1;

	struct tensor *t = tensor_init_zero(new_ndims, new_dims);
	if (t == NULL) {
		return NULL;
	}
	size_t op_strides[MAX_DIMS] = {0};
	memcpy(op_strides, t->strides, t->ndims * sizeof(size_t));
	op_strides[axis] = 0;

	size_t src_idx[MAX_DIMS] = {0};

	for (size_t j = 0; j < src->n_elements; j++) {
		size_t s_idx = 0;
		size_t t_idx = 0;
		for (size_t l = src->ndims; l-- > 0;) {
			s_idx += src->strides[l] * src_idx[l];
			t_idx += op_strides[l] * src_idx[l];
		}
		t->data_ptr[t_idx] += src->data_ptr[s_idx];
		src_idx[src->ndims - 1]++;
		for (size_t l = src->ndims; l-- > 1;) {
			if (src_idx[l] == src->dims[l]) {
				src_idx[l] = 0;
				src_idx[l - 1]++;
			} else {
				break;
			}
		}
	}
	return t;
}

enum tensor_status tensor_sum_along_axis_and_add_to(const struct tensor *src, size_t axis, struct tensor *dst) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(axis < src->ndims, TENSOR_ERR_ARGUMENT, "axis cannot exceed the total number of dimensions in the source tensor");
	CHECK_OR_RETURN_STATUS(dst != NULL, TENSOR_ERR_ARGUMENT, "output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(src->ndims == dst->ndims, TENSOR_ERR_SHAPE, "source tensor and destination tensor have a different dimensions count");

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
	op_strides[axis] = 0;

	size_t src_idx[MAX_DIMS] = {0};

	for (size_t j = 0; j < src->n_elements; j++) {
		size_t s_idx = 0;
		size_t dst_idx = 0;
		for (size_t l = src->ndims; l-- > 0;) {
			s_idx += src->strides[l] * src_idx[l];
			dst_idx += op_strides[l] * src_idx[l];
		}
		dst->data_ptr[dst_idx] += src->data_ptr[s_idx];
		src_idx[src->ndims - 1]++;
		for (size_t l = src->ndims; l-- > 1;) {
			if (src_idx[l] == src->dims[l]) {
				src_idx[l] = 0;
				src_idx[l - 1]++;
			} else {
				break;
			}
		}
	}
	return TENSOR_OK;
}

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
enum tensor_status tensor_matmul(const struct tensor *a, const struct tensor *b, struct tensor *out) { return matmul_op(a, b, out, 1, 0); }

// alpha set to 1 and beta set to 1 will not clear every single output cell to zero before performing the addition, so it's like compute a @ b and add the result to out
enum tensor_status tensor_matmul_add_to(const struct tensor *a, const struct tensor *b, struct tensor *out) { return matmul_op(a, b, out, 1, 1); }

static enum tensor_status matmul_op(const struct tensor *a, const struct tensor *b, struct tensor *out, float alpha, float beta) {
	CHECK_OR_RETURN_STATUS(a != NULL, TENSOR_ERR_ARGUMENT, "tensor 'a' set to NULL");
	CHECK_OR_RETURN_STATUS(b != NULL, TENSOR_ERR_ARGUMENT, "tensor 'b' set to NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(a != out, TENSOR_ERR_ARGUMENT, "input tensor 'a' set to output tensor 'out'");
	CHECK_OR_RETURN_STATUS(a->st != out->st, TENSOR_ERR_ARGUMENT, "input tensor 'a' and output tensor 'out', both share the same underlying storage, operation cannot be performed");
	CHECK_OR_RETURN_STATUS(b != out, TENSOR_ERR_ARGUMENT, "input tensor 'b' set to output tensor 'out'");
	CHECK_OR_RETURN_STATUS(b->st != out->st, TENSOR_ERR_ARGUMENT, "input tensor 'b' and output tensor 'out', both share the same underlying storage, operation cannot be performed");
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
    gemm_2d_kernel(
      a->dims[a->ndims - 2], a->dims[a->ndims - 1], b->dims[b->ndims - 1], 
      (a->data_ptr + tmp_idx_a), a->strides[a->ndims - 2], a->strides[a->ndims - 1], 
      (b->data_ptr + tmp_idx_b), b->strides[b->ndims - 2], b->strides[b->ndims - 1], 
      (out->data_ptr + tmp_idx_o), out->strides[out->ndims - 2], out->strides[out->ndims - 1],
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

// in this case the broadcasted tensor is considered the tensor broadcasted to fit the source tensor
enum tensor_status tensor_sum_over_broadcast_axes_add_to(const struct tensor *src, struct tensor *broadcasted) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(broadcasted != NULL, TENSOR_ERR_ARGUMENT, "broadcasted tensor set to NULL");
	CHECK_OR_RETURN_STATUS(src->ndims >= broadcasted->ndims, TENSOR_ERR_SHAPE, "source tensor has less dimensions than broadcasted tensor");

	for (size_t j = broadcasted->ndims; j-- > 0;) {
		CHECK_OR_RETURN_STATUS(broadcasted->strides[j] != 0, TENSOR_ERR_LAYOUT, "output tensor(the previously broadcasted tensor) is an expanded view, cannot write to an expanded tensor");
	}

	// find the axes by comparing the broadcasted tensor to output tensor
	size_t broadcasted_op_strides[MAX_DIMS] = {0};
	enum tensor_status s = compute_expanded_strides(broadcasted->ndims, broadcasted->dims, broadcasted->strides, src->ndims, src->dims, broadcasted_op_strides);
	if (s != TENSOR_OK) {
		return s;
	}

	size_t idx[MAX_DIMS] = {0};
	do {
		size_t idx_src = index_to_offset(src->ndims, src->strides, idx);
		size_t idx_bcast = index_to_offset(src->ndims, broadcasted_op_strides, idx);
		broadcasted->data_ptr[idx_bcast] += src->data_ptr[idx_src];
	} while (index_advance(src->ndims, src->dims, idx));
	return TENSOR_OK;
}

enum tensor_status tensor_sum_all(const struct tensor *src, struct tensor *out) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor is set to NULL");
	CHECK_OR_RETURN_STATUS(out->ndims == 2, TENSOR_ERR_ARGUMENT, "output tensor must be a two dimensional tensor");
	CHECK_OR_RETURN_STATUS(out->dims[0] == 1 && out->dims[1] == 1, TENSOR_ERR_SHAPE, "output tensor must have 2 dimensions and should be [1, 1], got: dims %zu, with [%zu, %zu] shape", out->ndims, out->dims[0], out->dims[1]);

	out->data_ptr[0] = 0.0f;
	size_t idx[MAX_DIMS] = {0};
	do {
		size_t idx_src = index_to_offset(src->ndims, src->strides, idx);
		out->data_ptr[0] += src->data_ptr[idx_src];
	} while (index_advance(src->ndims, src->dims, idx));
	return TENSOR_OK;
}

// return the value of a [1, 1, 1] - single element tensor of any dimension
enum tensor_status tensor_item(const struct tensor *src, float *value) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor set to NULL");
	CHECK_OR_RETURN_STATUS(value != NULL, TENSOR_ERR_ARGUMENT, "value to write to is set to NULL");

	for (size_t i = src->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(src->dims[i] == 1, TENSOR_ERR_SHAPE, "source tensor packs more than a single element, has more than 1 dimension at %zu dim with value as %zu", i, src->dims[i]);
	}
	*value = *src->data_ptr;
	return TENSOR_OK;
}

enum tensor_status tensor_relu(const struct tensor *src, struct tensor *out) { return tensor_maximum_scalar(src, 0.0f, out); }

// grad_out means the gradient coming in, the grad_in means what we calculate to send back, so it maintains the src, out order
enum tensor_status tensor_relu_backward_add_to(const struct tensor *input, const struct tensor *grad_out, struct tensor *grad_in) {
	CHECK_OR_RETURN_STATUS(input != NULL, TENSOR_ERR_ARGUMENT, "input tensor set to NULL");
	CHECK_OR_RETURN_STATUS(grad_out != NULL, TENSOR_ERR_ARGUMENT, "tensor with gradients of the output values set to NULL");
	CHECK_OR_RETURN_STATUS(grad_in != NULL, TENSOR_ERR_ARGUMENT, "tensor with gradients of the input values set to NULL");
	CHECK_OR_RETURN_STATUS(input->ndims == grad_out->ndims, TENSOR_ERR_SHAPE, "input tensor and tensor with gradients of the output values have different dimensions");
	CHECK_OR_RETURN_STATUS(input->ndims == grad_in->ndims, TENSOR_ERR_SHAPE, "input tensor and tensor with gradients of the input values have different dimensions");
	for (size_t i = input->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(input->dims[i] == grad_out->dims[i], TENSOR_ERR_SHAPE, "input tensor and tensor with gradients of the output values have different dimensions for dimension %zu as input: %zu, grad_out: %zu", i, input->dims[i], grad_out->dims[i]);
		CHECK_OR_RETURN_STATUS(input->dims[i] == grad_in->dims[i], TENSOR_ERR_SHAPE, "input tensor and tensor with gradients of the input have different dimensions for dimension %zu as input: %zu, grad_in: %zu", i, input->dims[i], grad_in->dims[i]);
		CHECK_OR_RETURN_STATUS(grad_in->strides[i] != 0, TENSOR_ERR_LAYOUT, "tensor with gradients of the input is an expanded view, cannot write to an expanded view");
	}

	size_t idx[MAX_DIMS] = {0};
	do {
		size_t input_idx = index_to_offset(input->ndims, input->strides, idx);
		size_t grad_out_idx = index_to_offset(input->ndims, grad_out->strides, idx);
		size_t grad_in_idx = index_to_offset(input->ndims, grad_in->strides, idx);
		grad_in->data_ptr[grad_in_idx] += input->data_ptr[input_idx] > 0 ? grad_out->data_ptr[grad_out_idx] : 0.0f;
	} while (index_advance(input->ndims, input->dims, idx));
	return TENSOR_OK;
}

enum tensor_status tensor_tanh(const struct tensor *src, struct tensor *out) { return tensor_unary_op(src, out, op_tanh); }

// grad_out means the gradient coming in, the grad_in means what we calculate to send back
enum tensor_status tensor_tanh_backward_add_to(const struct tensor *output, const struct tensor *grad_out, struct tensor *grad_in) {
	CHECK_OR_RETURN_STATUS(output != NULL, TENSOR_ERR_ARGUMENT, "output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(grad_out != NULL, TENSOR_ERR_ARGUMENT, "tensor with gradients of the output values set to NULL");
	CHECK_OR_RETURN_STATUS(grad_in != NULL, TENSOR_ERR_ARGUMENT, "tensor with gradients of the input values set to NULL");
	CHECK_OR_RETURN_STATUS(output->ndims == grad_out->ndims, TENSOR_ERR_SHAPE, "output tensor and tensor with gradients of the output values have different dimensions");
	CHECK_OR_RETURN_STATUS(output->ndims == grad_in->ndims, TENSOR_ERR_SHAPE, "output tensor and tensor with gradients of the input values have different dimensions");
	for (size_t i = output->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(output->dims[i] == grad_out->dims[i], TENSOR_ERR_SHAPE, "ouput tensor and tensor with gradients of the output values have different dimensions for dimension %zu as output: %zu, grad_out: %zu", i, output->dims[i], grad_out->dims[i]);
		CHECK_OR_RETURN_STATUS(output->dims[i] == grad_in->dims[i], TENSOR_ERR_SHAPE, "output tensor and tensor with gradients of the input have different dimensions for dimension %zu as output: %zu, grad_in: %zu", i, output->dims[i], grad_in->dims[i]);
		CHECK_OR_RETURN_STATUS(grad_in->strides[i] != 0, TENSOR_ERR_LAYOUT, "tensor with gradients of the input is an expanded view, cannot write to an expanded view");
	}
	size_t idx[MAX_DIMS] = {0};
	do {
		size_t output_idx = index_to_offset(output->ndims, output->strides, idx);
		size_t grad_out_idx = index_to_offset(output->ndims, grad_out->strides, idx);
		size_t grad_in_idx = index_to_offset(output->ndims, grad_in->strides, idx);
		float tmp = output->data_ptr[output_idx];
		grad_in->data_ptr[grad_in_idx] += grad_out->data_ptr[grad_out_idx] * (1.0f - tmp * tmp);
	} while (index_advance(output->ndims, output->dims, idx));
	return TENSOR_OK;
}

// returns a single value containing the loss as a tensor with dims [1, 1]
enum tensor_status tensor_mse(const struct tensor *prediction, const struct tensor *target, struct tensor *loss_out) {
	CHECK_OR_RETURN_STATUS(prediction != NULL, TENSOR_ERR_ARGUMENT, "tensor with prediction values set to NULL");
	CHECK_OR_RETURN_STATUS(target != NULL, TENSOR_ERR_ARGUMENT, "tensor with target values set to NULL");
	CHECK_OR_RETURN_STATUS(loss_out != NULL, TENSOR_ERR_ARGUMENT, "output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(prediction->ndims == target->ndims, TENSOR_ERR_SHAPE, "tensor with predictions and tensor with target values have different dimensions");
	for (size_t i = prediction->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(prediction->dims[i] == target->dims[i], TENSOR_ERR_SHAPE, "tensor with predictions and tensor with target values have different dimensions for dimension %zu as prediction: %zu, target: %zu", i, prediction->dims[i], target->dims[i]);
	}
	CHECK_OR_RETURN_STATUS(loss_out->ndims == 2 && loss_out->dims[0] == 1 && loss_out->dims[1] == 1, TENSOR_ERR_SHAPE, "loss output must be [1, 1], got ndims %zu", loss_out->ndims);

	size_t idx[MAX_DIMS] = {0};
	double element_count = (double)prediction->n_elements;
	double sum_of_squares = 0.0;
	do {
		size_t prediction_idx = index_to_offset(prediction->ndims, prediction->strides, idx);
		size_t target_idx = index_to_offset(target->ndims, target->strides, idx);
		double difference = (double)prediction->data_ptr[prediction_idx] - (double)target->data_ptr[target_idx];
		sum_of_squares += (difference * difference);
	} while (index_advance(prediction->ndims, prediction->dims, idx));
	loss_out->data_ptr[0] = (float)(sum_of_squares / element_count);
	return TENSOR_OK;
}

// mse backwards assume the grad_out coming from the output nodes are a [1, 1] tensor
enum tensor_status tensor_mse_backward_add_to(const struct tensor *input, const struct tensor *target, const struct tensor *grad_out, struct tensor *grad_in) {
	CHECK_OR_RETURN_STATUS(input != NULL, TENSOR_ERR_ARGUMENT, "tensor with input/prediction values set to NULL");
	CHECK_OR_RETURN_STATUS(target != NULL, TENSOR_ERR_ARGUMENT, "tensor with target values set to NULL");
	CHECK_OR_RETURN_STATUS(grad_out != NULL, TENSOR_ERR_ARGUMENT, "tensor with gradients of the output values set to NULL");
	CHECK_OR_RETURN_STATUS(grad_in != NULL, TENSOR_ERR_ARGUMENT, "tensor with gradients of the input values set to NULL");
	CHECK_OR_RETURN_STATUS(input->ndims == grad_in->ndims, TENSOR_ERR_SHAPE, "input tensor and tensor with gradients of the input values have different dimensions");
	CHECK_OR_RETURN_STATUS(input->ndims == target->ndims, TENSOR_ERR_SHAPE, "input tensor and tensor with target values have different dimensions");
	for (size_t i = input->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(input->dims[i] == grad_in->dims[i], TENSOR_ERR_SHAPE, "input tensor and tensor with gradients of the input have different dimensions for dimension %zu as input: %zu, grad_in: %zu", i, input->dims[i], grad_in->dims[i]);
		CHECK_OR_RETURN_STATUS(input->dims[i] == target->dims[i], TENSOR_ERR_SHAPE, "input tensor and tensor with target values have different dimensions for dimension %zu as input: %zu, target: %zu", i, input->dims[i], target->dims[i]);
		CHECK_OR_RETURN_STATUS(grad_in->strides[i] != 0, TENSOR_ERR_LAYOUT, "tensor with gradients of the input is an expanded view, cannot write to an expanded view");
	}
	CHECK_OR_RETURN_STATUS(grad_out->ndims == 2 && grad_out->dims[0] == 1 && grad_out->dims[1] == 1, TENSOR_ERR_SHAPE, "gradient of the output must be [1, 1], got ndims %zu", grad_out->ndims);

	size_t idx[MAX_DIMS] = {0};
	float element_count = (float)input->n_elements;
	float scale = (float)grad_out->data_ptr[0] * 2.0f / element_count;
	do {
		size_t input_idx = index_to_offset(input->ndims, input->strides, idx);
		size_t target_idx = index_to_offset(target->ndims, target->strides, idx);
		size_t grad_in_idx = index_to_offset(grad_in->ndims, grad_in->strides, idx);
		float difference = (input->data_ptr[input_idx] - target->data_ptr[target_idx]);
		grad_in->data_ptr[grad_in_idx] += scale * difference;
	} while (index_advance(input->ndims, input->dims, idx));
	return TENSOR_OK;
}

enum tensor_status tensor_softmax_cross_entropy_hard_labels(const struct tensor *logits, const struct tensor_indices *labels, struct tensor *loss_out, struct tensor *probabilities_saved) {
	CHECK_OR_RETURN_STATUS(logits != NULL, TENSOR_ERR_ARGUMENT, "logits tensor set to NULL");
	CHECK_OR_RETURN_STATUS(labels != NULL, TENSOR_ERR_ARGUMENT, "labels set to NULL");
	CHECK_OR_RETURN_STATUS(loss_out != NULL, TENSOR_ERR_ARGUMENT, "loss output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(logits->ndims == 2, TENSOR_ERR_SHAPE, "logits must be [N, C], got %zu dims", logits->ndims);

	const size_t n_labels = logits->dims[0];
	const size_t n_classes = logits->dims[1];

	CHECK_OR_RETURN_STATUS(labels->ndims == 2 && labels->dims[0] == n_labels && labels->dims[1] == 1, TENSOR_ERR_SHAPE, "labels must be [%zu, 1]", n_labels);
	CHECK_OR_RETURN_STATUS(loss_out->ndims == 2 && loss_out->dims[0] == 1 && loss_out->dims[1] == 1, TENSOR_ERR_SHAPE, "loss output must be [1, 1]");
	if (probabilities_saved != NULL) {
		CHECK_OR_RETURN_STATUS(probabilities_saved->ndims == 2 && probabilities_saved->dims[0] == n_labels && probabilities_saved->dims[1] == n_classes, TENSOR_ERR_SHAPE, "probabilities_saved must be [%zu, %zu]", n_labels, n_classes);
		CHECK_OR_RETURN_STATUS(probabilities_saved->strides[0] != 0 && probabilities_saved->strides[1] != 0, TENSOR_ERR_LAYOUT, "probabilities_saved is an expanded view, cannot write to it");
	}
	for (size_t i = 0; i < n_labels; i++) {
		CHECK_OR_RETURN_STATUS(labels->data_ptr[i] < n_classes, TENSOR_ERR_ARGUMENT, "label %zu is %zu, must be in [0, %zu)", i, labels->data_ptr[i], n_classes);
	}

	const size_t column_stride = logits->strides[1];
	double loss = 0.0;
	for (size_t i = 0; i < n_labels; i++) {
		const float *row = logits->data_ptr + i * logits->strides[0];

		float max = row[0];
		for (size_t j = 1; j < n_classes; j++) {
			if (row[j * column_stride] > max) {
				max = row[j * column_stride];
			}
		}
		float sum = 0.0f;
		for (size_t j = 0; j < n_classes; j++) {
			sum += expf(row[j * column_stride] - max);
		}
		const float log_sum_exp = logf(sum);

		if (probabilities_saved != NULL) {
			float *probabilities_row = probabilities_saved->data_ptr + i * probabilities_saved->strides[0];
			for (size_t j = 0; j < n_classes; j++) {
				probabilities_row[j * probabilities_saved->strides[1]] = expf(row[j * column_stride] - max) / sum;
			}
		}
		/* loss for one row = -(z[label] - max - log_sum_exp) */
		const float correct_logit = row[labels->data_ptr[i] * column_stride];
		loss += -((double)correct_logit - (double)max - (double)log_sum_exp);
	}
	loss_out->data_ptr[0] = (float)(loss / (double)n_labels);
	return TENSOR_OK;
}

enum tensor_status tensor_softmax_cross_entropy_hard_labels_backward_add_to(const struct tensor *probabilities_saved, const struct tensor_indices *labels, const struct tensor *grad_out, struct tensor *grad_in) {
	CHECK_OR_RETURN_STATUS(probabilities_saved != NULL, TENSOR_ERR_ARGUMENT, "saved probabilities set to NULL");
	CHECK_OR_RETURN_STATUS(labels != NULL, TENSOR_ERR_ARGUMENT, "labels set to NULL");
	CHECK_OR_RETURN_STATUS(grad_out != NULL, TENSOR_ERR_ARGUMENT, "gradient of the output set to NULL");
	CHECK_OR_RETURN_STATUS(grad_in != NULL, TENSOR_ERR_ARGUMENT, "gradient of the input set to NULL");
	CHECK_OR_RETURN_STATUS(probabilities_saved->ndims == 2, TENSOR_ERR_SHAPE, "saved probabilities must be [N, C], got %zu dims", probabilities_saved->ndims);

	const size_t n_labels = probabilities_saved->dims[0];
	const size_t n_classes = probabilities_saved->dims[1];

	CHECK_OR_RETURN_STATUS(labels->ndims == 2 && labels->dims[0] == n_labels && labels->dims[1] == 1, TENSOR_ERR_SHAPE, "labels must be [%zu, 1]", n_labels);
	CHECK_OR_RETURN_STATUS(grad_out->ndims == 2 && grad_out->dims[0] == 1 && grad_out->dims[1] == 1, TENSOR_ERR_SHAPE, "gradient of the output must be [1, 1]");
	CHECK_OR_RETURN_STATUS(grad_in->ndims == 2 && grad_in->dims[0] == n_labels && grad_in->dims[1] == n_classes, TENSOR_ERR_SHAPE, "gradient of the input must be [%zu, %zu]", n_labels, n_classes);
	CHECK_OR_RETURN_STATUS(grad_in->strides[0] != 0 && grad_in->strides[1] != 0, TENSOR_ERR_LAYOUT, "gradient of the input is an expanded view, cannot write to it");
	for (size_t i = 0; i < n_labels; i++) {
		CHECK_OR_RETURN_STATUS(labels->data_ptr[i] < n_classes, TENSOR_ERR_ARGUMENT, "label %zu is %zu, must be in [0, %zu)", i, labels->data_ptr[i], n_classes);
	}

	/* grad_in += grad_out * (p - one_hot(label)) / N */
	const float scale = grad_out->data_ptr[0] / (float)n_labels;
	for (size_t i = 0; i < n_labels; i++) {
		const float *probabilities_row = probabilities_saved->data_ptr + i * probabilities_saved->strides[0];
		float *grad_row = grad_in->data_ptr + i * grad_in->strides[0];
		for (size_t j = 0; j < n_classes; j++) {
			const float target = (j == labels->data_ptr[i]) ? 1.0f : 0.0f;
			grad_row[j * grad_in->strides[1]] += scale * (probabilities_row[j * probabilities_saved->strides[1]] - target);
		}
	}
	return TENSOR_OK;
}

// this accepts hard labels - [indices of the proper lables]
// assumes the class axis in 1 - if not use tensor_permutation and tensor_clone to make a new contiguous tensor
// so the intended shape of the logit tensor is 2D
enum tensor_status tensor_softmax_cross_entropy_hard_raw_labels(const struct tensor *logits, const size_t n_labels, const size_t n_classes, const size_t *labels, struct tensor *loss_out, struct tensor *probabilities_saved) {
	CHECK_OR_RETURN_STATUS(logits != NULL, TENSOR_ERR_ARGUMENT, "tensor with logit inputs set to NULL");
	CHECK_OR_RETURN_STATUS(labels != NULL, TENSOR_ERR_ARGUMENT, "labels are set to NULL");
	CHECK_OR_RETURN_STATUS(n_labels > 0, TENSOR_ERR_ARGUMENT, "number of labels set zero");
	CHECK_OR_RETURN_STATUS(n_classes > 0, TENSOR_ERR_ARGUMENT, "number of classes set zero");
	CHECK_OR_RETURN_STATUS(loss_out != NULL, TENSOR_ERR_ARGUMENT, "loss output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(loss_out->ndims == 2 && loss_out->dims[0] == 1 && loss_out->dims[1] == 1, TENSOR_ERR_SHAPE, "loss output tensor should be a [1, 1] tensor");
	CHECK_OR_RETURN_STATUS(logits->ndims == 2 && logits->dims[0] == n_labels && logits->dims[1] == n_classes, TENSOR_ERR_SHAPE, "logits tensor should have 2 dims and dim[0] must be the number of label: %zu and the dim[1] should be equal to the number of classes: %zu", n_labels, n_classes);
	if (probabilities_saved != NULL) {
		for (size_t i = 0; i < probabilities_saved->ndims; i++) {
			CHECK_OR_RETURN_STATUS(probabilities_saved->strides[i] != 0, TENSOR_ERR_LAYOUT, "tensor probabilities_saved is an expanded view, cannot write to a view");
		}
		CHECK_OR_RETURN_STATUS(probabilities_saved->ndims == 2 && probabilities_saved->dims[0] == n_labels && probabilities_saved->dims[1] == n_classes, TENSOR_ERR_SHAPE, "to save the probabilities, probabilities_saved tensor should have 2 dims and dim[0] must be the number of label: %zu and the dim[1] should be equal to the number of classes: %zu", n_labels, n_classes);
	}

	for (size_t i = 0; i < n_labels; i++) {
		CHECK_OR_RETURN_STATUS(labels[i] < n_classes, TENSOR_ERR_ARGUMENT, "each label must belong to a class, label at %zu is expected to be less than %zu, got %zu", i, n_classes, labels[i]);
	}

	double loss = 0.0;

	for (size_t i = 0; i < n_labels; i++) {
		float sum = 0.0f;
		float log_sum_exp = 0.0f;
		float max = logits->data_ptr[i * logits->strides[0] + 0 * logits->strides[1]];
		for (size_t j = 1; j < n_classes; j++) {
			max = logits->data_ptr[i * logits->strides[0] + j * logits->strides[1]] > max ? logits->data_ptr[i * logits->strides[0] + j * logits->strides[1]] : max;
		}
		for (size_t j = 0; j < n_classes; j++) {
			sum += expf(logits->data_ptr[i * logits->strides[0] + j * logits->strides[1]] - max);
		}
		log_sum_exp = logf(sum);
		if (probabilities_saved) {
			for (size_t j = 0; j < n_classes; j++) {
				probabilities_saved->data_ptr[i * probabilities_saved->strides[0] + j * probabilities_saved->strides[1]] = expf(logits->data_ptr[i * logits->strides[0] + j * logits->strides[1]] - max) / sum;
			}
		}
		// loss per row = −(z[label] − max − log_sum_exp) - this happens because it's one-hot or hard label format
		loss += -((double)logits->data_ptr[i * logits->strides[0] + labels[i] * logits->strides[1]] - (double)max - (double)log_sum_exp);
	}
	loss_out->data_ptr[0] = loss / (float)n_labels;
	return TENSOR_OK;
}

// this assumes the mean reduction from it's respective forward function
enum tensor_status tensor_softmax_cross_entropy_hard_raw_labels_backward_add_to(const struct tensor *probabilities_saved, const size_t n_labels, const size_t n_classes, const size_t *labels, const struct tensor *grad_out, struct tensor *grad_in) {
	CHECK_OR_RETURN_STATUS(probabilities_saved != NULL, TENSOR_ERR_ARGUMENT, "tensor with saved probabilities set to NULL");
	CHECK_OR_RETURN_STATUS(n_labels > 0, TENSOR_ERR_ARGUMENT, "number of labels set zero");
	CHECK_OR_RETURN_STATUS(n_classes > 0, TENSOR_ERR_ARGUMENT, "number of classes set zero");
	CHECK_OR_RETURN_STATUS(labels != NULL, TENSOR_ERR_ARGUMENT, "tensor with saved target values set to NULL");
	CHECK_OR_RETURN_STATUS(grad_out != NULL, TENSOR_ERR_ARGUMENT, "tensor with gradients of the output set to NULL");
	CHECK_OR_RETURN_STATUS(grad_in != NULL, TENSOR_ERR_ARGUMENT, "tensor with gradients of the input set to NULL");
	CHECK_OR_RETURN_STATUS(grad_out->ndims == 2 && grad_out->dims[0] == 1 && grad_out->dims[1] == 1, TENSOR_ERR_SHAPE, "tensor with gradients of the output must be a tensor with shape [1, 1]");

	for (size_t i = 0; i < grad_in->ndims; i++) {
		CHECK_OR_RETURN_STATUS(grad_in->strides[i] != 0, TENSOR_ERR_LAYOUT, "tensor to write the gradient of the inputs is an expanded view, cannot write to a view");
	}
	CHECK_OR_RETURN_STATUS(probabilities_saved->ndims == 2 && probabilities_saved->dims[0] == n_labels && probabilities_saved->dims[1] == n_classes, TENSOR_ERR_SHAPE, "tensor with the saved probabilities should have 2 dims and dim[0] must be the number of label: %zu and the dim[1] should be equal to the number of classes: %zu", n_labels, n_classes);
	CHECK_OR_RETURN_STATUS(grad_in->ndims == 2 && grad_in->dims[0] == n_labels && grad_in->dims[1] == n_classes, TENSOR_ERR_SHAPE, "tensor to record the gradients of the input should have 2 dims and dim[0] must be the number of label: %zu and the dim[1] should be equal to the number of classes: %zu", n_labels, n_classes);

	for (size_t i = 0; i < n_labels; i++) {
		CHECK_OR_RETURN_STATUS(labels[i] < n_classes, TENSOR_ERR_ARGUMENT, "each label must belong to a class, label at %zu is expected to be less than %zu, got %zu", i, n_classes, labels[i]);
	}

	float scale = grad_out->data_ptr[0] / (float)n_labels;
	for (size_t i = 0; i < n_labels; i++) {
		for (size_t j = 0; j < n_classes; j++) {
			grad_in->data_ptr[i * grad_in->strides[0] + j * grad_in->strides[1]] += scale * (probabilities_saved->data_ptr[i * probabilities_saved->strides[0] + j * probabilities_saved->strides[1]] - (j == labels[i] ? 1.0f : 0.0f));
		}
	}
	return TENSOR_OK;
}

// this accepts soft labels - [N, C] tensor - N -> number of labels, and C -> number of classes
// assumes the class axis in 1 - if not use tensor_permutation and tensor_clone to make a new contiguous tensor
// so the intended shape of the logit tensor is 2D
// only provided reduction is the mean reduction method no other option to change it is given here
enum tensor_status tensor_softmax_cross_entropy_soft_labels(const struct tensor *logits, const struct tensor *targets, struct tensor *loss_out, struct tensor *probabilities_saved) {
	CHECK_OR_RETURN_STATUS(logits != NULL, TENSOR_ERR_ARGUMENT, "tensor with logit inputs set to NULL");
	CHECK_OR_RETURN_STATUS(targets != NULL, TENSOR_ERR_ARGUMENT, "tensor with target values set to NULL");
	CHECK_OR_RETURN_STATUS(loss_out != NULL, TENSOR_ERR_ARGUMENT, "loss output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(targets->ndims == 2, TENSOR_ERR_SHAPE, "tensor with target soft distributions must be a 2D tensor");
	CHECK_OR_RETURN_STATUS(loss_out->ndims == 2 && loss_out->dims[0] == 1 && loss_out->dims[1] == 1, TENSOR_ERR_SHAPE, "loss output tensor should be a [1, 1] tensor");
	CHECK_OR_RETURN_STATUS(logits->ndims == 2 && logits->dims[0] == targets->dims[0] && logits->dims[1] == targets->dims[1], TENSOR_ERR_SHAPE, "logits tensor should have 2 dims and dim[0] must be the number of label: %zu and the dim[1] should be equal to the number of classes: %zu", targets->dims[0], targets->dims[1]);
	if (probabilities_saved != NULL) {
		for (size_t i = 0; i < probabilities_saved->ndims; i++) {
			CHECK_OR_RETURN_STATUS(probabilities_saved->strides[i] != 0, TENSOR_ERR_LAYOUT, "tensor probabilities_saved is an expanded view, cannot write to a view");
		}
		CHECK_OR_RETURN_STATUS(probabilities_saved->ndims == 2 && probabilities_saved->dims[0] == targets->dims[0] && probabilities_saved->dims[1] == targets->dims[1], TENSOR_ERR_SHAPE, "to save the probabilities, probabilities_saved tensor should have 2 dims and dim[0] must be the number of label: %zu and the dim[1] should be equal to the number of classes: %zu", targets->dims[0], targets->dims[1]);
	}

	// check target probabilities per row adding to one
	size_t n_labels = targets->dims[0];
	size_t n_classes = targets->dims[1];
	for (size_t i = 0; i < n_labels; i++) {
		float sum = 0.0f;
		for (size_t j = 0; j < n_classes; j++) {
			CHECK_OR_RETURN_STATUS(targets->data_ptr[i * targets->strides[0] + j * targets->strides[1]] >= 0.0f, TENSOR_ERR_ARGUMENT, "targets tensor probabilities cannot be negative values, row %zu column %zu value is %f", i, j, targets->data_ptr[i * targets->strides[0] + j * targets->strides[1]]);
			sum += targets->data_ptr[i * targets->strides[0] + j * targets->strides[1]];
		}
		CHECK_OR_RETURN_STATUS(fabsf(sum - 1.0f) <= 1e-4f, TENSOR_ERR_ARGUMENT, "targets tensor row %zu sums to %g, expected 1 (within 1e-4)", i, sum);
	}

	double log_loss = 0.0;
	for (size_t i = 0; i < n_labels; i++) {
		float sum = 0.0f;
		float log_sum_exp = 0.0f;
		float max = logits->data_ptr[i * logits->strides[0] + 0 * logits->strides[1]];
		for (size_t j = 1; j < n_classes; j++) {
			max = logits->data_ptr[i * logits->strides[0] + j * logits->strides[1]] > max ? logits->data_ptr[i * logits->strides[0] + j * logits->strides[1]] : max;
		}
		for (size_t j = 0; j < n_classes; j++) {
			sum += expf(logits->data_ptr[i * logits->strides[0] + j * logits->strides[1]] - max);
		}
		log_sum_exp = logf(sum);
		if (probabilities_saved) {
			for (size_t j = 0; j < n_classes; j++) {
				probabilities_saved->data_ptr[i * probabilities_saved->strides[0] + j * probabilities_saved->strides[1]] = expf(logits->data_ptr[i * logits->strides[0] + j * logits->strides[1]] - max) / sum;
			}
		}
		for (size_t j = 0; j < n_classes; j++) {
			log_loss += -((targets->data_ptr[i * targets->strides[0] + j * targets->strides[1]]) * ((logits->data_ptr[i * logits->strides[0] + j * logits->strides[1]] - max) - log_sum_exp));
		}
	}
	loss_out->data_ptr[0] = log_loss / (float)n_labels;
	return TENSOR_OK;
}

// this assumes the normalized probabilities, and mean reduction from it's respective forward function
enum tensor_status tensor_softmax_cross_entropy_soft_labels_backward_add_to(const struct tensor *probabilities_saved, const struct tensor *targets, const struct tensor *grad_out, struct tensor *grad_in) {
	CHECK_OR_RETURN_STATUS(probabilities_saved != NULL, TENSOR_ERR_ARGUMENT, "tensor with saved probabilities set to NULL");
	CHECK_OR_RETURN_STATUS(targets != NULL, TENSOR_ERR_ARGUMENT, "tensor with saved target values set to NULL");
	CHECK_OR_RETURN_STATUS(grad_out != NULL, TENSOR_ERR_ARGUMENT, "tensor with gradients of the output set to NULL");
	CHECK_OR_RETURN_STATUS(grad_in != NULL, TENSOR_ERR_ARGUMENT, "tensor with gradients of the input set to NULL");
	CHECK_OR_RETURN_STATUS(targets->ndims == 2, TENSOR_ERR_SHAPE, "tensor with target soft distributions must be a 2D tensor");
	CHECK_OR_RETURN_STATUS(grad_out->ndims == 2 && grad_out->dims[0] == 1 && grad_out->dims[1] == 1, TENSOR_ERR_SHAPE, "tensor with gradients of the output must be a tensor with shape [1, 1]");

	for (size_t i = 0; i < grad_in->ndims; i++) {
		CHECK_OR_RETURN_STATUS(grad_in->strides[i] != 0, TENSOR_ERR_LAYOUT, "tensor to write the gradient of the inputs is an expanded view, cannot write to a view");
	}
	CHECK_OR_RETURN_STATUS(probabilities_saved->ndims == 2 && probabilities_saved->dims[0] == targets->dims[0] && probabilities_saved->dims[1] == targets->dims[1], TENSOR_ERR_SHAPE, "tensor with the saved probabilities should have 2 dims and dim[0] must be the number of label: %zu and the dim[1] should be equal to the number of classes: %zu", targets->dims[0], targets->dims[1]);
	CHECK_OR_RETURN_STATUS(grad_in->ndims == 2 && grad_in->dims[0] == targets->dims[0] && grad_in->dims[1] == targets->dims[1], TENSOR_ERR_SHAPE, "tensor to record the gradients of the input should have 2 dims and dim[0] must be the number of label: %zu and the dim[1] should be equal to the number of classes: %zu", targets->dims[0], targets->dims[1]);

	size_t n_labels = targets->dims[0];
	size_t n_classes = targets->dims[1];
	for (size_t i = 0; i < n_labels; i++) {
		float sum = 0.0f;
		for (size_t j = 0; j < n_classes; j++) {
			CHECK_OR_RETURN_STATUS(targets->data_ptr[i * targets->strides[0] + j * targets->strides[1]] >= 0.0f, TENSOR_ERR_ARGUMENT, "targets tensor probabilities cannot be negative values, row %zu column %zu value is %f", i, j, targets->data_ptr[i * targets->strides[0] + j * targets->strides[1]]);
			sum += targets->data_ptr[i * targets->strides[0] + j * targets->strides[1]];
		}
		CHECK_OR_RETURN_STATUS(fabsf(sum - 1.0f) <= 1e-4f, TENSOR_ERR_ARGUMENT, "targets tensor row %zu sums to %g, expected 1 (within 1e-4)", i, sum);
	}

	float scale = grad_out->data_ptr[0] / (float)n_labels;
	for (size_t i = 0; i < n_labels; i++) {
		for (size_t j = 0; j < n_classes; j++) {
			grad_in->data_ptr[i * grad_in->strides[0] + j * grad_in->strides[1]] += scale * (probabilities_saved->data_ptr[i * probabilities_saved->strides[0] + j * probabilities_saved->strides[1]] - targets->data_ptr[i * targets->strides[0] + j * targets->strides[1]]);
		}
	}
	return TENSOR_OK;
}

// labels must be in the range [0, n_classes)
enum tensor_status tensor_one_hot_encode(const size_t *labels, const size_t n_labels, const size_t n_classes, struct tensor *out) {
	CHECK_OR_RETURN_STATUS(labels != NULL, TENSOR_ERR_ARGUMENT, "labels set to NULL");
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "output tensor set to NULL");
	CHECK_OR_RETURN_STATUS(n_labels > 0, TENSOR_ERR_ARGUMENT, "number of labels set zero");
	CHECK_OR_RETURN_STATUS(n_classes > 0, TENSOR_ERR_ARGUMENT, "number of classes set zero");
	for (size_t i = out->ndims; i-- > 0;) {
		CHECK_OR_RETURN_STATUS(out->strides[i] != 0, TENSOR_ERR_LAYOUT, "output tensor is an expanded view, cannot write to an expanded view");
	}
	CHECK_OR_RETURN_STATUS(out->ndims == 2 && out->dims[0] == n_labels && out->dims[1] == n_classes, TENSOR_ERR_SHAPE, "output must be [%zu, %zu]", n_labels, n_classes);

	for (size_t i = 0; i < n_labels; i++) {
		CHECK_OR_RETURN_STATUS(labels[i] < n_classes, TENSOR_ERR_ARGUMENT, "label %zu is %zu, must be in [0, %zu)", i, labels[i], n_classes);
	}

	enum tensor_status s = tensor_fill_in_place(out, 0.0f);
	if (s != TENSOR_OK) {
		return s;
	}
	for (size_t i = 0; i < n_labels; i++) {
		out->data_ptr[i * out->strides[out->ndims - 2] + labels[i] * out->strides[out->ndims - 1]] = 1.0f;
	}
	return TENSOR_OK;
}

enum tensor_status tensor_argmax_along_axis(const struct tensor *src, size_t axis, struct tensor_indices *out) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor is set to NULL");
	CHECK_OR_RETURN_STATUS(src->ndims > axis, TENSOR_ERR_ARGUMENT, "axis index cannot be greater than the number of dimensions in the source tensor, axis: %zu, dimensions: %zu", axis, src->ndims);
	CHECK_OR_RETURN_STATUS(out != NULL, TENSOR_ERR_ARGUMENT, "tensor indices output set to NULL");
	CHECK_OR_RETURN_STATUS(out->ndims == src->ndims, TENSOR_ERR_SHAPE, "number of dimensions in the tensor indices output and the source tensor must be equal, source: %zu, indices out: %zu", src->ndims, out->ndims);
	CHECK_OR_RETURN_STATUS(out->dims[axis] == 1, TENSOR_ERR_SHAPE, "axis dimension on the indices out should be 1, got %zu", out->dims[axis]);

	for (size_t i = 0; i < src->ndims; i++) {
		if (i != axis) {
			CHECK_OR_RETURN_STATUS(out->dims[i] == src->dims[i], TENSOR_ERR_SHAPE, "non-axis dimension values in source tensor and indices output don't match at: %zu, source: %zu, indices out: %zu", i, src->dims[i], out->dims[i]);
		}
	}

	size_t line_dims[MAX_DIMS] = {0};
	memcpy(line_dims, src->dims, sizeof(size_t) * src->ndims);
	line_dims[axis] = 1;

	size_t idx[MAX_DIMS] = {0};
	size_t line_number = 0;
	do {
		size_t start = index_to_offset(src->ndims, src->strides, idx);
		float max_value = src->data_ptr[start];
		size_t max_index = 0;
		for (size_t i = 1; i < src->dims[axis]; i++) {
			float current_value = src->data_ptr[start + i * src->strides[axis]];
			if (current_value > max_value) {
				max_value = current_value;
				max_index = i;
			}
		}
		out->data_ptr[line_number++] = max_index;
	} while (index_advance(src->ndims, line_dims, idx));

	return TENSOR_OK;
}

enum tensor_status tensor_argmax_global(const struct tensor *src, size_t *index_out) {
	CHECK_OR_RETURN_STATUS(src != NULL, TENSOR_ERR_ARGUMENT, "source tensor is set to NULL");
	CHECK_OR_RETURN_STATUS(index_out != NULL, TENSOR_ERR_ARGUMENT, "index output set to NULL");

	size_t idx[MAX_DIMS] = {0};
	size_t position = 0;
	size_t max_position = 0;
	float max_value = src->data_ptr[0];
	do {
		float value = src->data_ptr[index_to_offset(src->ndims, src->strides, idx)];
		if (value > max_value) {
			max_value = value;
			max_position = position;
		}
		position++;
	} while (index_advance(src->ndims, src->dims, idx));
	*index_out = max_position;
	return TENSOR_OK;
}

enum tensor_status tensor_sgd_update(const struct tensor *grad, float learning_rate, struct tensor *param) {
	CHECK_OR_RETURN_STATUS(param != NULL, TENSOR_ERR_ARGUMENT, "parameter tensor is set to NULL");
	CHECK_OR_RETURN_STATUS(grad != NULL, TENSOR_ERR_ARGUMENT, "gradient tensor set to NULL");
	CHECK_OR_RETURN_STATUS(param->ndims == grad->ndims, TENSOR_ERR_SHAPE, "gradient tensor and parameter tensor have different dimensions, parameters: %zu, gradients: %zu", param->ndims, grad->ndims);
	CHECK_OR_RETURN_STATUS(isfinite(learning_rate) && learning_rate > 0.0f, TENSOR_ERR_ARGUMENT, "learning rate must be positve and finite value");

	for (size_t i = 0; i < param->ndims; i++) {
		CHECK_OR_RETURN_STATUS(param->strides[i] != 0, TENSOR_ERR_LAYOUT, "tensor with parameters is an expanded view, cannot write to a view");
		CHECK_OR_RETURN_STATUS(param->dims[i] == grad->dims[i], TENSOR_ERR_SHAPE, "parameter tensor and the gradient tensor have different dimensions at axis %zu, parameters: %zu, gradients: %zu", i, param->dims[i], grad->dims[i]);
	}

	size_t idx[MAX_DIMS] = {0};
	do {
		size_t param_offset = index_to_offset(param->ndims, param->strides, idx);
		size_t grad_offset = index_to_offset(grad->ndims, grad->strides, idx);
		param->data_ptr[param_offset] -= learning_rate * grad->data_ptr[grad_offset];
	} while (index_advance(param->ndims, param->dims, idx));

	return TENSOR_OK;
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

/* the max and the sum of exp(x - max) over one row: everything softmax and log-sum-exp need - online softmax format */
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

/* ------------------------------------------------------------------------------------------------------------------------ */
/* ------------------------------------------------------------------------------------------------------------------------ */
/* ------------------------------------------------------------------------------------------------------------------------ */
/* ------------------------------------------------------------------------------------------------------------------------ */

#ifdef TENSOR_CORE_TEST

#include "test.h"

/* HLP-01, HLP-02, HLP-03 */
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

/* HLP-04 */
static void test_calculate_total_elements(void) {
	const size_t dims[] = {2, 3, 4};
	size_t total = 0;
	ASSERT_STATUS(calculate_total_elements(3, dims, &total), TENSOR_OK);
	ASSERT_EQ_SIZE_T(total, 24);
}

/* HLP-05, HLP-06 */
static void test_calculate_total_elements_errors(void) {
	const size_t zero_dims[] = {2, 0};
	const size_t huge_dims[] = {SIZE_MAX, 2};
	size_t total = 0;
	test_silence_errors();

	tensor_clear_error();
	ASSERT_STATUS(calculate_total_elements(2, zero_dims, &total), TENSOR_ERR_ARGUMENT);

	tensor_clear_error();
	ASSERT_STATUS(calculate_total_elements(2, huge_dims, &total), TENSOR_ERR_OVERFLOW);

	test_restore_errors();

	const size_t any_dims[] = {2, 3, 4, 5, 6, 7, 8, 9, 10};
	tensor_clear_error();
	ASSERT_STATUS(calculate_total_elements(1, any_dims, &total), TENSOR_ERR_ARGUMENT);
	tensor_clear_error();
	ASSERT_STATUS(calculate_total_elements(9, any_dims, &total), TENSOR_ERR_ARGUMENT);
}

/* HLP-07 */
static void test_unroll_flat_index(void) {
	const size_t dims[] = {20, 3, 3};
	size_t index[MAX_DIMS] = {0};

	const size_t expected_first[] = {0, 0, 0};
	unroll_flat_index(0, 3, dims, index);
	ASSERT_EQ_SIZE_T_ARRAY(index, expected_first, 3);

	const size_t expected_99[] = {11, 0, 0}; /* 99 = 11*9 + 0 */
	unroll_flat_index(99, 3, dims, index);
	ASSERT_EQ_SIZE_T_ARRAY(index, expected_99, 3);

	const size_t expected_100[] = {11, 0, 1}; /* the last dim ticks first */
	unroll_flat_index(100, 3, dims, index);
	ASSERT_EQ_SIZE_T_ARRAY(index, expected_100, 3);

	const size_t expected_last[] = {19, 2, 2};
	unroll_flat_index(179, 3, dims, index);
	ASSERT_EQ_SIZE_T_ARRAY(index, expected_last, 3);
}

/* HLP-08, HLP-09 */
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

/* HLP-10 */
static void test_calculate_fans_rejects_zero_dim(void) {
	const size_t dims[] = {784, 0};
	size_t fan_in = 0;
	size_t fan_out = 0;
	tensor_clear_error();
	test_silence_errors();
	ASSERT_STATUS(calculate_fans(2, dims, &fan_in, &fan_out), TENSOR_ERR_ARGUMENT);
	test_restore_errors();
}

/* HLP-11 .. HLP-14 */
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

/* HLP-14b: matmul's 2-D case broadcasts zero batch dims */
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

/* HLP-15 */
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

/* HLP-16, HLP-17 */
static void test_compute_expanded_strides(void) {
	size_t strides[MAX_DIMS] = {0};

	const size_t row_dims[] = {1, 3};
	const size_t row_strides[] = {3, 1};
	const size_t row_target[] = {4, 1, 3};
	const size_t row_expected[] = {0, 3, 1}; /* new leading dim gets stride 0 */
	ASSERT_STATUS(compute_expanded_strides(2, row_dims, row_strides, 3, row_target, strides), TENSOR_OK);
	ASSERT_EQ_SIZE_T_ARRAY(strides, row_expected, 3);

	const size_t column_dims[] = {2, 1};
	const size_t column_strides[] = {1, 1};
	const size_t column_target[] = {2, 3};
	const size_t column_expected[] = {1, 0}; /* the stretched dim gets stride 0 */
	ASSERT_STATUS(compute_expanded_strides(2, column_dims, column_strides, 2, column_target, strides), TENSOR_OK);
	ASSERT_EQ_SIZE_T_ARRAY(strides, column_expected, 2);
}

/* HLP-16b: the tensor version of the same helper */
static void test_compute_expanded_tensor_strides(void) {
	const size_t dims[] = {1, 3};
	const size_t target[] = {4, 1, 3};
	const size_t expected[] = {0, 3, 1};
	size_t strides[MAX_DIMS] = {0};

	struct tensor *t = tensor_init(2, dims);
	REQUIRE_NOT_NULL(t);
	ASSERT_STATUS(compute_expanded_tensor_strides(t, 3, target, strides), TENSOR_OK);
	ASSERT_EQ_SIZE_T_ARRAY(strides, expected, 3);
	tensor_free(t);
}

/* HLP-18 */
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

/* HLP-19 */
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

/* HLP-20 */
static void test_index_to_offset(void) {
	const size_t strides[] = {12, 4, 1};
	const size_t idx[] = {1, 2, 3};
	ASSERT_EQ_SIZE_T(index_to_offset(3, strides, idx), 23); /* 12 + 8 + 3 */

	const size_t expanded_strides[] = {0, 3, 1}; /* the stride-0 dim adds nothing */
	const size_t expanded_idx[] = {3, 0, 2};
	ASSERT_EQ_SIZE_T(index_to_offset(3, expanded_strides, expanded_idx), 2);
}

/* HLP-21 */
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

/* MM-K1 .. MM-K4: the kernel on its own, before tensor_matmul */
static void test_gemm_2d_kernel(void) {
	const float a[] = {1, 2, 3, 4, 5, 6};	 /* [2, 3] */
	const float b[] = {7, 8, 9, 10, 11, 12}; /* [3, 2] */
	float out[4] = {0};

	/* plain product: alpha 1, beta 0 */
	gemm_2d_kernel(2, 3, 2, a, 3, 1, b, 2, 1, out, 2, 1, 1.0f, 0.0f);
	const float expected[] = {58, 64, 139, 154};
	for (size_t i = 0; i < 4; i++) {
		ASSERT_EQ_FLOAT(out[i], expected[i], 0.0);
	}

	/* beta 1 adds to what's there (how grads accumulate) */
	for (size_t i = 0; i < 4; i++) {
		out[i] = 1.0f;
	}
	gemm_2d_kernel(2, 3, 2, a, 3, 1, b, 2, 1, out, 2, 1, 1.0f, 1.0f);
	const float expected_accumulated[] = {59, 65, 140, 155};
	for (size_t i = 0; i < 4; i++) {
		ASSERT_EQ_FLOAT(out[i], expected_accumulated[i], 0.0);
	}

	/* alpha 2 scales the product; beta 0 must ignore the garbage already there */
	for (size_t i = 0; i < 4; i++) {
		out[i] = 12345.0f;
	}
	gemm_2d_kernel(2, 3, 2, a, 3, 1, b, 2, 1, out, 2, 1, 2.0f, 0.0f);
	const float expected_doubled[] = {116, 128, 278, 308};
	for (size_t i = 0; i < 4; i++) {
		ASSERT_EQ_FLOAT(out[i], expected_doubled[i], 0.0);
	}

	/* a stored transposed: same matrix, read through swapped strides */
	const float a_transposed[] = {1, 4, 2, 5, 3, 6}; /* [3, 2] in memory */
	gemm_2d_kernel(2, 3, 2, a_transposed, 1, 2, b, 2, 1, out, 2, 1, 1.0f, 0.0f);
	for (size_t i = 0; i < 4; i++) {
		ASSERT_EQ_FLOAT(out[i], expected[i], 0.0);
	}
}

void tensor_run_tests(void) {
	RUN_TEST(test_calculate_strides);
	RUN_TEST(test_calculate_total_elements);
	RUN_TEST(test_calculate_total_elements_errors);
	RUN_TEST(test_unroll_flat_index);
	RUN_TEST(test_calculate_fans);
	RUN_TEST(test_calculate_fans_rejects_zero_dim);
	RUN_TEST(test_compute_broadcast_shape);
	RUN_TEST(test_compute_broadcast_shape_conflict);
	RUN_TEST(test_compute_expanded_strides);
	RUN_TEST(test_compute_expanded_strides_conflict);
	RUN_TEST(test_compute_broadcast_shape_zero_dims);
	RUN_TEST(test_compute_expanded_tensor_strides);
	RUN_TEST(test_index_advance);
	RUN_TEST(test_index_to_offset);
	RUN_TEST(test_is_tensor_contiguous);
	RUN_TEST(test_gemm_2d_kernel);
}

#endif /* TENSOR_CORE_TEST */
/* ------------------------------------------------------------------------------------------------------------------------ */
/* ------------------------------------------------------------------------------------------------------------------------ */
/* ------------------------------------------------------------------------------------------------------------------------ */
/* ------------------------------------------------------------------------------------------------------------------------ */
