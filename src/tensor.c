#include "../include/lib.h"
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define FLAG_TENSOR_CONTIGUOUS (1u << 0) // 0x01 (0000 0001)
#define FLAG_TENSOR_VIEW (1u << 1)		 // 0x01 (0000 0010)

void calculate_strides(const size_t ndims, const size_t *dims, size_t *strides_out);
size_t calculate_total_elements(const size_t ndims, const size_t *dims);
void unroll_flat_index(const size_t index, const size_t ndims, const size_t *dims, size_t *decoded);

void calculate_strides(const size_t ndims, const size_t *dims, size_t *strides_out) {
	assert(ndims && "number of dimensions set to zero");
	assert(dims && "dimensions set to NULL");
	assert(strides_out && "strides output array set to NULL");
	size_t dim_stride = 1;
	for (size_t i = ndims; i > 0; i--) {
		strides_out[i - 1] = dim_stride;
		dim_stride *= dims[i - 1];
	}
}

size_t calculate_total_elements(const size_t ndims, const size_t *dims) {
	assert(ndims && "number of dimensions set to zero");
	assert(dims && "dimensions set to NULL");
	size_t total = 1;
	for (size_t i = ndims; i > 0; i--) {
		total *= dims[i - 1];
	}
	return total;
}

void unroll_flat_index(const size_t index, const size_t ndims, const size_t *dims, size_t *out_index) {
	assert(ndims && "number of dimensions set to zero");
	assert(dims && "dimensions set to NULL");
	assert(out_index && "index output is set to NULL");
	for (size_t i = ndims; i-- > 0;) {
		assert(dims[i] && "zero dimension detected in the list of dimensions");
	}
	size_t remaining = index;
	for (size_t i = ndims; i-- > 0;) {
		out_index[i] = remaining % dims[i];
		remaining = remaining / dims[i];
	}
	assert(remaining == 0 && "index given is out of bounds");
}

struct tensor *tensor_init(const size_t ndims, const size_t *dims) {
	assert(ndims && "number of dimensions set to zero");
	assert(dims && "dimensions set to NULL");
	size_t total_elements = calculate_total_elements(ndims, dims);
	struct storage *s = storage_init(total_elements);
	if (!s) {
		return NULL;
	}

	struct tensor *t = (struct tensor *)calloc(1, sizeof(struct tensor));
	if (!t) {
		storage_release(s);
		return NULL;
	}
	t->n_elements = total_elements;
	t->st = s;
	t->ndims = ndims;
	memcpy(t->dims, dims, MAX_DIMS);
	calculate_strides(ndims, dims, t->strides);
	t->data_ptr = s->block_ptr;
	t->flags = FLAG_TENSOR_CONTIGUOUS;
	return t;
}

struct tensor *tensor_fill(const size_t ndims, const size_t *dims, int value) {
	struct tensor *t = tensor_init(ndims, dims);
	if (!t) {
		return NULL;
	}
	memset(t->data_ptr, value, t->st->size);
	return t;
}

struct tensor *tensor_zero(const size_t ndims, const size_t *dims) { return tensor_fill(ndims, dims, 0); }

struct tensor *tensor_one(const size_t ndims, const size_t *dims) { return tensor_fill(ndims, dims, 1); }

struct tensor *tensor_eye(const size_t ndims, const size_t *dims) {
	assert(ndims == 2 && "only two dimensional tensors are permitted to be allocated using this");
	assert(dims[ndims - 1] == dims[ndims - 2] && "last two dimensions of the tensors must be equal");
	struct tensor *t = tensor_zero(ndims, dims);
	if (!t) {
		return NULL;
	}
	size_t row_stride = dims[ndims - 2];
	size_t col_stride = dims[ndims - 1];
	for (size_t i = 0; i < dims[ndims - 1]; i++) {
		*(t->data_ptr + row_stride * i + col_stride * i) = 1.0;
	}
	return t;
}

struct tensor *tensor_init_rand_uniform(struct rand_state *rs, size_t ndims, const size_t *dims, float min, float max);
struct tensor *tensor_init_rand_normal(struct rand_state *rs, size_t ndims, const size_t *dims, float mean, float stddev);
struct tensor *tensor_init_rand_kaiming_uniform(struct rand_state *rs, int ndims, const size_t *dims);
struct tensor *tensor_init_rand_kaiming_normal(struct rand_state *rs, int ndims, const size_t *dims);
struct tensor *tensor_init_rand_glorot_uniform(struct rand_state *rs, int ndims, const size_t *dims);
struct tensor *tensor_init_rand_glorot_normal(struct rand_state *rs, int ndims, const size_t *dims);

struct tensor *tensor_clone(const struct tensor *src) {
	assert(src && "source tensor set to null");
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
	assert(src && "source tensor set to NULL");
	struct tensor *t = (struct tensor *)calloc(1, sizeof(struct tensor));
	if (!t) {
		return NULL;
	}
	struct storage *s = storage_retain(src->st);
	memcpy(t, src, sizeof(struct tensor));
	t->st = s;
	return t;
}

void tensor_copy_to(const struct tensor *src, struct tensor *dst) {
	assert(src && "source tensor set to NULL");
	assert(dst && "dst tensor set to NULL");
	assert(src->ndims == dst->ndims && "source and destination have different number of dimensions");
	assert(src->st->size == dst->st->size && "source and destination have different pre-allocated tensor storage sizes");
	for (size_t i = src->ndims; i-- > 0;) {
		assert(src->dims[i] == dst->dims[i] && "source and destination have different dimensions");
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
		}
	}
}

struct tensor *tensor_wrap(float *block, size_t n_elements, size_t size, size_t ndims, size_t *dims, size_t *strides) {
	assert(block && "data block is set NULL");
	assert(size && "size of the block is zero");
	assert(ndims && ndims <= MAX_DIMS && "number of dimensions set to zero");
	assert(dims && "dimensions set to NULL");
	struct storage *s = storage_wrap(block, n_elements, size);
	struct tensor *t = (struct tensor *)calloc(1, sizeof(struct tensor));
	if (!t) {
		storage_release(s);
		return NULL;
	}
	t->st = s;
	t->n_elements = n_elements;
	t->ndims = ndims;
	memcpy(t->dims, dims, MAX_DIMS);
	if (!strides) {
		calculate_strides(ndims, dims, t->strides);
		t->flags = FLAG_TENSOR_CONTIGUOUS;
	} else {
		memcpy(t->strides, strides, MAX_DIMS);
	}
	return t;
}

void tensor_free(struct tensor *t) {
	assert(t && "tensor is set to NULL");
	if (t->st) {
		storage_release(t->st);
	}
	t->st = NULL;
	free(t);
}
