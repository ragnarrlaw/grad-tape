#include "internal.h"
#include "lib.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static enum tensor_status calculate_total_elements(const size_t ndims, const size_t *dims, size_t *n_elements);

struct tensor_indices *tensor_indices_init(size_t ndims, const size_t *dims) {
	CHECK_OR_RETURN_NULL(ndims > 1, TENSOR_ERR_ARGUMENT, "number of dimension should be greater than one, got %zu", ndims);
	CHECK_OR_RETURN_NULL(dims != NULL, TENSOR_ERR_ARGUMENT, "dimensions array set to NULL");

	size_t total_elements = 0;
	struct tensor_indices *t_i = NULL;
	size_t *data_ptr = NULL;

	enum tensor_status status = calculate_total_elements(ndims, dims, &total_elements);
	if (status != TENSOR_OK) {
		return NULL;
	}

	data_ptr = (size_t *)calloc(total_elements, sizeof(size_t));
	CHECK_OR_GOTO(data_ptr != NULL, cleanup, TENSOR_ERR_ALLOC, "cannot allocate memory for a tensor indices data of size %zu bytes", sizeof(size_t) * total_elements);

	t_i = (struct tensor_indices *)calloc(1, sizeof(struct tensor_indices));
	CHECK_OR_GOTO(t_i != NULL, cleanup, TENSOR_ERR_ALLOC, "cannot allocate memory for a new tensor indices of size %zu", sizeof(struct tensor_indices));
	t_i->n_elements = total_elements;
	t_i->ndims = ndims;
	t_i->data_ptr = data_ptr;
	memcpy(t_i->dims, dims, sizeof(size_t) * ndims);
	return t_i;

cleanup:
	free(data_ptr);
	free(t_i);
	return NULL;
}

void tensor_indices_free(struct tensor_indices *t) {
	if (t == NULL) {
		return;
	}
  free(t->data_ptr);
	free(t);
}

enum tensor_status tensor_indices_info(const struct tensor_indices *t_i, struct tensor_indices_info *info_out) {
	CHECK_OR_RETURN_STATUS(t_i != NULL, TENSOR_ERR_ARGUMENT, "tensor indices is set to NULL");
	CHECK_OR_RETURN_STATUS(info_out != NULL, TENSOR_ERR_ARGUMENT, "tensor indices info output is set to NULL");
	info_out->ndims = t_i->ndims;
	info_out->n_elements = t_i->n_elements;
	info_out->data_ptr = (const size_t *)t_i->data_ptr;
	memcpy(info_out->dims, t_i->dims, sizeof(size_t) * t_i->ndims);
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
