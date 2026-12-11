#include "internal.h"
#include "lib.h"
#include <stdint.h>
#include <string.h>

float *tensor_f32(const struct tensor *t) {
	INTERNAL_ASSERT(t->dtype == DATA_TYPE_FLOAT32, "tensors must have the type float, got %d", (int)t->dtype);
	return (float *)t->data_ptr;
}

int64_t *tensor_i64(const struct tensor *t) {
	INTERNAL_ASSERT(t->dtype == DATA_TYPE_INT64, "tensors must have the type int64_t, got %d", (int)t->dtype);
	return (int64_t *)t->data_ptr;
}

uint8_t *tensor_u8(const struct tensor *t) {
	INTERNAL_ASSERT(t->dtype == DATA_TYPE_UINT8, "tensors must have the type uint8_t, got %d", (int)t->dtype);
	return (uint8_t *)t->data_ptr;
}

size_t tensor_data_type_size(enum tensor_data_type type) {
	switch (type) {
	case DATA_TYPE_FLOAT32:
		return sizeof(float);
	case DATA_TYPE_INT64:
		return sizeof(int64_t);
	case DATA_TYPE_UINT8:
		return sizeof(uint8_t);
	}
	INTERNAL_ASSERT(false, "unknown data type %d", (int)type);
	return 0;
}

bool tensor_data_type_is_floating(enum tensor_data_type type) {
	switch (type) {
	case DATA_TYPE_FLOAT32:
		return true;
	case DATA_TYPE_INT64:
		return false;
	case DATA_TYPE_UINT8:
		return false;
	}
	INTERNAL_ASSERT(false, "unknown data type %d", (int)type);
	return false;
}

bool tensor_data_type_is_signed_integer(enum tensor_data_type type) {
	switch (type) {
	case DATA_TYPE_FLOAT32:
		return false;
	case DATA_TYPE_INT64:
		return true;
	case DATA_TYPE_UINT8:
		return false;
	}
	INTERNAL_ASSERT(false, "unknown data type %d", (int)type);
	return false;
}

bool tensor_data_type_is_unsigned_integer(enum tensor_data_type type) {
	switch (type) {
	case DATA_TYPE_FLOAT32:
		return false;
	case DATA_TYPE_INT64:
		return false;
	case DATA_TYPE_UINT8:
		return true;
	}
	INTERNAL_ASSERT(false, "unknown data type %d", (int)type);
	return false;
}

bool tensor_index_advance(const size_t ndims, const size_t *dims, size_t *idx) {
	for (size_t j = ndims; j-- > 0;) {
		idx[j]++;
		if (idx[j] < dims[j]) {
			return true;
		}
		idx[j] = 0;
	}
	return false;
}

/** returns the element offset from the data_ptr of the tensor */
size_t tensor_index_to_offset(const size_t ndims, const size_t *strides, const size_t *idx) {
	size_t tmp = 0;
	for (size_t j = ndims; j-- > 0;) {
		tmp += strides[j] * idx[j];
	}
	return tmp;
}

enum tensor_status tensor_calculate_total_elements(const size_t ndims, const size_t *dims, size_t *n_elements) {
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

const char *tensor_dtype_to_char(enum tensor_data_type dtype) {
	switch (dtype) {
	case DATA_TYPE_INT64: {
		return "i64";
	};
	case DATA_TYPE_UINT8: {
		return "u8";
	};
	case DATA_TYPE_FLOAT32: {
		return "f32";
	};
	default: {
		return "unkown";
	};
	}
}
