#include "internal.h"
#include "lib.h"
#include "loader.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t swap_endian_u32(uint32_t x);
static uint64_t swap_endian_u64(uint64_t x);

#define IDX_DIM_SIZE_BYTES 4

struct tensor *idx_loader(const char *path) {
	CHECK_OR_RETURN_NULL(path != NULL, TENSOR_ERR_ARGUMENT, "path of the file is set to NULL");
	CHECK_OR_RETURN_NULL(path[0] != '\0', TENSOR_ERR_ARGUMENT, "path of the file is empty");

	FILE *fp = fopen(path, "rb");
	CHECK_OR_RETURN_NULL(fp != NULL, TENSOR_ERR_IO, "cannot open file %s for reading the file", path);
	struct tensor *t = NULL;

	unsigned char buffer[4];
	if (fread(buffer, 1, 4, fp) != 4) {
		SET_ERROR(TENSOR_ERR_IO, "failed to read the first %d bytes from the %s files", 4, path);
		goto cleanup;
	}

	if (buffer[0] != 0 || buffer[1] != 0) {
		SET_ERROR(TENSOR_ERR_FORMAT, "initial %d bytes do not contain %x and %x of the file %s", 2, 0x00, 0x00, path);
		goto cleanup;
	}

	uint8_t number_of_dims = 0;
	number_of_dims = buffer[3];
	if (number_of_dims == 0 || number_of_dims > MAX_DIMS) {
		SET_ERROR(TENSOR_ERR_FORMAT, "number of dimensions is must be greater than zero and less than max number of dims permitted (%d) in the file %s", MAX_DIMS, path);
		goto cleanup;
	}

	unsigned char dims_buffer[MAX_DIMS * IDX_DIM_SIZE_BYTES];

	if (fread(dims_buffer, IDX_DIM_SIZE_BYTES, number_of_dims, fp) != number_of_dims) {
		SET_ERROR(TENSOR_ERR_IO, "failed to read the values of %u dimensions of size %d bytes from the %s files", number_of_dims, IDX_DIM_SIZE_BYTES, path);
		goto cleanup;
	}

	size_t dims[MAX_DIMS] = {0};
	for (size_t i = 0; i < number_of_dims; i++) {
		dims[i] = ((uint32_t)dims_buffer[i * IDX_DIM_SIZE_BYTES] << 24) | ((uint32_t)dims_buffer[i * IDX_DIM_SIZE_BYTES + 1] << 16) | ((uint32_t)dims_buffer[i * IDX_DIM_SIZE_BYTES + 2] << 8) | ((uint32_t)dims_buffer[i * IDX_DIM_SIZE_BYTES + 3]);
	}

	// this library don't allow 1D tensors or constant tensors to have that shape
	if (number_of_dims == 1) {
		dims[1] = 1;
		number_of_dims = 2;
	}

	size_t total_elements = 0;
	enum tensor_status s = tensor_calculate_total_elements(number_of_dims, dims, &total_elements);
	if (s != TENSOR_OK) {
		goto cleanup;
	}

	uint8_t data_type = 0;
	data_type = buffer[2];
	switch (data_type) {
	case 0x08: {
		t = tensor_init(DATA_TYPE_UINT8, number_of_dims, dims);
		if (t == NULL) {
			goto cleanup;
		}
	}; break;
	case 0x09: { // signed byte
		SET_ERROR(TENSOR_ERR_NOT_IMPLEMENTED, "dtype field bytes contains the %x a datatype (8-bit int) that is not yet supported in the file %s", data_type, path);
		goto cleanup;
	}; break;
	case 0x0B: { // 16-bit int
		SET_ERROR(TENSOR_ERR_NOT_IMPLEMENTED, "dtype field bytes contains the %x a datatype (16-bit int) that is not yet supported in the file %s", data_type, path);
		goto cleanup;
	}; break;
	case 0x0C: { // 32-bit int
		SET_ERROR(TENSOR_ERR_NOT_IMPLEMENTED, "dtype field bytes contains the %x a datatype (32-bit int) that is not yet supported in the file %s", data_type, path);
		goto cleanup;
	}; break;
	case 0x0D: { // 32-bit float
		t = tensor_init(DATA_TYPE_FLOAT32, number_of_dims, dims);
		if (t == NULL) {
			goto cleanup;
		}
	}; break;
	case 0x0E: { // 64-bit float
		SET_ERROR(TENSOR_ERR_NOT_IMPLEMENTED, "dtype field bytes contains the %x a datatype (64-bit float) that is not yet supported in the file %s", data_type, path);
		goto cleanup;
	}; break;
	default: {
		SET_ERROR(TENSOR_ERR_FORMAT, "dtype field bytes contains the %x an unknown datatype in the file %s", data_type, path);
		goto cleanup;
	};
	}

	if (fread(t->data_ptr, tensor_data_type_size(t->dtype), total_elements, fp) != total_elements) {
		SET_ERROR(TENSOR_ERR_IO, "failed to read the values of tensor of size %zu bytes from the %s files", total_elements * tensor_data_type_size(t->dtype), path);
		goto cleanup;
	}

	int ch = fgetc(fp);
	if (ch != EOF) {
		SET_ERROR(TENSOR_ERR_FORMAT, "there are more values after reading the last of the values for the tensor in the file %s", path);
		goto cleanup;
	}

	// multi-byte types must be converted to little-endian
	switch (data_type) {
	case 0x0D: { // 32-bit float, stored big-endian
		float *values = tensor_f32(t);
		for (size_t i = 0; i < total_elements; i++) {
			uint32_t bits;
			memcpy(&bits, &values[i], sizeof(bits)); // float bits -> integer, unchanged
			bits = swap_endian_u32(bits);
			memcpy(&values[i], &bits, sizeof(bits)); // integer bits -> float, unchanged
		}
	}; break;
	default: {
	}; break;
	}

	fclose(fp);
	return t;

cleanup:
	tensor_free(t);
	fclose(fp);
	return NULL;
}

#undef IDX_DIM_SIZE_BYTES

static uint32_t swap_endian_u32(uint32_t x) { return (x & 0xFF000000u) >> 24 | (x & 0x00FF0000u) >> 8 | (x & 0x0000FF00u) << 8 | (x & 0x000000FFu) << 24; }

static uint64_t swap_endian_u64(uint64_t x) { return ((x & 0xFF00000000000000ull) >> 56) | ((x & 0x00FF000000000000ull) >> 40) | ((x & 0x0000FF0000000000ull) >> 24) | ((x & 0x000000FF00000000ull) >> 8) | ((x & 0x00000000FF000000ull) << 8) | ((x & 0x0000000000FF0000ull) << 24) | ((x & 0x000000000000FF00ull) << 40) | ((x & 0x00000000000000FFull) << 56); }
