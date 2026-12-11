#include "./json/json.h"
#include "internal.h"
#include "lib.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WRITE_BUFFER_SIZE 4096
#define HEADER_LENGTH_BYTES 8

enum tensor_status save_safetensors(const struct model *m, const char *path) {
	CHECK_OR_RETURN_STATUS(m != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	CHECK_OR_RETURN_STATUS(path != NULL, TENSOR_ERR_ARGUMENT, "path of the file is set to NULL");
	CHECK_OR_RETURN_STATUS(path[0] != '\0', TENSOR_ERR_ARGUMENT, "path of the file is empty");
	CHECK_OR_RETURN_STATUS(m->parameters != NULL && m->parameter_count > 0, TENSOR_ERR_ARGUMENT, "model is empty, there are no parameters to write");

	FILE *fp = fopen(path, "wb");
	CHECK_OR_RETURN_STATUS(fp != NULL, TENSOR_ERR_IO, "cannot open file %s for saving the model", path);

	enum tensor_status s = TENSOR_OK;

	char *json_str = NULL;
	size_t json_str_len = 0;
	struct json_writer jw;
	size_t total_bytes_written = 0;
	s = json_writer_init(&jw, 1024);

	if (s != TENSOR_OK) {
		goto cleanup;
	}

	size_t byte_boundaries = 0;
	json_writer_object_begin(&jw);
	for (size_t i = 0; i < m->parameter_count; i++) {
		const struct parameter_entry *entry = &m->parameters[i];
		enum tensor_data_type dtype = entry->parameter->value->dtype;
		size_t elem_count = entry->parameter->value->n_elements;
		size_t elem_size = tensor_data_type_size(entry->parameter->value->dtype);
		json_writer_key(&jw, entry->name);
		json_writer_object_begin(&jw);
		json_writer_key(&jw, "dtype");
		switch (dtype) {
		case DATA_TYPE_FLOAT32: {
			json_writer_string(&jw, "F32");
		}; break;
		case DATA_TYPE_INT64: {
			json_writer_string(&jw, "I64");
		}; break;
		case DATA_TYPE_UINT8: {
			json_writer_string(&jw, "U8");
		}; break;
		default: {
			SET_ERROR(TENSOR_ERR_DTYPE, "unknown data type given: %d", (int)dtype);
			s = TENSOR_ERR_DTYPE;
			goto cleanup;
		}; break;
		}
		json_writer_key(&jw, "shape");
		json_writer_array_begin(&jw);
		for (size_t j = 0; j < entry->parameter->value->ndims; j++) {
			json_writer_u64(&jw, entry->parameter->value->dims[j]);
		}
		json_writer_array_end(&jw);
		json_writer_key(&jw, "data_offsets");
		json_writer_array_begin(&jw);
		json_writer_u64(&jw, byte_boundaries);
		byte_boundaries += elem_size * elem_count;
		json_writer_u64(&jw, byte_boundaries);
		json_writer_array_end(&jw);
		json_writer_object_end(&jw);
	}
	json_writer_object_end(&jw);

	s = json_writer_finish(&jw, &json_str, &json_str_len);
	if (s != TENSOR_OK) {
		goto cleanup;
	}
	size_t padding = (8 - ((HEADER_LENGTH_BYTES + json_str_len) % 8)) % 8;
	size_t header_length = padding + json_str_len;

	unsigned char length_bytes[8];
	for (size_t i = 0; i < 8; i++) {
		length_bytes[i] = (unsigned char)((header_length >> (8 * i)) & 0xFF);
	}
	size_t n = fwrite(length_bytes, 1, HEADER_LENGTH_BYTES, fp);
	if (n < HEADER_LENGTH_BYTES) {
		SET_ERROR(TENSOR_ERR_IO, "file write failed while trying to write %d bytes of the safetensor header length", HEADER_LENGTH_BYTES);
		s = TENSOR_ERR_IO;
		goto cleanup;
	}
	n = fwrite(json_str, sizeof(char), json_str_len, fp);
	if (n < json_str_len) {
		SET_ERROR(TENSOR_ERR_IO, "file write failed while trying to write %zu bytes of the safetensor json header", json_str_len);
		s = TENSOR_ERR_IO;
		goto cleanup;
	}
	static const char spaces[8] = "        ";
	n = fwrite(spaces, sizeof(char), padding, fp);
	if (n < padding) {
		SET_ERROR(TENSOR_ERR_IO, "file write failed while trying to write %zu bytes of the safetensor json header padding", padding);
		s = TENSOR_ERR_IO;
		goto cleanup;
	}

	for (size_t i = 0; i < m->parameter_count; i++) {
		unsigned char buffer[WRITE_BUFFER_SIZE] = {0};
		const size_t total_elements = m->parameters[i].parameter->value->n_elements;
		const size_t element_size = tensor_data_type_size(m->parameters[i].parameter->value->dtype);
		const size_t elements_per_buffer = WRITE_BUFFER_SIZE / element_size;
		const unsigned char *ptr = m->parameters[i].parameter->value->data_ptr;
		size_t count = 0;
		size_t idx[MAX_DIMS] = {0};
		if (total_elements == 0) {
			continue;
		}
		size_t total_output_bytes = 0;
		do {
			size_t element_offset = tensor_index_to_offset(m->parameters[i].parameter->value->ndims, m->parameters[i].parameter->value->strides, idx);
			memcpy((buffer + ((count++) * element_size)), (ptr + (element_offset * element_size)), element_size);
			if (count == elements_per_buffer) {
				n = fwrite(buffer, sizeof(unsigned char), WRITE_BUFFER_SIZE, fp);
				if (n != WRITE_BUFFER_SIZE) {
					SET_ERROR(TENSOR_ERR_IO, "file write failed while trying to write %d bytes of the safetensor parameters %zu of parameter: %s", WRITE_BUFFER_SIZE, i, m->parameters[i].name);
					s = TENSOR_ERR_IO;
					goto cleanup;
				}
				total_output_bytes += WRITE_BUFFER_SIZE;
				count = 0;
			}
		} while (tensor_index_advance(m->parameters[i].parameter->value->ndims, m->parameters[i].parameter->value->dims, idx));
		if (count > 0) {
			n = fwrite(buffer, sizeof(unsigned char), count * element_size, fp);
			if (n != (count * element_size)) {
				SET_ERROR(TENSOR_ERR_IO, "file write failed while trying to write %zu bytes of the safetensor parameters %zu for parameter: %s", count * element_size, i, m->parameters[i].name);
				s = TENSOR_ERR_IO;
				goto cleanup;
			}
			total_output_bytes += n;
			count = 0;
		}
		if (total_output_bytes != (element_size * total_elements)) {
			SET_ERROR(TENSOR_ERR_LAYOUT, "total byte count of the tensor is not equal to the total bytes written for the tensor for parameter: %s, should have: %zu bytes, got %zu bytes", m->parameters[i].name, element_size * total_elements, total_output_bytes);
			s = TENSOR_ERR_LAYOUT;
			goto cleanup;
		}
	}

cleanup:
	free(json_str);
	json_writer_free(&jw);
	if (fclose(fp) != 0 && s == TENSOR_OK) {
		SET_ERROR(TENSOR_ERR_IO, "closing %s failed", path);
		s = TENSOR_ERR_IO;
	}
	if (s != TENSOR_OK) {
		remove(path);
	}
	return s;
}

#undef HEADER_LENGTH_BYTES
#undef WRITE_BUFFER_SIZE

/* fills an already-built model, matched by name */
enum tensor_status load_safetensors(struct model *m, const char *path) {
	CHECK_OR_RETURN_STATUS(m != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	CHECK_OR_RETURN_STATUS(path != NULL, TENSOR_ERR_ARGUMENT, "path of the file is set to NULL");
	CHECK_OR_RETURN_STATUS(path[0] != '\0', TENSOR_ERR_ARGUMENT, "path of the file is empty");
	CHECK_OR_RETURN_STATUS(m->parameters != NULL && m->parameter_count > 0, TENSOR_ERR_ARGUMENT, "cannot load the parameters to an empty model");

	struct config_info {
		struct parameter_entry *entry;
		size_t total_number_of_elements;
		size_t element_size;
		size_t byte_pos[2]; // 0 -> start, 1-> end
	};

	FILE *fp = NULL;
	struct json_value *json = NULL;
	uint64_t json_str_length = 0;
	uint64_t data_size = 0;
	char *json_str = NULL;
	enum tensor_status s = TENSOR_OK;
	struct config_info *config_info = NULL;

	fp = fopen(path, "rb");
	CHECK_OR_RETURN_STATUS(fp != NULL, TENSOR_ERR_IO, "cannot open file %s for loading the model", path);

	if (fseek(fp, 0, SEEK_END) != 0) {
		SET_ERROR(TENSOR_ERR_IO, "failed to find the size of the safetensor file %s", path);
		s = TENSOR_ERR_IO;
		goto cleanup;
	}
	long file_size = ftell(fp);
	if (file_size < 0 || fseek(fp, 0, SEEK_SET) != 0) {
		SET_ERROR(TENSOR_ERR_IO, "failed to find the size of the safetensor file %s", path);
		s = TENSOR_ERR_IO;
		goto cleanup;
	}

	// header length: 8 bytes, little-endian, read byte by byte, opposite of the write operation above
	unsigned char length_bytes[8];
	if (fread(length_bytes, 1, 8, fp) != 8) {
		SET_ERROR(TENSOR_ERR_IO, "failed to read the header length from the %s safetensor file of size %d bytes", path, 8);
		s = TENSOR_ERR_IO;
		goto cleanup;
	}
	for (size_t i = 0; i < 8; i++) {
		json_str_length |= (uint64_t)length_bytes[i] << (8 * i);
	}
	if (json_str_length < 2 || json_str_length > (uint64_t)file_size - 8) {
		SET_ERROR(TENSOR_ERR_FORMAT, "invalid header length %llu in the safetensor file %s of size %ld bytes", (unsigned long long)json_str_length, path, file_size);
		s = TENSOR_ERR_FORMAT;
		goto cleanup;
	}
	data_size = (uint64_t)file_size - 8 - json_str_length;

	json_str = (char *)calloc(json_str_length, sizeof(char));
	if (json_str == NULL) {
		SET_ERROR(TENSOR_ERR_ALLOC, "failed to allocate %llu bytes for loading the config/json string in safetensor file %s", (unsigned long long)json_str_length, path);
		s = TENSOR_ERR_ALLOC;
		goto cleanup;
	}

	if (fread(json_str, sizeof(char), json_str_length, fp) != json_str_length) {
		SET_ERROR(TENSOR_ERR_IO, "failed to read the config/json string from the %s safetensor file of size %llu bytes", path, (unsigned long long)json_str_length);
		s = TENSOR_ERR_IO;
		goto cleanup;
	}

	s = json_parse(json_str, json_str_length, &json);
	if (s != TENSOR_OK) {
		goto cleanup;
	}

	if (json->type != JSON_OBJECT) {
		SET_ERROR(TENSOR_ERR_FORMAT, "expected a json object as the config");
		s = TENSOR_ERR_FORMAT;
		goto cleanup;
	}

	config_info = calloc(m->parameter_count, sizeof(struct config_info));
	if (config_info == NULL) {
		SET_ERROR(TENSOR_ERR_ALLOC, "failed to allocate %zu bytes for the parameter config list", m->parameter_count * sizeof(struct config_info));
		s = TENSOR_ERR_ALLOC;
		goto cleanup;
	}

	size_t matched = 0;
	for (size_t i = 0; i < json->data.object.count; i++) {
		const struct json_member conf = json->data.object.members[i];
		if (strcmp("__metadata__", conf.key) == 0) {
			continue;
		}
		bool found = false;
		size_t j = 0;
		for (j = 0; j < m->parameter_count; j++) {
			if (strcmp(m->parameters[j].name, conf.key) == 0) {
				found = true;
				break;
			}
		}
		if (found == false) {
			SET_ERROR(TENSOR_ERR_FORMAT, "parameter name %s mentioned in the config has no parameter in the model", conf.key);
			s = TENSOR_ERR_FORMAT;
			goto cleanup;
		}
		struct parameter_entry *entry = &m->parameters[j];
		const struct tensor *value = entry->parameter->value;
		if (conf.value->type != JSON_OBJECT) {
			SET_ERROR(TENSOR_ERR_FORMAT, "config of the parameter %s is not a json object", entry->name);
			s = TENSOR_ERR_FORMAT;
			goto cleanup;
		}

		// dtype
		const struct json_value *dtype = json_object_find(conf.value, "dtype");
		if (dtype == NULL) {
			SET_ERROR(TENSOR_ERR_FORMAT, "safetensor file doesn't contain the dtype field of the parameter: %s", entry->name);
			s = TENSOR_ERR_FORMAT;
			goto cleanup;
		}
		if (dtype->type != JSON_STRING) {
			SET_ERROR(TENSOR_ERR_FORMAT, "dtype field's value is not a string of the parameter: %s", entry->name);
			s = TENSOR_ERR_FORMAT;
			goto cleanup;
		}
		if (strcmp(dtype->data.string_value, "F32") == 0) {
			if (value->dtype != DATA_TYPE_FLOAT32) {
				SET_ERROR(TENSOR_ERR_DTYPE, "safetensor file and the model contain different datatype for the parameter: %s, model dtype: %d, safetensor dtype: %s", entry->name, (int)value->dtype, dtype->data.string_value);
				s = TENSOR_ERR_DTYPE;
				goto cleanup;
			}
		} else if (strcmp(dtype->data.string_value, "I64") == 0) {
			if (value->dtype != DATA_TYPE_INT64) {
				SET_ERROR(TENSOR_ERR_DTYPE, "safetensor file and the model contain different datatype for the parameter: %s, model dtype: %d, safetensor dtype: %s", entry->name, (int)value->dtype, dtype->data.string_value);
				s = TENSOR_ERR_DTYPE;
				goto cleanup;
			}
		} else if (strcmp(dtype->data.string_value, "U8") == 0) {
			if (value->dtype != DATA_TYPE_UINT8) {
				SET_ERROR(TENSOR_ERR_DTYPE, "safetensor file and the model contain different datatype for the parameter: %s, model dtype: %d, safetensor dtype: %s", entry->name, (int)value->dtype, dtype->data.string_value);
				s = TENSOR_ERR_DTYPE;
				goto cleanup;
			}
		} else {
			SET_ERROR(TENSOR_ERR_DTYPE, "safetensor file contains an unsupported datatype for the parameter: %s, safetensor dtype: %s", entry->name, dtype->data.string_value);
			s = TENSOR_ERR_DTYPE;
			goto cleanup;
		}

		// shape: compared after skipping the leading 1s on both sides,
		// so [] matches [1, 1] and [128] matches [1, 128] (same bytes, same order)
		size_t dims[MAX_DIMS] = {0};
		size_t ndims = 0;
		size_t total_number_of_elements = 0;
		size_t element_size = tensor_data_type_size(value->dtype);
		uint64_t offset_start = 0, offset_end = 0;
		const struct json_value *shape = json_object_find(conf.value, "shape");
		if (shape == NULL) {
			SET_ERROR(TENSOR_ERR_FORMAT, "safetensor file doesn't contain the shape field of the parameter: %s", entry->name);
			s = TENSOR_ERR_FORMAT;
			goto cleanup;
		}
		if (shape->type != JSON_ARRAY) {
			SET_ERROR(TENSOR_ERR_FORMAT, "shape field's value is not an array of the parameter: %s", entry->name);
			s = TENSOR_ERR_FORMAT;
			goto cleanup;
		}
		ndims = shape->data.array.count;
		if (ndims > MAX_DIMS) {
			SET_ERROR(TENSOR_ERR_FORMAT, "shape field's number of dimensions exceed the permitted maximum dimension count %d of the parameter: %s, given number of dimensions: %zu", MAX_DIMS, entry->name, ndims);
			s = TENSOR_ERR_FORMAT;
			goto cleanup;
		}
		for (size_t k = 0; k < ndims; k++) {
			uint64_t dim;
			s = json_get_u64(shape->data.array.items[k], &dim);
			if (s != TENSOR_OK) {
				goto cleanup;
			}
			dims[k] = (size_t)dim;
		}

		size_t final_ndims = 0;
		size_t final_dims[MAX_DIMS] = {0};
		if (ndims == 0) {
			final_ndims = 2;
			if (entry->parameter->value->n_elements != 1) {
				SET_ERROR(TENSOR_ERR_SHAPE, "shape mismatch for parameter %s, the file holds a scalar, the parameter holds %zu elements", entry->name, entry->parameter->value->n_elements);
				s = TENSOR_ERR_SHAPE;
				goto cleanup;
			}
			final_dims[0] = 1;
			final_dims[1] = 1;
		} else if (ndims == 1) {
			if (entry->parameter->value->ndims == 2 && entry->parameter->value->dims[0] == 1) {
				if (entry->parameter->value->dims[1] != dims[0]) {
					SET_ERROR(TENSOR_ERR_SHAPE, "shape mismatch for parameter with name %s, expected a vector with {1, %zu} dims, got a vector with {1, %zu} dimensions", entry->name, entry->parameter->value->dims[1], dims[0]);
					s = TENSOR_ERR_SHAPE;
					goto cleanup;
				}
				final_dims[0] = 1;
				final_dims[1] = dims[0];
				final_ndims = 2;
			} else if (entry->parameter->value->ndims == 2 && entry->parameter->value->dims[1] == 1) {
				if (entry->parameter->value->dims[0] != dims[0]) {
					SET_ERROR(TENSOR_ERR_SHAPE, "shape mismatch for parameter with name %s, expected a vector with {%zu, 1} dims, got a vector with {%zu, 1} dimensions", entry->name, entry->parameter->value->dims[0], dims[0]);
					s = TENSOR_ERR_SHAPE;
					goto cleanup;
				}
				final_dims[0] = dims[0];
				final_dims[1] = 1;
				final_ndims = 2;
			} else {
				size_t dims_larger_than_one = 0;
				for (size_t k = 0; k < entry->parameter->value->ndims; k++) {
					if (entry->parameter->value->dims[k] != 1) {
						dims_larger_than_one++;
					}
				}
				if (entry->parameter->value->n_elements != dims[0] || dims_larger_than_one > 1) {
					SET_ERROR(TENSOR_ERR_SHAPE, "shape mismatch for parameter %s, the file holds a vector of %zu elements, the parameter holds %zu elements in %zu dimensions", entry->name, dims[0], entry->parameter->value->n_elements, entry->parameter->value->ndims);
					s = TENSOR_ERR_SHAPE;
					goto cleanup;
				}
				final_ndims = entry->parameter->value->ndims;
				memcpy(final_dims, entry->parameter->value->dims, sizeof(size_t) * final_ndims);
			}
		} else {
			if (ndims != entry->parameter->value->ndims) {
				SET_ERROR(TENSOR_ERR_SHAPE, "shape mismatch for parameter with name %s, config assumed a tensor with %zu dimensions, parameter has %zu dimensions", entry->name, ndims, entry->parameter->value->ndims);
				s = TENSOR_ERR_SHAPE;
				goto cleanup;
			} else {
				final_ndims = ndims;
				for (size_t k = 0; k < entry->parameter->value->ndims; k++) {
					if (entry->parameter->value->dims[k] != dims[k]) {
						SET_ERROR(TENSOR_ERR_SHAPE, "shape mismatch for parameter with name %s, config assumed a tensor with %zu elements at dimension %zu, parameter has %zu elements at dimension %zu", entry->name, dims[k], k, entry->parameter->value->dims[k], k);
						s = TENSOR_ERR_SHAPE;
						goto cleanup;
					}
				}
				memcpy(final_dims, dims, sizeof(size_t) * ndims);
			}
		}

		s = tensor_calculate_total_elements(final_ndims, final_dims, &total_number_of_elements);
		if (s != TENSOR_OK) {
			goto cleanup;
		}

		// the bytes are read straight into the tensor, so it must be contiguous
		size_t expected_stride = 1;
		for (size_t k = value->ndims; k-- > 0;) {
			if (value->dims[k] != 1 && value->strides[k] != expected_stride) {
				SET_ERROR(TENSOR_ERR_LAYOUT, "parameter %s is not contiguous, cannot load the values into it", entry->name);
				s = TENSOR_ERR_LAYOUT;
				goto cleanup;
			}
			expected_stride *= value->dims[k];
		}

		// data offset
		const struct json_value *data_offsets = json_object_find(conf.value, "data_offsets");
		if (data_offsets == NULL) {
			SET_ERROR(TENSOR_ERR_FORMAT, "safetensor file doesn't contain the data_offsets field of the parameter: %s", entry->name);
			s = TENSOR_ERR_FORMAT;
			goto cleanup;
		}
		if (data_offsets->type != JSON_ARRAY) {
			SET_ERROR(TENSOR_ERR_FORMAT, "data_offsets field's value is not an array of the parameter: %s", entry->name);
			s = TENSOR_ERR_FORMAT;
			goto cleanup;
		}
		if (data_offsets->data.array.count != 2) {
			SET_ERROR(TENSOR_ERR_FORMAT, "data_offsets field's array must contain only the start byte offset and end byte offset of the parameter: %s, have %zu elements in the data_offsets array", entry->name, data_offsets->data.array.count);
			s = TENSOR_ERR_FORMAT;
			goto cleanup;
		}
		s = json_get_u64(data_offsets->data.array.items[0], &offset_start);
		if (s != TENSOR_OK) {
			goto cleanup;
		}
		s = json_get_u64(data_offsets->data.array.items[1], &offset_end);
		if (s != TENSOR_OK) {
			goto cleanup;
		}
		if (offset_start > offset_end) {
			SET_ERROR(TENSOR_ERR_FORMAT, "data_offsets array in the config, must have ending offset value greater than start offset value of the parameter %s", entry->name);
			s = TENSOR_ERR_FORMAT;
			goto cleanup;
		}
		if (offset_end > data_size) {
			SET_ERROR(TENSOR_ERR_FORMAT, "data_offsets of the parameter %s end at byte %llu, past the end of the data (%llu bytes)", entry->name, (unsigned long long)offset_end, (unsigned long long)data_size);
			s = TENSOR_ERR_FORMAT;
			goto cleanup;
		}
		if ((offset_end - offset_start) != (total_number_of_elements * element_size)) {
			SET_ERROR(TENSOR_ERR_FORMAT, "conflicting total number of byte count for the parameter %s, through dimension count: %zu bytes, though config: %llu bytes", entry->name, (total_number_of_elements * element_size), (unsigned long long)(offset_end - offset_start));
			s = TENSOR_ERR_FORMAT;
			goto cleanup;
		}
		if (config_info[j].entry != NULL) {
			SET_ERROR(TENSOR_ERR_FORMAT, "parameter %s appears more than once in the config", entry->name);
			s = TENSOR_ERR_FORMAT;
			goto cleanup;
		}
		config_info[j].entry = entry;
		config_info[j].byte_pos[0] = (size_t)offset_start;
		config_info[j].byte_pos[1] = (size_t)offset_end;
		config_info[j].total_number_of_elements = total_number_of_elements;
		config_info[j].element_size = element_size;
		matched++;
	}
	if (matched != m->parameter_count) {
		SET_ERROR(TENSOR_ERR_FORMAT, "safetensor file contains %zu of the %zu parameters of the model", matched, m->parameter_count);
		s = TENSOR_ERR_FORMAT;
		goto cleanup;
	}

	for (size_t i = 0; i < m->parameter_count; i++) {
		for (size_t j = i + 1; j < m->parameter_count; j++) {
			if (config_info[i].byte_pos[0] > config_info[j].byte_pos[0]) {
				struct config_info tmp = config_info[i];
				config_info[i] = config_info[j];
				config_info[j] = tmp;
			}
		}
	}

	size_t expected_start = 0;
	for (size_t i = 0; i < m->parameter_count; i++) {
		if (config_info[i].byte_pos[0] != expected_start) {
			SET_ERROR(TENSOR_ERR_FORMAT, "data_offsets in the config must have non-overlapping offsets and must not have gaps between tensors, parameter %s starts at %zu, expected %zu", config_info[i].entry->name, config_info[i].byte_pos[0], expected_start);
			s = TENSOR_ERR_FORMAT;
			goto cleanup;
		}
		expected_start = config_info[i].byte_pos[1];
	}
	if (expected_start != data_size) {
		SET_ERROR(TENSOR_ERR_FORMAT, "tensors cover %zu bytes but the file has %llu bytes of data", expected_start, (unsigned long long)data_size);
		s = TENSOR_ERR_FORMAT;
		goto cleanup;
	}

	for (size_t i = 0; i < m->parameter_count; i++) {
		struct config_info cnf = config_info[i];
		size_t n = fread((unsigned char *)cnf.entry->parameter->value->data_ptr, sizeof(unsigned char), cnf.element_size * cnf.total_number_of_elements, fp);
		if (n != cnf.element_size * cnf.total_number_of_elements) {
			SET_ERROR(TENSOR_ERR_IO, "failed reading %zu bytes of values for the parameter %s", (cnf.total_number_of_elements * cnf.element_size), cnf.entry->name);
			s = TENSOR_ERR_IO;
			goto cleanup;
		}
	}

cleanup:
	json_free(json);
	free(json_str);
	free(config_info);
	fclose(fp);
	return s;
}
