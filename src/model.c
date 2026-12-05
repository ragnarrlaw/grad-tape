#include "internal.h"
#include "lib.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MODEL_INITIAL_CAPACITY 10

/**
 * A model by definition is the architecture plus the parameters.
 * Architecture - provided through functions
 * Parameters are provided through parameters on the model
 * Parameter is a node
 * Model owns the parameters and the list it frees the parameters when the model is freed.
 * */

struct model *model_init(enum tensor_data_type dtype) {
	CHECK_OR_RETURN_NULL(tensor_data_type_is_floating(dtype) == true, TENSOR_ERR_DTYPE, "model data type must be a floating point data type");
	struct parameter_entry *list = (struct parameter_entry *)calloc(MODEL_INITIAL_CAPACITY, sizeof(struct parameter_entry));
	CHECK_OR_RETURN_NULL(list != NULL, TENSOR_ERR_ALLOC, "model allocation failed cannot allocate parameter entries for the model of size, %zu bytes", 10 * sizeof(struct parameter_entry));
	struct model *m = (struct model *)calloc(1, sizeof(struct model));
	if (m == NULL) {
		free(list);
		SET_ERROR_AND_RETURN_VALUE(TENSOR_ERR_ALLOC, NULL, "model allocation failed cannot allocate memory of size, %zu bytes", sizeof(struct model));
	}
	m->parameter_count = 0;
	m->parameter_capacity = MODEL_INITIAL_CAPACITY;
	m->parameters = list;
	m->dtype = dtype;
	return m;
}

void model_free(struct model *m) {
	if (m == NULL) {
		return;
	}
	if (m->parameters != NULL) {
		for (size_t i = m->parameter_count; i-- > 0;) {
			node_free(m->parameters[i].parameter);
		}
		free(m->parameters);
		m->parameter_count = 0;
		m->parameter_capacity = 0;
	}
	free(m);
}

enum tensor_status model_rollback(struct model *m, size_t mark) {
	CHECK_OR_RETURN_STATUS(m != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	CHECK_OR_RETURN_STATUS(mark <= m->parameter_count, TENSOR_ERR_ARGUMENT, "rollback mark %zu is past the current parameter count %zu", mark, m->parameter_count);
	for (size_t i = m->parameter_count; i-- > mark;) {
		node_free(m->parameters[i].parameter);
		m->parameters[i].name[0] = '\0';
		m->parameters[i].parameter = NULL;
	}
	m->parameter_count = mark;
	return TENSOR_OK;
}

struct node *model_add_parameter(struct model *m, const char *name, struct tensor *value) {
	CHECK_OR_RETURN_NULL(m != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	CHECK_OR_RETURN_NULL(name != NULL, TENSOR_ERR_ARGUMENT, "input parameter name set to NULL");
	const size_t length = strlen(name);
	CHECK_OR_RETURN_NULL(length > 0 && length < PARAMETER_NAME_LENGTH, TENSOR_ERR_ARGUMENT, "parameter name must be 1 to %d characters long, got %zu", PARAMETER_NAME_LENGTH - 1, length);
	CHECK_OR_RETURN_NULL(value != NULL, TENSOR_ERR_ARGUMENT, "input tensor value set to NULL");
	CHECK_OR_RETURN_NULL(value->dtype == m->dtype, TENSOR_ERR_DTYPE, "input tensor and the model have different data types model: %d, tensor %d", (int)m->dtype, (int)value->dtype);
	for (size_t i = 0; i < m->parameter_count; i++) {
		CHECK_OR_RETURN_NULL(strcmp(m->parameters[i].name, name) != 0, TENSOR_ERR_ARGUMENT, "there exists a parameter with the same name in the parameter list at index %zu, with %s", i, m->parameters[i].name);
	}

	struct parameter_entry *list = NULL;
	if (m->parameter_count == m->parameter_capacity) {
		list = realloc(m->parameters, sizeof(struct parameter_entry) * m->parameter_capacity * 2);
		CHECK_OR_RETURN_NULL(list != NULL, TENSOR_ERR_ALLOC, "cannot extend the list of parameters by allocating %zu bytes", sizeof(struct parameter_entry) * m->parameter_capacity * 2);
		m->parameters = list;
		m->parameter_capacity *= 2;
	}

	struct node *n_param = node_init_param(value);
	if (n_param == NULL) {
		return NULL;
	}

	size_t param_index = m->parameter_count++;
	memcpy(m->parameters[param_index].name, name, length + 1);
	m->parameters[param_index].parameter = n_param;
	return n_param;
}

enum tensor_status model_datatype(const struct model *m, enum tensor_data_type *dtype) {
	CHECK_OR_RETURN_STATUS(m != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	*dtype = m->dtype;
	return TENSOR_OK;
}

size_t model_parameter_count(const struct model *m) {
	CHECK_OR_RETURN_VALUE(m != NULL, TENSOR_ERR_ARGUMENT, 0, "input model set to NULL");
	return m->parameter_count;
}

/* for loops: zero-grad, SGD, the checker */
struct node *model_parameter_at(const struct model *m, size_t index) {
	CHECK_OR_RETURN_NULL(m != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	CHECK_OR_RETURN_NULL(m->parameter_count > index, TENSOR_ERR_ARGUMENT, "index should be less than the number of parameters in the model %zu, got %zu", m->parameter_count, index);
	return m->parameters[index].parameter;
}

enum tensor_status model_zero_grad(struct model *m) {
	CHECK_OR_RETURN_STATUS(m != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	for (size_t i = m->parameter_count; i-- > 0;) {
		enum tensor_status s = node_zero_grad(m->parameters[i].parameter);
		if (s != TENSOR_OK) {
			return s;
		}
	}
	return TENSOR_OK;
}

enum tensor_status model_sgd_update(struct model *m, double learning_rate) {
	CHECK_OR_RETURN_STATUS(m != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	CHECK_OR_RETURN_STATUS(learning_rate > 0 && isfinite(learning_rate), TENSOR_ERR_ARGUMENT, "learning rate must be positive and finite");
	for (size_t i = m->parameter_count; i-- > 0;) {
		enum tensor_status s = node_sgd_step(m->parameters[i].parameter, learning_rate);
		if (s != TENSOR_OK) {
			return s;
		}
	}
	return TENSOR_OK;
}

enum tensor_status model_save_safetensors(const struct model *m, const char *path) {
	CHECK_OR_RETURN_STATUS(path != NULL, TENSOR_ERR_ARGUMENT, "path of the file is set to NULL");
	CHECK_OR_RETURN_STATUS(strcmp(path, "") != 0, TENSOR_ERR_ARGUMENT, "path of the file is empty");

	FILE *fp = fopen(path, "wb");
	CHECK_OR_RETURN_STATUS(fp != NULL, TENSOR_ERR_IO, "cannot open file %s for saving the model", path);

	return TENSOR_OK;
}   

/* fills an already-built model, matched by name */
enum tensor_status model_load_safetensors(struct model *m, const char *path) {
	return TENSOR_OK;
}

