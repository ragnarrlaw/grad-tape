#include "internal.h"
#include "lib.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

/**
 * A model by definition is the architecture plus the parameters.
 * Achitecture - provided through functions
 * Parameters are provided through parameters on the model
 * Parameter is a node
 * Model owns the parameters and the list it frees the parameters when the model is freed.
 * */

struct model *model_init(enum tensor_data_type dtype) {
  CHECK_OR_RETURN_NULL(tensor_data_type_is_floating(dtype) == true, TENSOR_ERR_DTYPE, "model data type must be a floating point data type");
	struct parameter_entry *list = (struct parameter_entry *)calloc(10, sizeof(struct parameter_entry));
	CHECK_OR_RETURN_NULL(list != NULL, TENSOR_ERR_ALLOC, "model allocation failed cannot allocate parameter entries for the model of size, %zu bytes", 10 * sizeof(struct parameter_entry));
	struct model *m = (struct model *)calloc(1, sizeof(struct model));
	if (m == NULL) {
		free(list);
		SET_ERROR_AND_RETURN_VALUE(TENSOR_ERR_ALLOC, NULL, "model allocation failed cannot allocate memory of size, %zu bytes", sizeof(struct model));
	}
	m->parameter_count = 0;
	m->parameter_capacity = 10;
	m->parameters = list;
  m->dtype = dtype;
	return m;
}

void model_free(struct model *model) {
	if (model == NULL) {
		return;
	}
	if (model->parameters != NULL) {
		free(model->parameters);
		model->parameter_count = 0;
		model->parameter_capacity = 0;
	}
	free(model);
}

struct node *model_add_parameter(struct model *model, const char *name, struct tensor *value) {
	CHECK_OR_RETURN_NULL(model != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	CHECK_OR_RETURN_NULL(name != NULL, TENSOR_ERR_ARGUMENT, "input parameter name set to NULL");
	CHECK_OR_RETURN_NULL(value != NULL, TENSOR_ERR_ARGUMENT, "input tensor value set to NULL");
	CHECK_OR_RETURN_NULL(value->dtype == model->dtype, TENSOR_ERR_DTYPE, "input tensor and the model have different data types model: %d, tensor %d", (int)model->dtype, (int)value->dtype);
	for (size_t i = 0; i < model->parameter_count; i++) {
		CHECK_OR_RETURN_NULL(strcmp(model->parameters[i].name, name) != 0, TENSOR_ERR_ARGUMENT, "there exists a parameter with the same name in the parameter list at index %zu, with %s", i, model->parameters[i].name);
	}

	struct parameter_entry *list = NULL;
	if (model->parameter_count == model->parameter_capacity) {
		list = realloc(model->parameters, sizeof(struct parameter_entry) * model->parameter_capacity * 2);
		CHECK_OR_RETURN_NULL(list != NULL, TENSOR_ERR_ALLOC, "cannot extend the list of parameters by allocating %zu bytes", sizeof(struct parameter_entry) * model->parameter_capacity * 2);
		model->parameters = list;
		model->parameter_capacity *= 2;
	}

	struct node *n_param = node_init_param(value);
	if (n_param == NULL) {
		return NULL;
	}

	size_t param_index = model->parameter_count++;
	strncpy(model->parameters[param_index].name, name, sizeof(char) * PARAMETER_NAME_LENGTH);
	model->parameters[param_index].parameter = n_param;
	model->parameters[param_index].node_index = param_index;
	return n_param;
}

enum tensor_status model_datatype(const struct model *model, enum tensor_data_type *dtype) {
	CHECK_OR_RETURN_STATUS(model != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	*dtype = model->dtype;
  return TENSOR_OK;
}

size_t model_parameter_count(const struct model *model) {
	CHECK_OR_RETURN_VALUE(model != NULL, TENSOR_ERR_ARGUMENT, 0, "input model set to NULL");
	return model->parameter_count;
}

/* for loops: zero-grad, SGD, the checker */
struct node *model_parameter_at(const struct model *model, size_t index) {
	CHECK_OR_RETURN_NULL(model != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	CHECK_OR_RETURN_NULL(model->parameter_count > index, TENSOR_ERR_ARGUMENT, "index should be less than the number of parameters in the model %zu, got %zu", model->parameter_count, index);
	return model->parameters[index].parameter;
}

enum tensor_status model_zero_grad(struct model *model) {
	CHECK_OR_RETURN_STATUS(model != NULL, TENSOR_ERR_ARGUMENT, 0, "input model set to NULL");
	for (size_t i = model->parameter_count; i-- > 0;) {
		node_zero_grad(model->parameters[i].parameter);
	}
	return TENSOR_OK;
}
