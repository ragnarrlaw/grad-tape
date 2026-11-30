#include "internal.h"
#include "lib.h"
#include <stdio.h>
#include <string.h>

#define LINEAR_NDIMS 2

enum tensor_status linear_init_param(struct model *m, struct rand_state *rs, size_t in, size_t out, const char *name, struct node **weight_out, struct node **bias_out) {
	CHECK_OR_RETURN_STATUS(m != NULL, TENSOR_ERR_ARGUMENT, "input model is set to NULL");
	CHECK_OR_RETURN_STATUS(rs != NULL, TENSOR_ERR_ARGUMENT, "input random number generator is set to NULL");
	CHECK_OR_RETURN_STATUS(name != NULL, TENSOR_ERR_ARGUMENT, "input name is set to NULL");
	CHECK_OR_RETURN_STATUS(strlen(name) > 0 && strlen(name) < PARAMETER_NAME_LENGTH, TENSOR_ERR_ARGUMENT, "parameter name must be 1 to %d characters long, got %zu", PARAMETER_NAME_LENGTH - 1, strlen(name));
	CHECK_OR_RETURN_STATUS(in > 0, TENSOR_ERR_ARGUMENT, "input input features must be greater than zero");
	CHECK_OR_RETURN_STATUS(out > 0, TENSOR_ERR_ARGUMENT, "input output features must be greater than zero");
	CHECK_OR_RETURN_STATUS(weight_out != NULL, TENSOR_ERR_ARGUMENT, "input weight out node is set to NULL");
	CHECK_OR_RETURN_STATUS(bias_out != NULL, TENSOR_ERR_ARGUMENT, "input bias out node is set to NULL");

	char weight_name[PARAMETER_NAME_LENGTH];
	const int w_written = snprintf(weight_name, sizeof(weight_name), "%s.weight", name);
	CHECK_OR_RETURN_STATUS(w_written > 0 && (size_t)w_written < sizeof(weight_name), TENSOR_ERR_ARGUMENT, "layer name '%s' is too long", name);
	char bias_name[PARAMETER_NAME_LENGTH];
	const int b_written = snprintf(bias_name, sizeof(bias_name), "%s.bias", name);
	CHECK_OR_RETURN_STATUS(b_written > 0 && (size_t)b_written < sizeof(bias_name), TENSOR_ERR_ARGUMENT, "layer name '%s' is too long", name);

	struct tensor *w = NULL;
	size_t w_dims[LINEAR_NDIMS] = {in, out};
	struct tensor *b = NULL;
	size_t b_dims[LINEAR_NDIMS] = {1, out};

	switch (m->dtype) {
	case DATA_TYPE_FLOAT32: {
		w = tensor_init_rand_kaiming_normal_f32(rs, LINEAR_NDIMS, w_dims);
		if (w == NULL) {
			return tensor_last_error()->status;
		}
		b = tensor_init_zero(DATA_TYPE_FLOAT32, LINEAR_NDIMS, b_dims);
		if (b == NULL) {
			tensor_free(w);
			return tensor_last_error()->status;
		}
	}; break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "datatype is not known, got: %d", (int)m->dtype);
	}

	// make a check point before you add parameters incase there is potential intermediate failure on initialization
	const size_t mark = m->parameter_count;

	struct node *n_w = model_add_parameter(m, weight_name, w);
	if (n_w == NULL) {
		tensor_free(w);
		tensor_free(b);
		return tensor_last_error()->status;
	}

	struct node *n_b = model_add_parameter(m, bias_name, b);
	if (n_b == NULL) {
		model_rollback(m, mark);
		tensor_free(b);
		return tensor_last_error()->status;
	}
	*weight_out = n_w;
	*bias_out = n_b;
	return TENSOR_OK;
}

struct node *linear_apply(struct tape *t, struct node *weight, struct node *bias, struct node *x) {
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ARGUMENT, "input tape is set to NULL");
	CHECK_OR_RETURN_NULL(weight != NULL, TENSOR_ERR_ARGUMENT, "input weight is set to NULL");
	CHECK_OR_RETURN_NULL(bias != NULL, TENSOR_ERR_ARGUMENT, "input bias is set to NULL");
	CHECK_OR_RETURN_NULL(weight->value != NULL, TENSOR_ERR_ARGUMENT, "input weight's value tensor is set to NULL");
	CHECK_OR_RETURN_NULL(bias->value != NULL, TENSOR_ERR_ARGUMENT, "input bias's value tensor is set to NULL");
	CHECK_OR_RETURN_NULL(x != NULL, TENSOR_ERR_ARGUMENT, "inputs for the linear layer is set to NULL");
	CHECK_OR_RETURN_NULL(weight->value->ndims == 2 && bias->value->ndims == 2 && weight->value->dims[weight->value->ndims - 1] == bias->value->dims[bias->value->ndims - 1], TENSOR_ERR_SHAPE, "mismatch between the weights dimensions and the bias dimensions, weight and bias must be 2 dimensional and weight must have [in, out] and bias must have [1, out] as dimensions");
	CHECK_OR_RETURN_NULL(bias->value->dims[0] == 1, TENSOR_ERR_SHAPE, "input bias contains a value tensor with batch dimension greater than one, the shape of bias should be [1, number of neurons], got: [%zu, %zu]", bias->value->dims[0], bias->value->dims[1]);
	CHECK_OR_RETURN_NULL(bias->value->dims[1] == weight->value->dims[1], TENSOR_ERR_SHAPE, "dimension mismatch, weight's value tensor out features don't match bias's value tensors out featueres, weights dims[1]: %zu, bias dims[1]: %zu", weight->value->dims[1], bias->value->dims[1]);
	struct node *im = node_op_matmul(t, x, weight);
	if (im == NULL) {
		return NULL;
	}
	return node_op_add(t, im, bias);
}
