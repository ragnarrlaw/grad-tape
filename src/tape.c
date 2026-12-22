#include "internal.h"
#include "lib.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

struct tape *tape_init(size_t capacity) {
	CHECK_OR_RETURN_NULL(capacity > 0, TENSOR_ERR_ARGUMENT, "capacity of the tape should be greater than zero");
	struct tape *t = (struct tape *)calloc(1, sizeof(struct tape));
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ALLOC, "tape of size %zu bytes cannot be allocated, memory allocation failed", sizeof(struct tape));

	t->list = (struct node **)calloc(capacity, sizeof(struct node *));
	if (t->list == NULL) {
		free(t);
		SET_ERROR_AND_RETURN_VALUE(TENSOR_ERR_ALLOC, NULL, "tape with capacity %zu of size %zu bytes cannot be allocated, memory allocation failed", capacity, capacity * sizeof(struct node *));
	}

	t->capacity = capacity;
	t->length = 0;
	return t;
}

enum tensor_status tape_add_node(struct tape *t, struct node *n) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "tape is set to NULL");
	CHECK_OR_RETURN_STATUS(n != NULL, TENSOR_ERR_ARGUMENT, "node to be added is set to NULL");
	if (t->length == t->capacity) {
		size_t new_cap = (t->capacity * 2);
		struct node **list = realloc(t->list, sizeof(struct node *) * new_cap);
		if (list == NULL) {
			SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_ALLOC, "tape cannot be extended, memory allocation failed for allocating, %zu bytes", sizeof(struct node *) * new_cap);
		}
		t->capacity = new_cap;
		t->list = list;
	}
	t->list[t->length++] = n;
	return TENSOR_OK;
}

void tape_free(struct tape *t) {
	if (t == NULL) {
		return;
	}
	for (size_t i = t->length; i-- > 0;) {
		node_free(t->list[i]);
	}
	free(t->list);
	free(t);
}

/* will free every node on it and reset the tape */
void tape_reset(struct tape *t) {
	if (t == NULL || t->list == NULL) {
		return;
	}
	for (size_t i = t->length; i-- > 0;) {
		node_free(t->list[i]);
	}
	t->length = 0;
}

struct node *node_init(void) {
	struct node *n = (struct node *)calloc(1, sizeof(struct node));
	CHECK_OR_RETURN_NULL(n != NULL, TENSOR_ERR_ALLOC, "node allocation failed, cannot allocate memory of size %zu bytes", sizeof(struct node));
	return n;
}

void node_free(struct node *n) {
	if (!n) {
		return;
	}
	tensor_free(n->value);
	if (n->gradient) {
		tensor_free(n->gradient);
	}
	if (n->saved) {
		tensor_free(n->saved);
	}
	free(n);
}

const struct tensor *node_values(const struct node *n) {
	CHECK_OR_RETURN_NULL(n != NULL, TENSOR_ERR_ARGUMENT, "node set to NULL");
	return n->value;
}

const struct tensor *node_gradients(const struct node *n) {
	CHECK_OR_RETURN_NULL(n != NULL, TENSOR_ERR_ARGUMENT, "node set to NULL");
	return n->gradient;
}

bool node_requires_gradients(const struct node *n) {
	CHECK_OR_RETURN_VALUE(n != NULL, TENSOR_ERR_ARGUMENT, false, "node set to NULL");
	return n->requires_grad;
}

/* Leaves: nodes with no inputs. Each one takes ownership of the tensor it is given. */
struct node *node_init_param(struct tensor *value) {
	CHECK_OR_RETURN_NULL(value != NULL, TENSOR_ERR_ARGUMENT, "input tensor value is set to NULL");
	CHECK_OR_RETURN_NULL(tensor_data_type_is_floating(value->dtype) == true, TENSOR_ERR_DTYPE, "input tensor value data type must be flaoting point numbers, got %d", (int)value->dtype);

	struct tensor *grads = tensor_init_zero(value->dtype, value->ndims, value->dims);
	if (grads == NULL) {
		return NULL;
	}

	struct node *n = node_init();
	if (n == NULL) {
		tensor_free(grads);
		return NULL;
	}
	n->value = value;
	n->requires_grad = true;
	n->input_count = 0;
	n->gradient = grads;
	n->saved = NULL;
	n->op = NODE_OP_LEAF;
	return n;
}

struct node *node_init_input(struct tape *t, struct tensor *value) {
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ARGUMENT, "tape is set to NULL");
	CHECK_OR_RETURN_NULL(value != NULL, TENSOR_ERR_ARGUMENT, "input tensor value is set to NULL");

	struct node *n = node_init();
	if (n == NULL) {
		return NULL;
	}

	if (tape_add_node(t, n) != TENSOR_OK) {
		free(n);
		return NULL;
	}

	n->value = value;
	n->requires_grad = false;
	n->input_count = 0;
	n->gradient = NULL;
	n->saved = NULL;
	n->op = NODE_OP_LEAF;
	return n;
}

struct node *node_op_matmul(struct tape *t, struct node *a, struct node *b) {
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ARGUMENT, "tape argument is set to NULL");
	CHECK_OR_RETURN_NULL(a != NULL, TENSOR_ERR_ARGUMENT, "input node 'a' is set to NULL");
	CHECK_OR_RETURN_NULL(a->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of node 'a' is set to NULL");
	CHECK_OR_RETURN_NULL(b != NULL, TENSOR_ERR_ARGUMENT, "input node 'b' is set to NULL");
	CHECK_OR_RETURN_NULL(b->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of node 'b' is set to NULL");
	CHECK_OR_RETURN_NULL(b->value->dtype == a->value->dtype, TENSOR_ERR_DTYPE, "values tensor of node 'a' and 'b' have different data types, 'a': %d, 'b': %d", (int)a->value->dtype, (int)b->value->dtype);

	size_t resulting_ndims = 0;
	size_t resulting_dims[MAX_DIMS] = {0};
	enum tensor_data_type resulting_data_type = a->value->dtype;

	enum tensor_status s = compute_matmul_shape(a->value, b->value, &resulting_ndims, resulting_dims);
	if (s != TENSOR_OK) {
		return NULL;
	}

	struct tensor *values = tensor_init(resulting_data_type, resulting_ndims, resulting_dims);
	if (values == NULL) {
		return NULL;
	}

	s = tensor_matmul(a->value, b->value, values);
	if (s != TENSOR_OK) {
		tensor_free(values);
		return NULL;
	}

	struct tensor *grads = NULL;
	bool requires_grad = a->requires_grad || b->requires_grad;
	if (requires_grad == true) {
		grads = tensor_init_zero(resulting_data_type, resulting_ndims, resulting_dims);
		if (grads == NULL) {
			tensor_free(values);
			return NULL;
		}
	}

	struct node *n = node_init();
	if (n == NULL) {
		tensor_free(grads);
		tensor_free(values);
		return NULL;
	}

	if (tape_add_node(t, n) != TENSOR_OK) {
		tensor_free(grads);
		tensor_free(values);
		free(n);
		return NULL;
	}

	n->requires_grad = requires_grad;
	n->value = values;
	n->gradient = grads;
	n->parents[0] = a;
	n->parents[1] = b;
	n->input_count = 2;
	n->op = NODE_OP_MATMUL;
	n->saved = NULL;
	return n;
}

struct node *node_op_add(struct tape *t, struct node *a, struct node *b) {
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ARGUMENT, "tape argument is set to NULL");
	CHECK_OR_RETURN_NULL(a != NULL, TENSOR_ERR_ARGUMENT, "input node 'a' is set to NULL");
	CHECK_OR_RETURN_NULL(a->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of node 'a' is set to NULL");
	CHECK_OR_RETURN_NULL(b != NULL, TENSOR_ERR_ARGUMENT, "input node 'b' is set to NULL");
	CHECK_OR_RETURN_NULL(b->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of node 'b' is set to NULL");
	CHECK_OR_RETURN_NULL(b->value->dtype == a->value->dtype, TENSOR_ERR_DTYPE, "values tensor of node 'a' and 'b' have different data types, 'a': %d, 'b': %d", (int)a->value->dtype, (int)b->value->dtype);

	enum tensor_data_type resulting_data_type = a->value->dtype;
	size_t resulting_ndims = 0;
	size_t resulting_dims[MAX_DIMS] = {0};

	enum tensor_status s = compute_broadcast_tensor_shape(a->value, b->value, &resulting_ndims, resulting_dims);
	if (s != TENSOR_OK) {
		return NULL;
	}

	struct tensor *values = tensor_init(resulting_data_type, resulting_ndims, resulting_dims);
	if (values == NULL) {
		return NULL;
	}

	s = tensor_add(a->value, b->value, values);
	if (s != TENSOR_OK) {
		tensor_free(values);
		return NULL;
	}

	struct tensor *grads = NULL;
	bool requires_grad = a->requires_grad || b->requires_grad;
	if (requires_grad == true) {
		grads = tensor_init_zero(resulting_data_type, resulting_ndims, resulting_dims);
		if (grads == NULL) {
			tensor_free(values);
			return NULL;
		}
	}

	struct node *n = node_init();
	if (n == NULL) {
		tensor_free(grads);
		tensor_free(values);
		return NULL;
	}

	if (tape_add_node(t, n) != TENSOR_OK) {
		tensor_free(grads);
		tensor_free(values);
		free(n);
		return NULL;
	}

	n->requires_grad = requires_grad;
	n->value = values;
	n->gradient = grads;
	n->parents[0] = a;
	n->parents[1] = b;
	n->input_count = 2;
	n->op = NODE_OP_ADD;
	n->saved = NULL;
	return n;
}

struct node *node_op_sub(struct tape *t, struct node *a, struct node *b) {
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ARGUMENT, "tape argument is set to NULL");
	CHECK_OR_RETURN_NULL(a != NULL, TENSOR_ERR_ARGUMENT, "input node 'a' is set to NULL");
	CHECK_OR_RETURN_NULL(a->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of node 'a' is set to NULL");
	CHECK_OR_RETURN_NULL(b != NULL, TENSOR_ERR_ARGUMENT, "input node 'b' is set to NULL");
	CHECK_OR_RETURN_NULL(b->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of node 'b' is set to NULL");
	CHECK_OR_RETURN_NULL(b->value->dtype == a->value->dtype, TENSOR_ERR_DTYPE, "values tensor of node 'a' and 'b' have different data types, 'a': %d, 'b': %d", (int)a->value->dtype, (int)b->value->dtype);

	enum tensor_data_type resulting_data_type = a->value->dtype;
	size_t resulting_ndims = 0;
	size_t resulting_dims[MAX_DIMS] = {0};

	enum tensor_status s = compute_broadcast_tensor_shape(a->value, b->value, &resulting_ndims, resulting_dims);
	if (s != TENSOR_OK) {
		return NULL;
	}

	struct tensor *values = tensor_init(resulting_data_type, resulting_ndims, resulting_dims);
	if (values == NULL) {
		return NULL;
	}

	s = tensor_sub(a->value, b->value, values);
	if (s != TENSOR_OK) {
		tensor_free(values);
		return NULL;
	}

	struct tensor *grads = NULL;
	bool requires_grad = a->requires_grad || b->requires_grad;
	if (requires_grad == true) {
		grads = tensor_init_zero(resulting_data_type, resulting_ndims, resulting_dims);
		if (grads == NULL) {
			tensor_free(values);
			return NULL;
		}
	}

	struct node *n = node_init();
	if (n == NULL) {
		tensor_free(grads);
		tensor_free(values);
		return NULL;
	}

	if (tape_add_node(t, n) != TENSOR_OK) {
		tensor_free(grads);
		tensor_free(values);
		free(n);
		return NULL;
	}

	n->requires_grad = requires_grad;
	n->value = values;
	n->gradient = grads;
	n->parents[0] = a;
	n->parents[1] = b;
	n->input_count = 2;
	n->op = NODE_OP_SUB;
	n->saved = NULL;
	return n;
}

struct node *node_op_mul(struct tape *t, struct node *a, struct node *b) {
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ARGUMENT, "tape argument is set to NULL");
	CHECK_OR_RETURN_NULL(a != NULL, TENSOR_ERR_ARGUMENT, "input node 'a' is set to NULL");
	CHECK_OR_RETURN_NULL(a->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of node 'a' is set to NULL");
	CHECK_OR_RETURN_NULL(b != NULL, TENSOR_ERR_ARGUMENT, "input node 'b' is set to NULL");
	CHECK_OR_RETURN_NULL(b->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of node 'b' is set to NULL");
	CHECK_OR_RETURN_NULL(b->value->dtype == a->value->dtype, TENSOR_ERR_DTYPE, "values tensor of node 'a' and 'b' have different data types, 'a': %d, 'b': %d", (int)a->value->dtype, (int)b->value->dtype);

	enum tensor_data_type resulting_data_type = a->value->dtype;
	size_t resulting_ndims = 0;
	size_t resulting_dims[MAX_DIMS] = {0};

	enum tensor_status s = compute_broadcast_tensor_shape(a->value, b->value, &resulting_ndims, resulting_dims);
	if (s != TENSOR_OK) {
		return NULL;
	}

	struct tensor *values = tensor_init(resulting_data_type, resulting_ndims, resulting_dims);
	if (values == NULL) {
		return NULL;
	}

	s = tensor_mul(a->value, b->value, values);
	if (s != TENSOR_OK) {
		tensor_free(values);
		return NULL;
	}

	struct tensor *grads = NULL;
	bool requires_grad = a->requires_grad || b->requires_grad;
	if (requires_grad == true) {
		grads = tensor_init_zero(resulting_data_type, resulting_ndims, resulting_dims);
		if (grads == NULL) {
			tensor_free(values);
			return NULL;
		}
	}

	struct node *n = node_init();
	if (n == NULL) {
		tensor_free(grads);
		tensor_free(values);
		return NULL;
	}

	if (tape_add_node(t, n) != TENSOR_OK) {
		tensor_free(grads);
		tensor_free(values);
		free(n);
		return NULL;
	}

	n->requires_grad = requires_grad;
	n->value = values;
	n->gradient = grads;
	n->parents[0] = a;
	n->parents[1] = b;
	n->input_count = 2;
	n->op = NODE_OP_MUL;
	n->saved = NULL;
	return n;
}

struct node *node_op_relu(struct tape *t, struct node *x) {
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ARGUMENT, "tape argument is set to NULL");
	CHECK_OR_RETURN_NULL(x != NULL, TENSOR_ERR_ARGUMENT, "input node 'x' is set to NULL");
	CHECK_OR_RETURN_NULL(x->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of node 'x' is set to NULL");

	struct tensor *values = tensor_init(x->value->dtype, x->value->ndims, x->value->dims);
	if (values == NULL) {
		return NULL;
	}

	enum tensor_status s = tensor_relu(x->value, values);
	if (s != TENSOR_OK) {
		tensor_free(values);
		return NULL;
	}

	struct tensor *grads = NULL;
	bool requires_grad = x->requires_grad;
	if (requires_grad == true) {
		grads = tensor_init_zero(x->value->dtype, x->value->ndims, x->value->dims);
		if (grads == NULL) {
			tensor_free(values);
			return NULL;
		}
	}

	struct node *n = node_init();
	if (n == NULL) {
		tensor_free(grads);
		tensor_free(values);
		return NULL;
	}

	if (tape_add_node(t, n) != TENSOR_OK) {
		tensor_free(grads);
		tensor_free(values);
		free(n);
		return NULL;
	}

	n->requires_grad = requires_grad;
	n->value = values;
	n->gradient = grads;
	n->parents[0] = x;
	n->input_count = 1;
	n->op = NODE_OP_RELU;
	n->saved = NULL;
	return n;
}

struct node *node_op_tanh(struct tape *t, struct node *x) {
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ARGUMENT, "tape argument is set to NULL");
	CHECK_OR_RETURN_NULL(x != NULL, TENSOR_ERR_ARGUMENT, "input node 'x' is set to NULL");
	CHECK_OR_RETURN_NULL(x->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of node 'x' is set to NULL");

	struct tensor *values = tensor_init(x->value->dtype, x->value->ndims, x->value->dims);
	if (values == NULL) {
		return NULL;
	}

	enum tensor_status s = tensor_tanh(x->value, values);
	if (s != TENSOR_OK) {
		tensor_free(values);
		return NULL;
	}

	struct tensor *grads = NULL;
	bool requires_grad = x->requires_grad;
	if (requires_grad == true) {
		grads = tensor_init_zero(x->value->dtype, x->value->ndims, x->value->dims);
		if (grads == NULL) {
			tensor_free(values);
			return NULL;
		}
	}

	struct node *n = node_init();
	if (n == NULL) {
		tensor_free(grads);
		tensor_free(values);
		return NULL;
	}

	if (tape_add_node(t, n) != TENSOR_OK) {
		tensor_free(grads);
		tensor_free(values);
		free(n);
		return NULL;
	}

	n->requires_grad = requires_grad;
	n->value = values;
	n->gradient = grads;
	n->parents[0] = x;
	n->input_count = 1;
	n->op = NODE_OP_TANH;
	n->saved = NULL;
	return n;
}

struct node *node_op_sigmoid(struct tape *t, struct node *x) {
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ARGUMENT, "tape argument is set to NULL");
	CHECK_OR_RETURN_NULL(x != NULL, TENSOR_ERR_ARGUMENT, "input node 'x' is set to NULL");
	CHECK_OR_RETURN_NULL(x->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of node 'x' is set to NULL");

	struct tensor *values = tensor_init(x->value->dtype, x->value->ndims, x->value->dims);
	if (values == NULL) {
		return NULL;
	}

	enum tensor_status s = tensor_sigmoid(x->value, values);
	if (s != TENSOR_OK) {
		tensor_free(values);
		return NULL;
	}

	struct tensor *grads = NULL;
	bool requires_grad = x->requires_grad;
	if (requires_grad == true) {
		grads = tensor_init_zero(x->value->dtype, x->value->ndims, x->value->dims);
		if (grads == NULL) {
			tensor_free(values);
			return NULL;
		}
	}

	struct node *n = node_init();
	if (n == NULL) {
		tensor_free(grads);
		tensor_free(values);
		return NULL;
	}

	if (tape_add_node(t, n) != TENSOR_OK) {
		tensor_free(grads);
		tensor_free(values);
		free(n);
		return NULL;
	}

	n->requires_grad = requires_grad;
	n->value = values;
	n->gradient = grads;
	n->parents[0] = x;
	n->input_count = 1;
	n->op = NODE_OP_SIGMOID;
	n->saved = NULL;
	return n;
}

struct node *node_op_softmax(struct tape *t, struct node *x, size_t axis) {
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ARGUMENT, "tape argument is set to NULL");
	CHECK_OR_RETURN_NULL(x != NULL, TENSOR_ERR_ARGUMENT, "input node 'x' is set to NULL");
	CHECK_OR_RETURN_NULL(x->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of node 'x' is set to NULL");
	CHECK_OR_RETURN_NULL(x->value->ndims > axis, TENSOR_ERR_ARGUMENT, "axis mentioned must be equal to or less than %zu of the input node 'x'", x->value->ndims - 1);

	struct tensor *values = tensor_init(x->value->dtype, x->value->ndims, x->value->dims);
	if (values == NULL) {
		return NULL;
	}

	enum tensor_status s = tensor_softmax(x->value, axis, values);
	if (s != TENSOR_OK) {
		tensor_free(values);
		return NULL;
	}

	struct tensor *grads = NULL;
	bool requires_grad = x->requires_grad;
	if (requires_grad == true) {
		grads = tensor_init_zero(x->value->dtype, x->value->ndims, x->value->dims);
		if (grads == NULL) {
			tensor_free(values);
			return NULL;
		}
	}

	struct node *n = node_init();
	if (n == NULL) {
		tensor_free(grads);
		tensor_free(values);
		return NULL;
	}

	if (tape_add_node(t, n) != TENSOR_OK) {
		tensor_free(grads);
		tensor_free(values);
		free(n);
		return NULL;
	}

	n->requires_grad = requires_grad;
	n->value = values;
	n->gradient = grads;
	n->parents[0] = x;
	n->input_count = 1;
	n->op = NODE_OP_SOFTMAX;
	n->node_op_settings.softmax.axis = axis;
	n->saved = NULL;
	return n;
}

struct node *node_op_sum_all(struct tape *t, struct node *x) {
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ARGUMENT, "tape argument is set to NULL");
	CHECK_OR_RETURN_NULL(x != NULL, TENSOR_ERR_ARGUMENT, "input node 'x' is set to NULL");
	CHECK_OR_RETURN_NULL(x->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of node 'x' is set to NULL");

	struct tensor *values = tensor_init(x->value->dtype, 2, (size_t[2]){1, 1});
	if (values == NULL) {
		return NULL;
	}

	enum tensor_status s = tensor_sum_all(x->value, values);
	if (s != TENSOR_OK) {
		tensor_free(values);
		return NULL;
	}

	struct tensor *grads = NULL;
	bool requires_grad = x->requires_grad;
	if (requires_grad == true) {
		grads = tensor_init_zero(x->value->dtype, 2, (size_t[2]){1, 1});
		if (grads == NULL) {
			tensor_free(values);
			return NULL;
		}
	}

	struct node *n = node_init();
	if (n == NULL) {
		tensor_free(grads);
		tensor_free(values);
		return NULL;
	}

	if (tape_add_node(t, n) != TENSOR_OK) {
		tensor_free(grads);
		tensor_free(values);
		free(n);
		return NULL;
	}

	n->requires_grad = requires_grad;
	n->value = values;
	n->gradient = grads;
	n->parents[0] = x;
	n->input_count = 1;
	n->op = NODE_OP_SUM_ALL;
	n->saved = NULL;
	return n;
}

struct node *node_op_scale(struct tape *t, struct node *x, double scale) {
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ARGUMENT, "tape argument is set to NULL");
	CHECK_OR_RETURN_NULL(x != NULL, TENSOR_ERR_ARGUMENT, "input node 'x' is set to NULL");
	CHECK_OR_RETURN_NULL(x->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of node 'x' is set to NULL");

	struct tensor *values = tensor_init(x->value->dtype, x->value->ndims, x->value->dims);
	if (values == NULL) {
		return NULL;
	}
	enum tensor_status s = TENSOR_OK;

	switch (x->value->dtype) {
	case DATA_TYPE_FLOAT32: {
		s = tensor_scalar_op_f32(x->value, values, (float)scale, TENSOR_BINARY_OP_MUL);
	}; break;
	case DATA_TYPE_INT64: {
		if (scale != trunc(scale)) {
			tensor_free(values);
			SET_ERROR_AND_RETURN_VALUE(TENSOR_ERR_ARGUMENT, NULL, "operation truncates the decimal portion of the scalar given, given: %lf, truncates to: %lf", scale, trunc(scale));
		}
		s = tensor_scalar_op_i64(x->value, values, (int64_t)scale, TENSOR_BINARY_OP_MUL);
	}; break;
	default: {
		tensor_free(values);
		SET_ERROR_AND_RETURN_VALUE(TENSOR_ERR_DTYPE, NULL, "unkown datatype, got %d", (int)x->value->dtype);
	}; break;
	}

	if (s != TENSOR_OK) {
		tensor_free(values);
		return NULL;
	}

	struct tensor *grads = NULL;
	bool requires_grad = x->requires_grad;
	if (requires_grad == true) {
		grads = tensor_init_zero(x->value->dtype, x->value->ndims, x->value->dims);
		if (grads == NULL) {
			tensor_free(values);
			return NULL;
		}
	}

	struct node *n = node_init();
	if (n == NULL) {
		tensor_free(grads);
		tensor_free(values);
		return NULL;
	}

	if (tape_add_node(t, n) != TENSOR_OK) {
		tensor_free(grads);
		tensor_free(values);
		free(n);
		return NULL;
	}

	n->requires_grad = requires_grad;
	n->value = values;
	n->gradient = grads;
	n->parents[0] = x;
	n->input_count = 1;
	n->op = NODE_OP_SCALE;
	n->node_op_settings.scale.factor = scale;
	n->saved = NULL;
	return n;
}

struct node *node_op_mse(struct tape *t, struct node *y_hat, struct node *y) {
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ARGUMENT, "tape argument is set to NULL");
	CHECK_OR_RETURN_NULL(y_hat != NULL, TENSOR_ERR_ARGUMENT, "input node with prediction values is set to NULL");
	CHECK_OR_RETURN_NULL(y_hat->value != NULL, TENSOR_ERR_ARGUMENT, "input node with prediction values tensor is set to NULL");
	CHECK_OR_RETURN_NULL(y != NULL, TENSOR_ERR_ARGUMENT, "input node with target values is set to NULL");
	CHECK_OR_RETURN_NULL(y->value != NULL, TENSOR_ERR_ARGUMENT, "input node with target values tensor is set to NULL");

	size_t loss_ndims = 2;
	size_t loss_dims[MAX_DIMS] = {
		1,
		1,
	};

	// loss = [1, 1]
	struct tensor *loss = tensor_init(y_hat->value->dtype, loss_ndims, loss_dims);
	if (loss == NULL) {
		return NULL;
	}

	enum tensor_status s = tensor_mse(y_hat->value, y->value, loss);
	if (s != TENSOR_OK) {
		tensor_free(loss);
		return NULL;
	}

	struct tensor *grads = NULL;
	bool requires_grad = y_hat->requires_grad;
	if (requires_grad == true) {
		grads = tensor_init_zero(y_hat->value->dtype, loss_ndims, loss_dims);
		if (grads == NULL) {
			tensor_free(loss);
			return NULL;
		}
	}

	struct node *n = node_init();
	if (n == NULL) {
		tensor_free(grads);
		tensor_free(loss);
		return NULL;
	}

	if (tape_add_node(t, n) != TENSOR_OK) {
		tensor_free(grads);
		tensor_free(loss);
		free(n);
		return NULL;
	}

	n->requires_grad = requires_grad;
	n->value = loss;
	n->gradient = grads;
	n->parents[0] = y_hat;
	n->parents[1] = y;
	n->input_count = 2;
	n->op = NODE_OP_MSE;
	n->saved = NULL;
	return n;
}

struct node *node_op_softmax_cross_entropy_hard_labels(struct tape *t, struct node *logits, struct node *labels) {
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ARGUMENT, "tape argument is set to NULL");
	CHECK_OR_RETURN_NULL(logits != NULL, TENSOR_ERR_ARGUMENT, "input node with logits is set to NULL");
	CHECK_OR_RETURN_NULL(logits->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of logit  node is set to NULL");
	CHECK_OR_RETURN_NULL(labels != NULL, TENSOR_ERR_ARGUMENT, "input tensor with labels is set to NULL");
	CHECK_OR_RETURN_NULL(labels->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of labels node is set to NULL");

	size_t loss_ndims = 2;
	size_t loss_dims[MAX_DIMS] = {
		1,
		1,
	};

	// loss = [1, 1]
	struct tensor *loss = tensor_init(logits->value->dtype, loss_ndims, loss_dims);
	if (loss == NULL) {
		return NULL;
	}

	// probabilities saved dims same as logit dims
	struct tensor *probabilities_saved = tensor_init(logits->value->dtype, logits->value->ndims, logits->value->dims);
	if (probabilities_saved == NULL) {
		tensor_free(loss);
		return NULL;
	}

	enum tensor_status s = tensor_softmax_cross_entropy_hard_labels(logits->value, labels->value, loss, probabilities_saved);
	if (s != TENSOR_OK) {
		tensor_free(loss);
		tensor_free(probabilities_saved);
		return NULL;
	}

	struct tensor *grads = NULL;
	bool requires_grad = logits->requires_grad;
	if (requires_grad == true) {
		grads = tensor_init_zero(logits->value->dtype, loss_ndims, loss_dims);
		if (grads == NULL) {
			tensor_free(loss);
			tensor_free(probabilities_saved);
			return NULL;
		}
	}

	struct node *n = node_init();
	if (n == NULL) {
		tensor_free(grads);
		tensor_free(probabilities_saved);
		tensor_free(loss);
		return NULL;
	}

	if (tape_add_node(t, n) != TENSOR_OK) {
		tensor_free(grads);
		tensor_free(probabilities_saved);
		tensor_free(loss);
		free(n);
		return NULL;
	}

	n->requires_grad = requires_grad;
	n->value = loss;
	n->gradient = grads;
	n->parents[0] = logits;
	n->parents[1] = labels;
	n->input_count = 2;
	n->op = NODE_OP_SOFTMAX_CE_HARD_LABELS;
	n->saved = probabilities_saved;
	return n;
}

struct node *node_op_softmax_cross_entropy_soft_labels(struct tape *t, struct node *logits, struct node *targets) {
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ARGUMENT, "tape argument is set to NULL");
	CHECK_OR_RETURN_NULL(logits != NULL, TENSOR_ERR_ARGUMENT, "input node with logits is set to NULL");
	CHECK_OR_RETURN_NULL(logits->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of logit  node is set to NULL");
	CHECK_OR_RETURN_NULL(targets != NULL, TENSOR_ERR_ARGUMENT, "input node with targets is set to NULL");
	CHECK_OR_RETURN_NULL(targets->value != NULL, TENSOR_ERR_ARGUMENT, "values tensor of targets node is set to NULL");

	size_t loss_ndims = 2;
	size_t loss_dims[MAX_DIMS] = {
		1,
		1,
	};

	// loss = [1, 1]
	struct tensor *loss = tensor_init(logits->value->dtype, loss_ndims, loss_dims);
	if (loss == NULL) {
		return NULL;
	}

	// probabilities saved dims same as logit dims
	struct tensor *probabilities_saved = tensor_init(logits->value->dtype, logits->value->ndims, logits->value->dims);
	if (probabilities_saved == NULL) {
		tensor_free(loss);
		return NULL;
	}

	enum tensor_status s = tensor_softmax_cross_entropy_soft_labels(logits->value, targets->value, loss, probabilities_saved);
	if (s != TENSOR_OK) {
		tensor_free(loss);
		tensor_free(probabilities_saved);
		return NULL;
	}

	struct tensor *grads = NULL;
	bool requires_grad = logits->requires_grad;
	if (requires_grad == true) {
		grads = tensor_init_zero(logits->value->dtype, loss_ndims, loss_dims);
		if (grads == NULL) {
			tensor_free(loss);
			tensor_free(probabilities_saved);
			return NULL;
		}
	}

	struct node *n = node_init();
	if (n == NULL) {
		tensor_free(grads);
		tensor_free(probabilities_saved);
		tensor_free(loss);
		return NULL;
	}

	if (tape_add_node(t, n) != TENSOR_OK) {
		tensor_free(grads);
		tensor_free(probabilities_saved);
		tensor_free(loss);
		free(n);
		return NULL;
	}

	n->requires_grad = requires_grad;
	n->value = loss;
	n->gradient = grads;
	n->parents[0] = logits;
	n->parents[1] = targets;
	n->input_count = 2;
	n->op = NODE_OP_SOFTMAX_CE_SOFT_LABELS;
	n->saved = probabilities_saved;
	return n;
}

/* sets loss grad = 1, walks the tape in reverse */
enum tensor_status tape_backward(struct tape *t, struct node *loss) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "tape argument is set to NULL");
	CHECK_OR_RETURN_STATUS(t->list != NULL, TENSOR_ERR_ARGUMENT, "list of nodes in the tape is set to NULL");
	CHECK_OR_RETURN_STATUS(loss != NULL, TENSOR_ERR_ARGUMENT, "node with the loss values is set to NULL");
	CHECK_OR_RETURN_STATUS(loss->value != NULL, TENSOR_ERR_ARGUMENT, "value of the loss node values is set to NULL");

	if (loss->requires_grad == false) {
		// if the loss doesn't require grads then it's parents don't either so no point of running the loop
		// check how the allocate gradients per node op is decided, only allocate gradients for a node if it's
		// parents require gradients.
		return TENSOR_OK;
	} else {
		// otherwise the loss is the last node of the chain of operations and it has no children
		// so on gradient of the output, when by the laws of calculus and differentiating by itself results in one
		// this happens because our loss functions currently use mean reduction resulting in a single value for the loss
		INTERNAL_ASSERT(loss->gradient != NULL, "a node that requires grad has no gradient tensor");
		enum tensor_status s = tensor_fill_one_in_place(loss->gradient);
		if (s != TENSOR_OK) {
			return s;
		}
	}

	enum tensor_status s = TENSOR_OK;
	for (size_t i = t->length; i-- > 0;) {
		if (t->list[i]->requires_grad == false) {
			continue;
		}
		struct node *n = t->list[i];
		switch (t->list[i]->op) {
		case NODE_OP_ADD: {
			if (n->parents[0]->requires_grad) {
				s = tensor_sum_over_broadcast_axes_add_to(n->gradient, n->parents[0]->gradient);
				if (s != TENSOR_OK) {
					return s;
				}
			}
			if (n->parents[1]->requires_grad) {
				s = tensor_sum_over_broadcast_axes_add_to(n->gradient, n->parents[1]->gradient);
				if (s != TENSOR_OK) {
					return s;
				}
			}
		}; break;
		case NODE_OP_SUB: {
			if (n->parents[0]->requires_grad) {
				s = tensor_sum_over_broadcast_axes_add_to(n->gradient, n->parents[0]->gradient);
				if (s != TENSOR_OK) {
					return s;
				}
			}
			if (n->parents[1]->requires_grad) {
				s = tensor_sum_over_broadcast_axes_scale_add_to(n->gradient, -1.0, n->parents[1]->gradient);
				if (s != TENSOR_OK) {
					return s;
				}
			}
		}; break;
		case NODE_OP_MUL: {
			if (n->parents[0]->requires_grad) {
				s = tensor_mul_add_to(n->gradient, n->parents[1]->value, n->parents[0]->gradient);
				if (s != TENSOR_OK) {
					return s;
				}
			}
			if (n->parents[1]->requires_grad) {
				s = tensor_mul_add_to(n->gradient, n->parents[0]->value, n->parents[1]->gradient);
				if (s != TENSOR_OK) {
					return s;
				}
			}
		}; break;
		case NODE_OP_SCALE: {
			for (size_t j = 0; j < t->list[i]->input_count; j++) {
				if (n->parents[j]->requires_grad) {
					s = tensor_sum_over_broadcast_axes_scale_add_to(n->gradient, n->node_op_settings.scale.factor, n->parents[j]->gradient);
					if (s != TENSOR_OK) {
						return s;
					}
				}
			}
		}; break;
		case NODE_OP_RELU: {
			for (size_t j = 0; j < t->list[i]->input_count; j++) {
				if (n->parents[j]->requires_grad) {
					s = tensor_relu_backward_add_to(n->parents[j]->value, n->gradient, n->parents[j]->gradient);
					if (s != TENSOR_OK) {
						return s;
					}
				}
			}
		}; break;
		case NODE_OP_TANH: {
			for (size_t j = 0; j < t->list[i]->input_count; j++) {
				if (n->parents[j]->requires_grad) {
					s = tensor_tanh_backward_add_to(n->value, n->gradient, n->parents[j]->gradient);
					if (s != TENSOR_OK) {
						return s;
					}
				}
			}
		}; break;
		case NODE_OP_SIGMOID: {
			for (size_t j = 0; j < t->list[i]->input_count; j++) {
				if (n->parents[j]->requires_grad) {
					s = tensor_sigmoid_backward_add_to(n->value, n->gradient, n->parents[j]->gradient);
					if (s != TENSOR_OK) {
						return s;
					}
				}
			}
		}; break;
		case NODE_OP_SOFTMAX: {
			for (size_t j = 0; j < t->list[i]->input_count; j++) {
				if (n->parents[j]->requires_grad) {
					s = tensor_softmax_backward_add_to(n->value, n->node_op_settings.softmax.axis, n->gradient, n->parents[j]->gradient);
					if (s != TENSOR_OK) {
						return s;
					}
				}
			}
		}; break;
		case NODE_OP_SUM_ALL: {
			float gradient_of_output = 0.0f;
			s = tensor_item_f32(n->gradient, &gradient_of_output);
			if (s != TENSOR_OK) {
				return s;
			}
			for (size_t j = 0; j < t->list[i]->input_count; j++) {
				if (n->parents[j]->requires_grad) {
					s = tensor_scalar_op_f32(n->parents[j]->gradient, n->parents[j]->gradient, gradient_of_output, TENSOR_BINARY_OP_ADD);
					if (s != TENSOR_OK) {
						return s;
					}
				}
			}
		}; break;
		case NODE_OP_MSE: {
			if (n->parents[0]->requires_grad) {
				s = tensor_mse_backward_add_to(n->parents[0]->value, n->parents[1]->value, n->gradient, n->parents[0]->gradient);
				if (s != TENSOR_OK) {
					return s;
				}
			}
		}; break;
		case NODE_OP_MATMUL: {
			struct node *a = n->parents[0];
			struct node *b = n->parents[1];
			if (a->requires_grad == true) {
				struct tensor *b_transposed = tensor_transpose(b->value);
				if (b_transposed == NULL) {
					return tensor_last_error()->status;
				}
				s = tensor_matmul_add_to(n->gradient, b_transposed, a->gradient); /* dA += dC @ BT */
				if (s != TENSOR_OK) {
					tensor_free(b_transposed);
					return s;
				}
				tensor_free(b_transposed);
			}
			if (b->requires_grad == true) {
				struct tensor *a_transposed = tensor_transpose(a->value);
				if (a_transposed == NULL) {
					return tensor_last_error()->status;
				}
				s = tensor_matmul_add_to(a_transposed, n->gradient, b->gradient); /* dB += AT @ dC */
				if (s != TENSOR_OK) {
					tensor_free(a_transposed);
					return s;
				}
				tensor_free(a_transposed);
			}
			break;
		}
		case NODE_OP_SOFTMAX_CE_HARD_LABELS: {
			if (n->parents[0]->requires_grad) {
				s = tensor_softmax_cross_entropy_hard_labels_backward_add_to(n->saved, n->parents[1]->value, n->gradient, n->parents[0]->gradient);
				if (s != TENSOR_OK) {
					return s;
				}
			}
		}; break;
		case NODE_OP_SOFTMAX_CE_SOFT_LABELS: {
			if (n->parents[0]->requires_grad) {
				s = tensor_softmax_cross_entropy_soft_labels_backward_add_to(n->saved, n->parents[1]->value, n->gradient, n->parents[0]->gradient);
				if (s != TENSOR_OK) {
					return s;
				}
			}
		}; break;
		case NODE_OP_LEAF: {
		}; break;
		default: {
			SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_NOT_IMPLEMENTED, "no backward rule for op %d", (int)n->op);
		}
		}
	}
	return s;
}

enum tensor_status node_zero_grad(struct node *param) {
	CHECK_OR_RETURN_STATUS(param != NULL, TENSOR_ERR_ARGUMENT, "node with the parameter values is set to NULL");
	CHECK_OR_RETURN_STATUS(param->value != NULL, TENSOR_ERR_ARGUMENT, "parameter node value is set to NULL");
	if (param->requires_grad == false) {
		return TENSOR_OK;
	}
	INTERNAL_ASSERT(param->gradient != NULL, "parameter node requires gradients yet the gradients field is set to NULL");

	return tensor_fill_zero_in_place(param->gradient);
}

/* value -= learning_rate × grad */
enum tensor_status node_sgd_step(struct node *param, double learning_rate) {
	CHECK_OR_RETURN_STATUS(param != NULL, TENSOR_ERR_ARGUMENT, "node with the parameter values is set to NULL");
	CHECK_OR_RETURN_STATUS(learning_rate > 0 && isfinite(learning_rate), TENSOR_ERR_ARGUMENT, "learning rate must be positive and finite");
	if (param->requires_grad == false) {
		return TENSOR_OK;
	}
	INTERNAL_ASSERT(param->gradient != NULL, "parameter node requires gradients yet the gradients field is set to NULL");

	return tensor_sgd_update(param->gradient, learning_rate, param->value);
}

#ifdef TENSOR_CORE_TEST

#include "test.h"
#include <string.h>

static void test_tape_init_checks(void) {
	test_silence_errors();

	struct tape *t = tape_init(0);
	ASSERT_TRUE(t == NULL);
	ASSERT_STATUS(tensor_last_error()->status, TENSOR_ERR_ARGUMENT);

	struct tape *t1 = tape_init(10);
	REQUIRE_NOT_NULL(t1);
	tape_free(t1);
	test_restore_errors();
}

static void test_tape_growth(void) {
	test_silence_errors();
	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);
	ASSERT_EQ_SIZE_T(t->length, 0);
	ASSERT_EQ_SIZE_T(t->capacity, 1);

	enum tensor_status s;

	for (size_t i = 1; i <= 100; i++) {
		s = tape_add_node(t, node_init());
		ASSERT_STATUS(s, TENSOR_OK);
		ASSERT_EQ_SIZE_T(t->length, i);
	}
	ASSERT_EQ_SIZE_T(t->length, 100);
	ASSERT_TRUE(t->capacity > 100);

	tape_reset(t);

	ASSERT_EQ_SIZE_T(t->length, 0);
	ASSERT_TRUE(t->capacity > 100);

	tape_free(t);
	test_restore_errors();
}

static void test_tape_reset_and_reuse(void) {
	test_silence_errors();
	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);
	ASSERT_EQ_SIZE_T(t->length, 0);
	ASSERT_EQ_SIZE_T(t->capacity, 1);

	enum tensor_status s;

	for (size_t i = 1; i <= 100; i++) {
		s = tape_add_node(t, node_init());
		ASSERT_STATUS(s, TENSOR_OK);
		ASSERT_EQ_SIZE_T(t->length, i);
	}
	ASSERT_EQ_SIZE_T(t->length, 100);
	ASSERT_TRUE(t->capacity > 100);

	tape_reset(t);

	ASSERT_EQ_SIZE_T(t->length, 0);
	ASSERT_TRUE(t->capacity > 100);

	for (size_t i = 1; i <= 100; i++) {
		s = tape_add_node(t, node_init());
		ASSERT_STATUS(s, TENSOR_OK);
		ASSERT_EQ_SIZE_T(t->length, i);
	}

	tape_reset(t);

	ASSERT_EQ_SIZE_T(t->length, 0);
	ASSERT_TRUE(t->capacity > 100);

	// reuse
	for (size_t i = 0; i < 3; i++) {
		struct tensor *input = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1, 2, 3});
		REQUIRE_NOT_NULL(input);
		struct node *n = node_init_input(t, input);
		REQUIRE_NOT_NULL(n);
		struct node *sum = node_op_sum_all(t, n);
		REQUIRE_NOT_NULL(sum);
		ASSERT_TENSOR(node_values(sum), 2, ((size_t[2]){1, 1}), ((float[1]){6.0f}), 0.0000f);
		ASSERT_EQ_SIZE_T(t->length, 2);
		tape_reset(t);
		ASSERT_EQ_SIZE_T(t->length, 0);
	}
	tape_free(t);
	test_restore_errors();
}

static void test_tape_mechanics_on_null(void) {
	test_silence_errors();
	tape_free(NULL);
	REQUIRE_NO_FAILURES();
	tape_reset(NULL);
	REQUIRE_NO_FAILURES();
	struct node *n = node_init();
	REQUIRE_NOT_NULL(n);
	enum tensor_status s = tape_add_node(NULL, n);
	ASSERT_STATUS(s, TENSOR_ERR_ARGUMENT);
	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);
	s = tape_add_node(t, NULL);
	ASSERT_STATUS(s, TENSOR_ERR_ARGUMENT);

	node_free(n);
	tape_free(t);
	test_restore_errors();
}

static void test_tape_forward_fn_broadcasted_add(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){2, 3}, 6, (float[6]){1, 2, 3, 4, 5, 6});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_input(t, a);
	REQUIRE_NOT_NULL(n_a);

	struct tensor *b = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){10, 20, 30});
	REQUIRE_NOT_NULL(b);
	struct node *n_b = node_init_input(t, b);
	REQUIRE_NOT_NULL(n_b);

	struct node *sum = node_op_add(t, n_a, n_b);
	REQUIRE_NOT_NULL(sum);

	ASSERT_TENSOR(node_values(sum), 2, ((size_t[2]){2, 3}), ((float[6]){11, 22, 33, 14, 25, 36}), 0.0000f);

	tape_free(t);
	test_restore_errors();
}

static void test_tape_forward_fn_broadcasted_sub(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){2, 3}, 6, (float[6]){1, 2, 3, 4, 5, 6});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_input(t, a);
	REQUIRE_NOT_NULL(n_a);

	struct tensor *b = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){10, 20, 30});
	REQUIRE_NOT_NULL(b);
	struct node *n_b = node_init_input(t, b);
	REQUIRE_NOT_NULL(n_b);

	struct node *sub = node_op_sub(t, n_a, n_b);
	REQUIRE_NOT_NULL(sub);

	ASSERT_TENSOR(node_values(sub), 2, ((size_t[2]){2, 3}), ((float[6]){-9, -18, -27, -6, -15, -24}), 0.0000f);

	tape_free(t);
	test_restore_errors();
}

static void test_tape_forward_fn_broadcasted_mul(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){2, 3}, 6, (float[6]){1, 2, 3, 4, 5, 6});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_input(t, a);
	REQUIRE_NOT_NULL(n_a);

	struct tensor *b = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){10, 20, 30});
	REQUIRE_NOT_NULL(b);
	struct node *n_b = node_init_input(t, b);
	REQUIRE_NOT_NULL(n_b);

	struct node *mul = node_op_mul(t, n_a, n_b);
	REQUIRE_NOT_NULL(mul);

	ASSERT_TENSOR(node_values(mul), 2, ((size_t[2]){2, 3}), ((float[6]){10, 40, 90, 40, 100, 180}), 0.0000f);

	tape_free(t);
	test_restore_errors();
}

static void test_tape_forward_fn_matmul(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){2, 3}, 6, (float[6]){1, 2, 3, 4, 5, 6});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_input(t, a);
	REQUIRE_NOT_NULL(n_a);

	struct tensor *b = tensor_init_from_f32_array(2, (size_t[3]){3, 2}, 6, (float[6]){1, 2, 3, 4, 5, 6});
	REQUIRE_NOT_NULL(b);
	struct node *n_b = node_init_input(t, b);
	REQUIRE_NOT_NULL(n_b);

	struct node *mm = node_op_matmul(t, n_a, n_b);
	REQUIRE_NOT_NULL(mm);

	ASSERT_TENSOR(node_values(mm), 2, ((size_t[2]){2, 2}), ((float[4]){22, 28, 49, 64}), 0.0000f);

	tape_free(t);
	test_restore_errors();
}

static void test_tape_forward_fn_relu(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){-1, 0, 1});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_input(t, a);
	REQUIRE_NOT_NULL(n_a);

	struct node *relu = node_op_relu(t, n_a);
	REQUIRE_NOT_NULL(relu);

	ASSERT_TENSOR(node_values(relu), 2, ((size_t[2]){1, 3}), ((float[3]){0, 0, 1}), 0.0000f);

	tape_free(t);
	test_restore_errors();
}

static void test_tape_forward_fn_tanh(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){-1, 0, 1});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_input(t, a);
	REQUIRE_NOT_NULL(n_a);

	struct node *tanh = node_op_tanh(t, n_a);
	REQUIRE_NOT_NULL(tanh);

	ASSERT_TENSOR(node_values(tanh), 2, ((size_t[2]){1, 3}), ((float[3]){-0.7616, 0, 0.7616}), 0.001f);

	tape_free(t);
	test_restore_errors();
}

static void test_tape_forward_fn_sigmoid(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){-1, 0, 1});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_input(t, a);
	REQUIRE_NOT_NULL(n_a);

	struct node *sigmoid = node_op_sigmoid(t, n_a);
	REQUIRE_NOT_NULL(sigmoid);

	ASSERT_TENSOR(node_values(sigmoid), 2, ((size_t[2]){1, 3}), ((float[3]){0.2689, 0.5, 0.7311}), 0.001f);

	tape_free(t);
	test_restore_errors();
}

static void test_tape_forward_fn_softmax(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){2, 3}, 6, (float[6]){1, 2, 3, -1000, -1000, -1000});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_input(t, a);
	REQUIRE_NOT_NULL(n_a);

	struct node *softmax = node_op_softmax(t, n_a, 1);
	REQUIRE_NOT_NULL(softmax);

	ASSERT_TENSOR(node_values(softmax), 2, ((size_t[2]){2, 3}), ((float[6]){0.0900, 0.2447, 0.6652, 0.3333, 0.3333, 0.3333}), 0.001f);

	tape_free(t);
	test_restore_errors();
}

static void test_tape_forward_fn_sum_all(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){2, 3}, 6, (float[6]){1, 2, 3, 4, 5, 6});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_input(t, a);
	REQUIRE_NOT_NULL(n_a);

	struct node *sum_all = node_op_sum_all(t, n_a);
	REQUIRE_NOT_NULL(sum_all);

	ASSERT_TENSOR(node_values(sum_all), 2, ((size_t[2]){1, 1}), ((float[1]){21}), 0.000f);

	tape_free(t);
	test_restore_errors();
}

static void test_tape_forward_fn_scale_2(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){2, 3}, 6, (float[6]){1, 2, 3, 4, 5, 6});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_input(t, a);
	REQUIRE_NOT_NULL(n_a);

	struct node *scale_n_2 = node_op_scale(t, n_a, -2);
	REQUIRE_NOT_NULL(scale_n_2);

	ASSERT_TENSOR(node_values(scale_n_2), 2, ((size_t[2]){2, 3}), ((float[6]){-2, -4, -6, -8, -10, -12}), 0.000f);

	tape_free(t);
	test_restore_errors();
}

static void test_tape_forward_fn_mse(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *y_hat = tensor_init_from_f32_array(2, (size_t[2]){1, 2}, 2, (float[2]){1, 2});
	REQUIRE_NOT_NULL(y_hat);
	struct node *n_y_hat = node_init_input(t, y_hat);
	REQUIRE_NOT_NULL(n_y_hat);

	struct tensor *y = tensor_init_from_f32_array(2, (size_t[2]){1, 2}, 2, (float[2]){0, 0});
	REQUIRE_NOT_NULL(y);
	struct node *n_y = node_init_input(t, y);
	REQUIRE_NOT_NULL(n_y);

	struct node *mse = node_op_mse(t, n_y_hat, n_y);
	REQUIRE_NOT_NULL(mse);

	ASSERT_TENSOR(node_values(mse), 2, ((size_t[2]){1, 1}), ((float[1]){2.5}), 0.000f);

	tape_free(t);
	test_restore_errors();
}

static void test_tape_forward_fn_cross_entropy(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *logits = tensor_init_from_f32_array(2, (size_t[2]){1, 2}, 2, (float[2]){0, 0});
	REQUIRE_NOT_NULL(logits);
	struct node *n_logits = node_init_input(t, logits);
	REQUIRE_NOT_NULL(n_logits);

	struct tensor *labels = tensor_init_from_i64_array(2, (size_t[2]){1, 1}, 1, (int64_t[1]){0});
	REQUIRE_NOT_NULL(labels);
	struct node *n_labels = node_init_input(t, labels);
	REQUIRE_NOT_NULL(n_labels);

	struct node *entropy = node_op_softmax_cross_entropy_hard_labels(t, n_logits, n_labels);
	REQUIRE_NOT_NULL(entropy);

	ASSERT_TENSOR(node_values(entropy), 2, ((size_t[2]){1, 1}), ((float[1]){0.6931}), 0.01f);

	tape_free(t);
	test_restore_errors();
}

static void test_tape_backward_fn_broadcasted_add(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){2, 3}, 6, (float[6]){1, 2, 3, 4, 5, 6});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_param(a);
	REQUIRE_NOT_NULL(n_a);

	struct tensor *b = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1, 2, 3});
	REQUIRE_NOT_NULL(b);
	struct node *n_b = node_init_param(b);
	REQUIRE_NOT_NULL(n_b);

	struct node *sum = node_op_add(t, n_a, n_b);
	REQUIRE_NOT_NULL(sum);

	struct node *loss = node_op_sum_all(t, sum);
	REQUIRE_NOT_NULL(loss);

	tape_backward(t, loss);

	ASSERT_TENSOR(node_gradients(n_a), 2, ((size_t[2]){2, 3}), ((float[6]){1, 1, 1, 1, 1, 1}), 0.0000f);
	ASSERT_TENSOR(node_gradients(n_b), 2, ((size_t[2]){1, 3}), ((float[3]){2, 2, 2}), 0.0000f);

	tape_free(t);
	node_free(n_a);
	node_free(n_b);
	test_restore_errors();
}

static void test_tape_backward_fn_broadcasted_sub(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){2, 3}, 6, (float[6]){1, 2, 3, 4, 5, 6});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_param(a);
	REQUIRE_NOT_NULL(n_a);

	struct tensor *b = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1, 2, 3});
	REQUIRE_NOT_NULL(b);
	struct node *n_b = node_init_param(b);
	REQUIRE_NOT_NULL(n_b);

	struct node *sub = node_op_sub(t, n_a, n_b);
	REQUIRE_NOT_NULL(sub);

	struct node *loss = node_op_sum_all(t, sub);
	REQUIRE_NOT_NULL(loss);

	tape_backward(t, loss);

	ASSERT_TENSOR(node_gradients(n_a), 2, ((size_t[2]){2, 3}), ((float[6]){1, 1, 1, 1, 1, 1}), 0.0000f);
	ASSERT_TENSOR(node_gradients(n_b), 2, ((size_t[2]){1, 3}), ((float[3]){-2, -2, -2}), 0.0000f);

	tape_free(t);
	node_free(n_a);
	node_free(n_b);
	test_restore_errors();
}

static void test_tape_backward_fn_broadcasted_mul(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1, 2, 3});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_param(a);
	REQUIRE_NOT_NULL(n_a);

	struct tensor *b = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){4, 5, 6});
	REQUIRE_NOT_NULL(b);
	struct node *n_b = node_init_param(b);
	REQUIRE_NOT_NULL(n_b);

	struct node *mul = node_op_mul(t, n_a, n_b);
	REQUIRE_NOT_NULL(mul);

	struct node *loss = node_op_sum_all(t, mul);
	REQUIRE_NOT_NULL(loss);

	tape_backward(t, loss);

	ASSERT_TENSOR(node_gradients(n_a), 2, ((size_t[2]){1, 3}), ((float[3]){4, 5, 6}), 0.0000f);
	ASSERT_TENSOR(node_gradients(n_b), 2, ((size_t[2]){1, 3}), ((float[3]){1, 2, 3}), 0.0000f);

	tape_free(t);
	node_free(n_a);
	node_free(n_b);
	test_restore_errors();
}

static void test_tape_backward_fn_matmul(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){2, 3}, 6, (float[6]){1, 2, 3, 4, 5, 6});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_param(a);
	REQUIRE_NOT_NULL(n_a);

	struct tensor *b = tensor_init_from_f32_array(2, (size_t[3]){3, 2}, 6, (float[6]){1, 2, 3, 4, 5, 6});
	REQUIRE_NOT_NULL(b);
	struct node *n_b = node_init_param(b);
	REQUIRE_NOT_NULL(n_b);

	struct node *mm = node_op_matmul(t, n_a, n_b);
	REQUIRE_NOT_NULL(mm);

	struct node *loss = node_op_sum_all(t, mm);
	REQUIRE_NOT_NULL(loss);

	tape_backward(t, loss);

	ASSERT_TENSOR(node_gradients(n_a), 2, ((size_t[2]){2, 3}), ((float[6]){3, 7, 11, 3, 7, 11}), 0.0000f);
	ASSERT_TENSOR(node_gradients(n_b), 2, ((size_t[2]){3, 2}), ((float[6]){5, 5, 7, 7, 9, 9}), 0.0000f);

	tape_free(t);
	node_free(n_a);
	node_free(n_b);
	test_restore_errors();
}

static void test_tape_backward_fn_relu(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){-1, 0.5, 2});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_param(a);
	REQUIRE_NOT_NULL(n_a);

	struct node *relu = node_op_relu(t, n_a);
	REQUIRE_NOT_NULL(relu);

	struct node *loss = node_op_sum_all(t, relu);
	REQUIRE_NOT_NULL(loss);

	tape_backward(t, loss);

	ASSERT_TENSOR(node_gradients(n_a), 2, ((size_t[2]){1, 3}), ((float[3]){0, 1, 1}), 0.0000f);

	tape_free(t);
	node_free(n_a);
	test_restore_errors();
}

static void test_tape_backward_fn_sigmoid(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){1, 2}, 2, (float[2]){0, 1});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_param(a);
	REQUIRE_NOT_NULL(n_a);

	struct node *sigmoid = node_op_sigmoid(t, n_a);
	REQUIRE_NOT_NULL(sigmoid);

	struct node *loss = node_op_sum_all(t, sigmoid);
	REQUIRE_NOT_NULL(loss);

	tape_backward(t, loss);

	ASSERT_TENSOR(node_gradients(n_a), 2, ((size_t[2]){1, 2}), ((float[2]){0.25, 0.1966}), 0.001f);

	tape_free(t);
	node_free(n_a);
	test_restore_errors();
}

static void test_tape_backward_fn_tanh(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){1, 2}, 2, (float[2]){0, 1});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_param(a);
	REQUIRE_NOT_NULL(n_a);

	struct node *tanh = node_op_tanh(t, n_a);
	REQUIRE_NOT_NULL(tanh);

	struct node *loss = node_op_sum_all(t, tanh);
	REQUIRE_NOT_NULL(loss);

	tape_backward(t, loss);

	ASSERT_TENSOR(node_gradients(n_a), 2, ((size_t[2]){1, 2}), ((float[2]){1, 0.4200}), 0.001f);

	tape_free(t);
	node_free(n_a);
	test_restore_errors();
}

static void test_tape_backward_fn_softmax(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){2, 3}, 6, (float[6]){1, 2, 3, 4, 5, 6});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_param(a);
	REQUIRE_NOT_NULL(n_a);

	struct node *softmax = node_op_softmax(t, n_a, 1);
	REQUIRE_NOT_NULL(softmax);

	struct node *loss = node_op_sum_all(t, softmax);
	REQUIRE_NOT_NULL(loss);

	tape_backward(t, loss);

	ASSERT_TENSOR(node_gradients(n_a), 2, ((size_t[2]){2, 3}), ((float[6]){0, 0, 0, 0, 0, 0}), 0.001f);

	tape_free(t);
	node_free(n_a);
	test_restore_errors();
}

static void test_tape_backward_fn_scale_2(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1, 2, 3});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_param(a);
	REQUIRE_NOT_NULL(n_a);

	struct node *scale_n_2 = node_op_scale(t, n_a, -2);
	REQUIRE_NOT_NULL(scale_n_2);

	struct node *loss = node_op_sum_all(t, scale_n_2);
	REQUIRE_NOT_NULL(loss);

	tape_backward(t, loss);

	ASSERT_TENSOR(node_gradients(n_a), 2, ((size_t[2]){1, 3}), ((float[3]){-2, -2, -2}), 0.000f);

	tape_free(t);
	node_free(n_a);
	test_restore_errors();
}

static void test_tape_backward_fn_mse(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *y_hat = tensor_init_from_f32_array(2, (size_t[2]){1, 2}, 2, (float[2]){1, 2});
	REQUIRE_NOT_NULL(y_hat);
	struct node *n_y_hat = node_init_param(y_hat);
	REQUIRE_NOT_NULL(n_y_hat);

	struct tensor *y = tensor_init_from_f32_array(2, (size_t[2]){1, 2}, 2, (float[2]){0, 0});
	REQUIRE_NOT_NULL(y);
	struct node *n_y = node_init_input(t, y);
	REQUIRE_NOT_NULL(n_y);

	struct node *mse = node_op_mse(t, n_y_hat, n_y);
	REQUIRE_NOT_NULL(mse);

	tape_backward(t, mse);

	ASSERT_TENSOR(node_gradients(n_y_hat), 2, ((size_t[2]){1, 2}), ((float[2]){1, 2}), 0.000f);

	tape_free(t);
	node_free(n_y_hat);
	test_restore_errors();
}

static void test_tape_backward_fn_cross_entropy(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *logits = tensor_init_from_f32_array(2, (size_t[2]){1, 2}, 2, (float[2]){0, 0});
	REQUIRE_NOT_NULL(logits);
	struct node *n_logits = node_init_param(logits);
	REQUIRE_NOT_NULL(n_logits);

	struct tensor *labels = tensor_init_from_i64_array(2, (size_t[2]){1, 1}, 1, (int64_t[1]){0});
	REQUIRE_NOT_NULL(labels);
	struct node *n_labels = node_init_input(t, labels);
	REQUIRE_NOT_NULL(n_labels);

	struct node *entropy = node_op_softmax_cross_entropy_hard_labels(t, n_logits, n_labels);
	REQUIRE_NOT_NULL(entropy);

	tape_backward(t, entropy);

	ASSERT_TENSOR(node_gradients(n_logits), 2, ((size_t[2]){1, 2}), ((float[2]){-0.5, 0.5}), 0.01f);

	tape_free(t);
	node_free(n_logits);
	test_restore_errors();
}

static void test_tape_backward_fn_same_node_must_add(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1, 2, 3});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_param(a);
	REQUIRE_NOT_NULL(n_a);

	struct node *sum = node_op_add(t, n_a, n_a);
	REQUIRE_NOT_NULL(sum);

	ASSERT_TENSOR(node_values(sum), 2, ((size_t[2]){1, 3}), ((float[3]){2, 4, 6}), 0.0000f);

	struct node *loss = node_op_sum_all(t, sum);
	REQUIRE_NOT_NULL(loss);

	tape_backward(t, loss);

	ASSERT_TENSOR(node_gradients(n_a), 2, ((size_t[2]){1, 3}), ((float[3]){2, 2, 2}), 0.0000f);

	tape_free(t);
	node_free(n_a);
	test_restore_errors();
}

static void test_tape_backward_fn_diamond(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1, 2, 3});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_param(a);
	REQUIRE_NOT_NULL(n_a);

	struct node *scale_2 = node_op_scale(t, n_a, 2);
	REQUIRE_NOT_NULL(scale_2);

	struct node *scale_3 = node_op_scale(t, n_a, 3);
	REQUIRE_NOT_NULL(scale_3);

	struct node *add = node_op_add(t, scale_2, scale_3);
	REQUIRE_NOT_NULL(add);

	struct node *loss = node_op_sum_all(t, add);
	REQUIRE_NOT_NULL(loss);

	tape_backward(t, loss);

	ASSERT_TENSOR(node_gradients(n_a), 2, ((size_t[2]){1, 3}), ((float[3]){5, 5, 5}), 0.0000f);

	tape_free(t);
	node_free(n_a);
	test_restore_errors();
}

static void test_tape_backward_fn_input_no_grad(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1, 2, 3});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_input(t, a);
	REQUIRE_NOT_NULL(n_a);

	ASSERT_FALSE(node_requires_gradients(n_a));

	struct node *add = node_op_add(t, n_a, n_a);
	REQUIRE_NOT_NULL(add);

	struct node *loss = node_op_sum_all(t, add);
	REQUIRE_NOT_NULL(loss);

	enum tensor_status s = tape_backward(t, loss);
	ASSERT_STATUS(s, TENSOR_OK);

	ASSERT_TRUE(node_gradients(n_a) == NULL);

	tape_free(t);
	test_restore_errors();
}

static void test_tape_backward_fn_mixed_input_param_setting(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *y_hat = tensor_init_from_f32_array(2, (size_t[2]){1, 2}, 2, (float[2]){1, 2});
	REQUIRE_NOT_NULL(y_hat);
	struct node *n_y_hat = node_init_param(y_hat);
	REQUIRE_NOT_NULL(n_y_hat);

	struct tensor *y = tensor_init_from_f32_array(2, (size_t[2]){1, 2}, 2, (float[2]){0, 0});
	REQUIRE_NOT_NULL(y);
	struct node *n_y = node_init_input(t, y);
	REQUIRE_NOT_NULL(n_y);
	ASSERT_FALSE(node_requires_gradients(n_y));

	struct node *mse = node_op_mse(t, n_y_hat, n_y);
	REQUIRE_NOT_NULL(mse);

	tape_backward(t, mse);

	ASSERT_TENSOR(node_gradients(n_y_hat), 2, ((size_t[2]){1, 2}), ((float[2]){1, 2}), 0.000f);
	ASSERT_TRUE(node_gradients(n_y) == NULL);

	tape_free(t);
	node_free(n_y_hat);
	test_restore_errors();
}

static void test_tape_backward_fn_same_twice_and_zero_grad(void) {
	test_silence_errors();

	struct tape *t = tape_init(1);
	REQUIRE_NOT_NULL(t);

	struct tensor *a = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1, 2, 3});
	REQUIRE_NOT_NULL(a);
	struct node *n_a = node_init_param(a);
	REQUIRE_NOT_NULL(n_a);

	struct node *mul = node_op_mul(t, n_a, n_a);
	REQUIRE_NOT_NULL(mul);
	ASSERT_TENSOR(node_values(mul), 2, ((size_t[2]){1, 3}), ((float[3]){1, 4, 9}), 0.0000f);

	struct node *loss = node_op_sum_all(t, mul);
	REQUIRE_NOT_NULL(loss);

	tape_backward(t, loss);

	tape_reset(t);

	mul = node_op_mul(t, n_a, n_a);
	REQUIRE_NOT_NULL(mul);

	ASSERT_TENSOR(node_values(mul), 2, ((size_t[2]){1, 3}), ((float[3]){1, 4, 9}), 0.0000f);

	loss = node_op_sum_all(t, mul);
	REQUIRE_NOT_NULL(loss);

	tape_backward(t, loss);

	ASSERT_TENSOR(node_gradients(n_a), 2, ((size_t[2]){1, 3}), ((float[3]){4, 8, 12}), 0.0000f);

	enum tensor_status s = node_zero_grad(n_a);
	ASSERT_STATUS(s, TENSOR_OK);

	ASSERT_TENSOR(node_gradients(n_a), 2, ((size_t[2]){1, 3}), ((float[3]){0, 0, 0}), 0.0000f);

	tape_free(t);
	node_free(n_a);
	test_restore_errors();
}

void grad_tape_run_tests(void) {
	RUN_TEST(test_tape_init_checks);
	RUN_TEST(test_tape_growth);
	RUN_TEST(test_tape_reset_and_reuse);
	RUN_TEST(test_tape_mechanics_on_null);
	RUN_TEST(test_tape_forward_fn_broadcasted_add);
	RUN_TEST(test_tape_forward_fn_broadcasted_sub);
	RUN_TEST(test_tape_forward_fn_broadcasted_mul);
	RUN_TEST(test_tape_forward_fn_matmul);
	RUN_TEST(test_tape_forward_fn_relu);
	RUN_TEST(test_tape_forward_fn_tanh);
	RUN_TEST(test_tape_forward_fn_sigmoid);
	RUN_TEST(test_tape_forward_fn_softmax);
	RUN_TEST(test_tape_forward_fn_sum_all);
	RUN_TEST(test_tape_forward_fn_scale_2);
	RUN_TEST(test_tape_forward_fn_mse);
	RUN_TEST(test_tape_forward_fn_cross_entropy);
	RUN_TEST(test_tape_backward_fn_broadcasted_add);
	RUN_TEST(test_tape_backward_fn_broadcasted_sub);
	RUN_TEST(test_tape_backward_fn_broadcasted_mul);
	RUN_TEST(test_tape_backward_fn_matmul);
	RUN_TEST(test_tape_backward_fn_relu);
	RUN_TEST(test_tape_backward_fn_sigmoid);
	RUN_TEST(test_tape_backward_fn_tanh);
	RUN_TEST(test_tape_backward_fn_softmax);
	RUN_TEST(test_tape_backward_fn_scale_2);
	RUN_TEST(test_tape_backward_fn_mse);
	RUN_TEST(test_tape_backward_fn_cross_entropy);
	RUN_TEST(test_tape_backward_fn_same_node_must_add);
	RUN_TEST(test_tape_backward_fn_diamond);
	RUN_TEST(test_tape_backward_fn_input_no_grad);
	RUN_TEST(test_tape_backward_fn_mixed_input_param_setting);
	RUN_TEST(test_tape_backward_fn_same_twice_and_zero_grad);
}

static struct node *op_error_test_input(struct tape *t, size_t rows, size_t cols, const float *values) {
	struct tensor *v = tensor_init_from_f32_array(2, (size_t[2]){rows, cols}, rows * cols, values);
	if (v == NULL) {
		return NULL;
	}
	struct node *n = node_init_input(t, v);
	if (n == NULL) {
		tensor_free(v);
	}
	return n;
}

static struct node *op_error_test_i64_input(struct tape *t, size_t rows, size_t cols) {
	struct tensor *v = tensor_init_zero(DATA_TYPE_INT64, 2, (size_t[2]){rows, cols});
	if (v == NULL) {
		return NULL;
	}
	struct node *n = node_init_input(t, v);
	if (n == NULL) {
		tensor_free(v);
	}
	return n;
}

static void test_ops_reject_bad_shapes(void) {
	struct tape *t = tape_init(8);
	REQUIRE_NOT_NULL(t);
	struct node *a = op_error_test_input(t, 2, 3, (float[6]){1, 2, 3, 4, 5, 6});
	struct node *b = op_error_test_input(t, 4, 5, (float[20]){0});
	REQUIRE_NOT_NULL(a);
	REQUIRE_NOT_NULL(b);

	test_silence_errors();
	/* [2,3] and [4,5] can't broadcast */
	ASSERT_TRUE(node_op_add(t, a, b) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_SHAPE);
	ASSERT_TRUE(node_op_sub(t, a, b) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_SHAPE);
	ASSERT_TRUE(node_op_mul(t, a, b) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_SHAPE);
	/* [2,3] @ [2,3]: inner dimensions 3 and 2 don't match */
	ASSERT_TRUE(node_op_matmul(t, a, a) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_SHAPE);
	/* MSE needs predictions and targets of the same shape */
	ASSERT_TRUE(node_op_mse(t, a, b) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_SHAPE);
	test_restore_errors();

	tape_free(t);
}

static void test_ops_reject_bad_arguments(void) {
	struct tape *t = tape_init(8);
	REQUIRE_NOT_NULL(t);
	struct node *a = op_error_test_input(t, 2, 3, (float[6]){1, 2, 3, 4, 5, 6});
	struct node *ints = op_error_test_i64_input(t, 1, 2);
	REQUIRE_NOT_NULL(a);
	REQUIRE_NOT_NULL(ints);

	test_silence_errors();
	/* axis 2 doesn't exist on a 2-D tensor */
	ASSERT_TRUE(node_op_softmax(t, a, 2) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	/* 2.5 would be truncated on an int64 tensor */
	ASSERT_TRUE(node_op_scale(t, ints, 2.5) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);

	/* NULL tape */
	ASSERT_TRUE(node_op_add(NULL, a, a) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	ASSERT_TRUE(node_op_matmul(NULL, a, a) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	ASSERT_TRUE(node_op_relu(NULL, a) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	ASSERT_TRUE(node_op_sum_all(NULL, a) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);

	/* NULL input nodes */
	ASSERT_TRUE(node_op_add(t, NULL, a) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	ASSERT_TRUE(node_op_add(t, a, NULL) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	ASSERT_TRUE(node_op_softmax(t, NULL, 0) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	ASSERT_TRUE(node_op_softmax_cross_entropy_hard_labels(t, a, NULL) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	test_restore_errors();
	tape_free(t);
}

static struct node *case_fresh_input(struct tape *t, const struct tensor *source) {
	struct tensor *copy = tensor_init(source->dtype, source->ndims, source->dims);
	if (copy == NULL) {
		return NULL;
	}
	if (tensor_copy_to(source, copy) != TENSOR_OK) {
		tensor_free(copy);
		return NULL;
	}
	return node_init_input(t, copy);
}

/* a 2-D float parameter added to the model */
static struct node *case_add_param(struct model *m, const char *name, size_t rows, size_t cols, const float *values) {
	struct tensor *v = tensor_init_from_f32_array(2, (size_t[2]){rows, cols}, rows * cols, values);
	if (v == NULL) {
		return NULL;
	}
	struct node *p = model_add_parameter(m, name, v);
	if (p == NULL) {
		tensor_free(v);
	}
	return p;
}

/* a 2-D float source tensor (not on any tape) */
static struct tensor *case_f32(size_t rows, size_t cols, const float *values) { return tensor_init_from_f32_array(2, (size_t[2]){rows, cols}, rows * cols, values); }

/* a [rows, 1] int64 label tensor */
static struct tensor *case_labels(size_t rows, const int64_t *values) {
	struct tensor *t = tensor_init(DATA_TYPE_INT64, 2, (size_t[2]){rows, 1});
	if (t == NULL) {
		return NULL;
	}
	for (size_t i = 0; i < rows; i++) {
		if (tensor_set_flat_from_f64(t, i, (double)values[i]) != TENSOR_OK) {
			tensor_free(t);
			return NULL;
		}
	}
	return t;
}

enum unary_case_op {
	UNARY_RELU,
	UNARY_TANH,
	UNARY_SIGMOID,
	UNARY_SCALE,		  /* factor -1.5 */
	UNARY_SOFTMAX_MIDDLE, /* x is [2, 3, 2], softmax along axis 1 */
};

struct unary_case {
	struct node *x; /* the parameter being checked */
	enum unary_case_op op;
	struct tensor *mix; /* fixed weights, same shape as op(x) */
};

static struct node *unary_objective(void *ctx, struct tape *t) {
	struct unary_case *c = (struct unary_case *)ctx;
	struct node *y = NULL;
	switch (c->op) {
	case UNARY_RELU: {
		y = node_op_relu(t, c->x);
	}; break;
	case UNARY_TANH: {
		y = node_op_tanh(t, c->x);
	}; break;
	case UNARY_SIGMOID: {
		y = node_op_sigmoid(t, c->x);
	}; break;
	case UNARY_SCALE: {
		y = node_op_scale(t, c->x, -1.5);
	}; break;
	case UNARY_SOFTMAX_MIDDLE: {
		y = node_op_softmax(t, c->x, 1);
	}; break;
	}
	struct node *mix = case_fresh_input(t, c->mix);
	return node_op_sum_all(t, node_op_mul(t, y, mix));
}

static struct model *build_unary_case(enum unary_case_op op, struct unary_case *c_out) {
	c_out->op = op;
	c_out->x = NULL;
	c_out->mix = NULL;
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	if (m == NULL) {
		return NULL;
	}

	if (op == UNARY_SOFTMAX_MIDDLE) {
		struct tensor *x_values = tensor_init_from_f32_array(3, (size_t[3]){2, 3, 2}, 12, (float[12]){0.3f, -0.2f, 0.8f, 0.1f, -0.5f, 0.4f, 0.9f, -0.7f, 0.2f, 0.6f, -0.1f, 0.5f});
		c_out->mix = tensor_init_from_f32_array(3, (size_t[3]){2, 3, 2}, 12, (float[12]){0.7f, -0.3f, 0.2f, 0.9f, -0.6f, 0.4f, 0.1f, 0.8f, -0.9f, 0.3f, 0.5f, -0.2f});
		if (x_values == NULL || c_out->mix == NULL) {
			tensor_free(x_values);
			tensor_free(c_out->mix);
			c_out->mix = NULL;
			model_free(m);
			return NULL;
		}
		c_out->x = model_add_parameter(m, "x", x_values);
		if (c_out->x == NULL) {
			tensor_free(x_values);
		}
	} else {
		/* every value at least 0.3 from 0, so the nudge never crosses relu's kink */
		c_out->x = case_add_param(m, "x", 2, 3, (float[6]){0.5f, -0.8f, 1.2f, -0.3f, 0.7f, -1.1f});
		c_out->mix = case_f32(2, 3, (float[6]){0.7f, -0.3f, 0.2f, 0.9f, -0.6f, 0.4f});
	}

	if (c_out->x == NULL || c_out->mix == NULL) {
		tensor_free(c_out->mix);
		c_out->mix = NULL;
		model_free(m);
		return NULL;
	}
	return m;
}

static void unary_case_free(struct unary_case *c) {
	tensor_free(c->mix);
	c->mix = NULL;
}

static void test_ops_unary_grad_check(void) {
	{
		struct unary_case c;
		struct model *m = build_unary_case(UNARY_RELU, &c);
		REQUIRE_NOT_NULL(m);
		struct gradient_check_report report = {0};
		ASSERT_STATUS(grad_check(m, unary_objective, &c, NULL, &report), TENSOR_OK);
		ASSERT_TRUE(report.passed == true);
		if (report.passed == false) {
			grad_check_report_status(&report);
		}
		unary_case_free(&c);
		model_free(m);
	};
	{
		struct unary_case c;
		struct model *m = build_unary_case(UNARY_TANH, &c);
		REQUIRE_NOT_NULL(m);
		struct gradient_check_report report = {0};
		ASSERT_STATUS(grad_check(m, unary_objective, &c, NULL, &report), TENSOR_OK);
		ASSERT_TRUE(report.passed == true);
		if (report.passed == false) {
			grad_check_report_status(&report);
		}
		unary_case_free(&c);
		model_free(m);
	};
	{
		struct unary_case c;
		struct model *m = build_unary_case(UNARY_SIGMOID, &c);
		REQUIRE_NOT_NULL(m);
		struct gradient_check_report report = {0};
		ASSERT_STATUS(grad_check(m, unary_objective, &c, NULL, &report), TENSOR_OK);
		ASSERT_TRUE(report.passed == true);
		if (report.passed == false) {
			grad_check_report_status(&report);
		}
		unary_case_free(&c);
		model_free(m);
	};
	{
		struct unary_case c;
		struct model *m = build_unary_case(UNARY_SCALE, &c);
		REQUIRE_NOT_NULL(m);
		struct gradient_check_report report = {0};
		ASSERT_STATUS(grad_check(m, unary_objective, &c, NULL, &report), TENSOR_OK);
		ASSERT_TRUE(report.passed == true);
		if (report.passed == false) {
			grad_check_report_status(&report);
		}
		unary_case_free(&c);
		model_free(m);
	};
	{
		struct unary_case c;
		struct model *m = build_unary_case(UNARY_SOFTMAX_MIDDLE, &c);
		REQUIRE_NOT_NULL(m);
		struct gradient_check_report report = {0};
		ASSERT_STATUS(grad_check(m, unary_objective, &c, NULL, &report), TENSOR_OK);
		ASSERT_TRUE(report.passed == true);
		if (report.passed == false) {
			grad_check_report_status(&report);
		}
		unary_case_free(&c);
		model_free(m);
	};
}

enum binary_case_op {
	BINARY_ADD_BROADCAST, /* a [2,3] + b [1,3] */
	BINARY_SUB_BROADCAST, /* a [2,3] - b [1,3] */
	BINARY_MUL,			  /* a [2,3] * b [2,3] */
	BINARY_MATMUL,		  /* a [2,3] @ b [3,2] */
};

struct binary_case {
	struct node *a;
	struct node *b;
	enum binary_case_op op;
	struct tensor *mix; /* same shape as op(a, b) */
};

static struct node *binary_objective(void *ctx, struct tape *t) {
	struct binary_case *c = (struct binary_case *)ctx;
	struct node *y = NULL;
	switch (c->op) {
	case BINARY_ADD_BROADCAST: {
		y = node_op_add(t, c->a, c->b);
	}; break;
	case BINARY_SUB_BROADCAST: {
		y = node_op_sub(t, c->a, c->b);
	}; break;
	case BINARY_MUL: {
		y = node_op_mul(t, c->a, c->b);
	}; break;
	case BINARY_MATMUL: {
		y = node_op_matmul(t, c->a, c->b);
	}; break;
	}
	struct node *mix = case_fresh_input(t, c->mix);
	return node_op_sum_all(t, node_op_mul(t, y, mix));
}

static struct model *build_binary_case(enum binary_case_op op, struct binary_case *c_out) {
	c_out->op = op;
	c_out->a = NULL;
	c_out->b = NULL;
	c_out->mix = NULL;
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	if (m == NULL) {
		return NULL;
	}
	c_out->a = case_add_param(m, "a", 2, 3, (float[6]){0.5f, -0.8f, 1.2f, -0.3f, 0.7f, -1.1f});

	switch (op) {
	case BINARY_ADD_BROADCAST:
	case BINARY_SUB_BROADCAST: {
		c_out->b = case_add_param(m, "b", 1, 3, (float[3]){0.4f, -0.6f, 0.9f});
		c_out->mix = case_f32(2, 3, (float[6]){0.7f, -0.3f, 0.2f, 0.9f, -0.6f, 0.4f});
	}; break;
	case BINARY_MUL: {
		c_out->b = case_add_param(m, "b", 2, 3, (float[6]){0.4f, -0.6f, 0.9f, 0.2f, -0.5f, 0.8f});
		c_out->mix = case_f32(2, 3, (float[6]){0.7f, -0.3f, 0.2f, 0.9f, -0.6f, 0.4f});
	}; break;
	case BINARY_MATMUL: {
		c_out->b = case_add_param(m, "b", 3, 2, (float[6]){0.4f, -0.6f, 0.9f, 0.2f, -0.5f, 0.8f});
		c_out->mix = case_f32(2, 2, (float[4]){0.7f, -0.3f, 0.2f, 0.9f});
	}; break;
	}

	if (c_out->a == NULL || c_out->b == NULL || c_out->mix == NULL) {
		tensor_free(c_out->mix);
		c_out->mix = NULL;
		model_free(m);
		return NULL;
	}
	return m;
}

static void binary_case_free(struct binary_case *c) {
	tensor_free(c->mix);
	c->mix = NULL;
}

static void test_ops_binary_grad_check(void) {
	{
		struct binary_case c;
		struct model *m = build_binary_case(BINARY_ADD_BROADCAST, &c);
		REQUIRE_NOT_NULL(m);
		struct gradient_check_report report = {0};
		ASSERT_STATUS(grad_check(m, binary_objective, &c, NULL, &report), TENSOR_OK);
		ASSERT_TRUE(report.passed == true);
		if (report.passed == false) {
			grad_check_report_status(&report);
		}
		binary_case_free(&c);
		model_free(m);
	};
	{
		struct binary_case c;
		struct model *m = build_binary_case(BINARY_SUB_BROADCAST, &c);
		REQUIRE_NOT_NULL(m);
		struct gradient_check_report report = {0};
		ASSERT_STATUS(grad_check(m, binary_objective, &c, NULL, &report), TENSOR_OK);
		ASSERT_TRUE(report.passed == true);
		if (report.passed == false) {
			grad_check_report_status(&report);
		}
		binary_case_free(&c);
		model_free(m);
	};
	{
		struct binary_case c;
		struct model *m = build_binary_case(BINARY_MUL, &c);
		REQUIRE_NOT_NULL(m);
		struct gradient_check_report report = {0};
		ASSERT_STATUS(grad_check(m, binary_objective, &c, NULL, &report), TENSOR_OK);
		ASSERT_TRUE(report.passed == true);
		if (report.passed == false) {
			grad_check_report_status(&report);
		}
		binary_case_free(&c);
		model_free(m);
	};
	{
		struct binary_case c;
		struct model *m = build_binary_case(BINARY_MATMUL, &c);
		REQUIRE_NOT_NULL(m);
		struct gradient_check_report report = {0};
		ASSERT_STATUS(grad_check(m, binary_objective, &c, NULL, &report), TENSOR_OK);
		ASSERT_TRUE(report.passed == true);
		if (report.passed == false) {
			grad_check_report_status(&report);
		}
		binary_case_free(&c);
		model_free(m);
	};
}

enum loss_case_kind {
	LOSS_MSE,
	LOSS_CROSS_ENTROPY_HARD,
	LOSS_CROSS_ENTROPY_SOFT,
};

struct loss_case {
	struct node *prediction; /* [4, 3]: 4 samples, 3 outputs/classes */
	enum loss_case_kind kind;
	struct tensor *target; /* f32 [4,3] targets, i64 [4,1] labels, or f32 [4,3] probabilities */
};

static struct node *loss_objective(void *ctx, struct tape *t) {
	struct loss_case *c = (struct loss_case *)ctx;
	struct node *target = case_fresh_input(t, c->target);
	switch (c->kind) {
	case LOSS_MSE: {
		return node_op_mse(t, c->prediction, target);
	};
	case LOSS_CROSS_ENTROPY_HARD: {
		return node_op_softmax_cross_entropy_hard_labels(t, c->prediction, target);
	};
	case LOSS_CROSS_ENTROPY_SOFT: {
		return node_op_softmax_cross_entropy_soft_labels(t, c->prediction, target);
	};
	}
	return NULL;
}

static struct model *build_loss_case(enum loss_case_kind kind, struct loss_case *c_out) {
	c_out->kind = kind;
	c_out->prediction = NULL;
	c_out->target = NULL;
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	if (m == NULL) {
		return NULL;
	}
	c_out->prediction = case_add_param(m, "prediction", 4, 3, (float[12]){0.5f, -0.8f, 1.2f, -0.3f, 0.7f, -1.1f, 0.9f, 0.1f, -0.4f, -0.6f, 0.3f, 0.8f});

	switch (kind) {
	case LOSS_MSE: {
		c_out->target = case_f32(4, 3, (float[12]){0.1f, 0.2f, -0.3f, 0.4f, -0.5f, 0.6f, 0.0f, 0.3f, 0.2f, -0.1f, 0.7f, 0.5f});
	}; break;
	case LOSS_CROSS_ENTROPY_HARD: {
		c_out->target = case_labels(4, (int64_t[4]){2, 0, 1, 2});
	}; break;
	case LOSS_CROSS_ENTROPY_SOFT: {
		/* each row is a probability distribution */
		c_out->target = case_f32(4, 3, (float[12]){0.7f, 0.2f, 0.1f, 0.1f, 0.8f, 0.1f, 0.3f, 0.3f, 0.4f, 0.0f, 0.5f, 0.5f});
	}; break;
	}

	if (c_out->prediction == NULL || c_out->target == NULL) {
		tensor_free(c_out->target);
		c_out->target = NULL;
		model_free(m);
		return NULL;
	}
	return m;
}

static void loss_case_free(struct loss_case *c) {
	tensor_free(c->target);
	c->target = NULL;
}

static void test_ops_losses_checks(void) {
	{
		struct loss_case c;
		struct model *m = build_loss_case(LOSS_MSE, &c);
		REQUIRE_NOT_NULL(m);
		struct gradient_check_report report = {0};
		ASSERT_STATUS(grad_check(m, loss_objective, &c, NULL, &report), TENSOR_OK);
		ASSERT_TRUE(report.passed == true);
		if (report.passed == false) {
			grad_check_report_status(&report);
		}
		loss_case_free(&c);
		model_free(m);
	};
	{
		struct loss_case c;
		struct model *m = build_loss_case(LOSS_CROSS_ENTROPY_HARD, &c);
		REQUIRE_NOT_NULL(m);
		struct gradient_check_report report = {0};
		ASSERT_STATUS(grad_check(m, loss_objective, &c, NULL, &report), TENSOR_OK);
		ASSERT_TRUE(report.passed == true);
		if (report.passed == false) {
			grad_check_report_status(&report);
		}
		loss_case_free(&c);
		model_free(m);
	};
	{
		struct loss_case c;
		struct model *m = build_loss_case(LOSS_CROSS_ENTROPY_SOFT, &c);
		REQUIRE_NOT_NULL(m);
		struct gradient_check_report report = {0};
		ASSERT_STATUS(grad_check(m, loss_objective, &c, NULL, &report), TENSOR_OK);
		ASSERT_TRUE(report.passed == true);
		if (report.passed == false) {
			grad_check_report_status(&report);
		}
		loss_case_free(&c);
		model_free(m);
	};
}

/* ======================================================================== */
/* tiny MLP: 4 samples, 3 -> 4 -> 2, relu, hard cross-entropy               */
/* checks all four parameters together: 12 + 4 + 8 + 2 = 26 elements       */
/* ======================================================================== */

struct mlp_case {
	struct node *w1, *b1, *w2, *b2;
	struct tensor *x;	   /* [4, 3] */
	struct tensor *labels; /* [4, 1] int64 */
};

static struct node *mlp_objective(void *ctx, struct tape *t) {
	struct mlp_case *c = (struct mlp_case *)ctx;
	struct node *x = case_fresh_input(t, c->x);
	struct node *labels = case_fresh_input(t, c->labels);
	struct node *hidden = node_op_relu(t, linear_apply(t, c->w1, c->b1, x));
	struct node *logits = linear_apply(t, c->w2, c->b2, hidden);
	return node_op_softmax_cross_entropy_hard_labels(t, logits, labels);
}

static struct model *build_mlp_case(struct mlp_case *c_out) {
	memset(c_out, 0, sizeof(*c_out));
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	if (m == NULL) {
		return NULL;
	}
	c_out->w1 = case_add_param(m, "w1", 3, 4, (float[12]){0.5f, -0.4f, 0.3f, 0.8f, -0.6f, 0.2f, 0.7f, -0.3f, 0.4f, 0.9f, -0.5f, 0.1f});
	c_out->b1 = case_add_param(m, "b1", 1, 4, (float[4]){0.1f, -0.2f, 0.3f, 0.05f});
	c_out->w2 = case_add_param(m, "w2", 4, 2, (float[8]){0.6f, -0.7f, -0.4f, 0.5f, 0.3f, 0.8f, -0.9f, 0.2f});
	c_out->b2 = case_add_param(m, "b2", 1, 2, (float[2]){0.05f, -0.1f});
	c_out->x = case_f32(4, 3, (float[12]){1.0f, 0.5f, -0.2f, -0.7f, 0.9f, 0.4f, 0.3f, -0.8f, 1.1f, 0.6f, 0.2f, -0.9f});
	c_out->labels = case_labels(4, (int64_t[4]){0, 1, 1, 0});

	if (c_out->w1 == NULL || c_out->b1 == NULL || c_out->w2 == NULL || c_out->b2 == NULL || c_out->x == NULL || c_out->labels == NULL) {
		tensor_free(c_out->x);
		tensor_free(c_out->labels);
		c_out->x = NULL;
		c_out->labels = NULL;
		model_free(m);
		return NULL;
	}
	return m;
}

static void mlp_case_free(struct mlp_case *c) {
	tensor_free(c->x);
	tensor_free(c->labels);
	c->x = NULL;
	c->labels = NULL;
}

static void test_ops_tiny_mlp_checks(void) {
	{
		struct mlp_case c;
		struct model *m = build_mlp_case(&c);
		REQUIRE_NOT_NULL(m);
		struct gradient_check_report report = {0};
		ASSERT_STATUS(grad_check(m, mlp_objective, &c, NULL, &report), TENSOR_OK);
		ASSERT_TRUE(report.passed == true);
		ASSERT_TRUE(report.n_checked == 26);
		if (report.passed == false) {
			grad_check_report_status(&report);
		}
		mlp_case_free(&c);
		model_free(m);
	};
}

void node_ops_run_tests(void) {
	RUN_TEST(test_ops_reject_bad_shapes);
	RUN_TEST(test_ops_reject_bad_arguments);
	RUN_TEST(test_ops_unary_grad_check);
	RUN_TEST(test_ops_binary_grad_check);
	RUN_TEST(test_ops_losses_checks);
	RUN_TEST(test_ops_tiny_mlp_checks);
}

#endif /* ifdef TENSOR_CORE_TEST */
