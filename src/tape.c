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
