#include "internal.h"
#include "lib.h"
#include <stddef.h>
#include <stdlib.h>

struct tape *tape_init(size_t capacity) {
	CHECK_OR_RETURN_NULL(capacity > 0, TENSOR_ERR_ARGUMENT, "capacity of the tape should be greater than zero");
	struct tape *t = (struct tape *)calloc(1, sizeof(struct tape));
	CHECK_OR_GOTO(t != NULL, cleanup, TENSOR_ERR_ALLOC, "tape of size %zu bytes cannot be allocated, memory allocation failed", sizeof(struct tape));
	t->list = (struct node **)calloc(capacity, sizeof(struct node *));
	CHECK_OR_GOTO(t != NULL, cleanup, TENSOR_ERR_ALLOC, "tape with capacity %zu of size %zu bytes cannot be allocated, memory allocation failed", capacity, capacity * sizeof(struct node));
	t->capacity = capacity;
	t->length = 0;
	return t;

cleanup:
	free(t->list);
	free(t);
	return NULL;
}

enum tensor_status tape_add_node(struct tape *t, struct node *n) {
	CHECK_OR_RETURN_STATUS(t != NULL, TENSOR_ERR_ARGUMENT, "tape is set to NULL");
	CHECK_OR_RETURN_STATUS(n != NULL, TENSOR_ERR_ARGUMENT, "node to be added is set to NULL");
	if (t->length == t->capacity - 1) {
		size_t new_cap = (t->capacity * 2);
		struct node **list = realloc(t->list, sizeof(struct node *) * new_cap);
		if (list == NULL) {
			tape_free(t);
			SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_ALLOC, "tape cannot be extended, memory allocation failed for allocating, %zu bytes", sizeof(struct node *) * new_cap);
		}
		t->capacity = new_cap;
		t->list = list;
	}
	t->list[t->length++] = n;
	return TENSOR_OK;
}

void tape_free(struct tape *t) {
	if (!t) {
		return;
	}
	for (int i = t->length - 1; i > -1; i--) {
		node_free(t->list[i]);
	}
	free(t->list);
	free(t);
}

/* will free every node on it */
void tape_reset(struct tape *t) {
	if (t == NULL || t->list == NULL) {
		return;
	}
	for (; t->length-- > 0;) {
		node_free(t->list[t->length]);
	}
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
	CHECK_OR_RETURN_NULL(n != NULL, TENSOR_ERR_ARGUMENT, "node set to NULL");
	return n->requires_grad;
}

/* TODO: Leaves: nodes with no inputs. Each one takes ownership of the tensor it is given. */
struct node *node_init_param(struct tensor *value) {
	CHECK_OR_RETURN_NULL(value != NULL, TENSOR_ERR_ARGUMENT, "input tensor value is set to NULL");

	struct tensor *grads = tensor_init_zero(value->ndims, value->dims);
	if (grads == NULL) {
		return NULL;
	}

	struct node *n = node_init();
	if (n == NULL) {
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

/* TODO: Operations: each computes its output, records a node on the tape, and returns it (NULL on error) */
struct node *node_op_matmul(struct tape *t, struct node *a, struct node *b);
struct node *node_op_add(struct tape *t, struct node *a, struct node *b); /* broadcasting */
struct node *node_op_relu(struct tape *t, struct node *x);
struct node *node_op_softmax_cross_entropy(struct tape *t, struct node *logits, struct node *labels); /* mean loss, [1, 1] */

/* TODO: Backward and parameter updates */
/* sets loss grad = 1, walks the tape in reverse */
enum tensor_status tape_backward(struct tape *t, struct node *loss);
enum tensor_status node_zero_grad(struct node *param);
/* value -= learning_rate × grad */
enum tensor_status node_sgd_step(struct node *param, float learning_rate);
