#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

enum operation {
	MUL,
	ADD,
	MSE,
	LEAF,
};

struct node {
	float value;
	float gradient;
	struct node *lp;
	struct node *rp;
	enum operation op;
};

struct tape {
	struct node **list;
	size_t capacity;
	size_t length;
};

struct tape *tape_init(size_t capacity);
void tape_add_node(struct tape *t, struct node *n);
void tape_free(struct tape *t);

struct node *node_init(void);
void node_free(struct node *n);

struct node *node_op_add(struct tape *t, struct node *l, struct node *r);
struct node *node_op_mul(struct tape *t, struct node *l, struct node *r);
struct node *node_op_mse(struct tape *t, struct node *y_hat, struct node *y); // y_hat is the prediction
struct node *node_op_leaf(float value);

void tape_backward(struct tape *t);

int main(void) {
	printf("grad-tape-v0.0.1\n");
	struct tape *t = tape_init(10);

	struct node *x = node_op_leaf(1);

	struct node *w_1 = node_op_leaf(7);

	struct node *b_1 = node_op_leaf(5);

	struct node *a = node_op_mul(t, x, w_1);

	struct node *c = node_op_add(t, a, b_1);

	struct node *w_2 = node_op_leaf(2);

	struct node *b_2 = node_op_leaf(8);

	struct node *d = node_op_mul(t, c, w_2);

	struct node *e = node_op_add(t, d, b_2);

	struct node *y_hat = node_op_leaf(2.3);

	node_op_mse(t, e, y_hat);

	tape_backward(t);

	tape_free(t);
	node_free(y_hat);
	node_free(b_2);
	node_free(w_2);
	node_free(b_1);
	node_free(w_1);
	node_free(x);
	return EXIT_SUCCESS;
}

struct tape *tape_init(size_t capacity) {
	struct tape *t = (struct tape *)calloc(1, sizeof(struct tape));
	if (!t) {
		return NULL;
	}
	t->list = (struct node **)calloc(capacity, sizeof(struct node *));
	if (!t->list) {
		free(t);
		return NULL;
	}
	t->capacity = capacity;
	t->length = 0;
	return t;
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

void tape_add_node(struct tape *t, struct node *n) {
	if (!t) {
		return;
	}
	if (t->length == t->capacity) {
		size_t new_cap = (t->capacity * 2);
		struct node **list = realloc(t->list, sizeof(struct node *) * new_cap);
		if (!list) {
			tape_free(t);
			return;
		}
		t->capacity = new_cap;
		t->list = list;
	}
	t->list[t->length++] = n;
}

struct node *node_init(void) {
	struct node *n = (struct node *)calloc(1, sizeof(struct node));
	if (!n) {
		return NULL;
	}
	n->op = LEAF;
	return n;
}

void node_free(struct node *n) {
	if (n) {
		free(n);
	}
}

struct node *node_op_add(struct tape *t, struct node *l, struct node *r) {
	if (!t || !l || !r) {
		return NULL;
	}
	struct node *n = node_init();
	if (!n) {
		return NULL;
	}
	n->lp = l;
	n->rp = r;
	n->value = l->value + r->value;
	n->op = ADD;
	tape_add_node(t, n);
	return n;
}

struct node *node_op_mul(struct tape *t, struct node *l, struct node *r) {
	if (!t || !l || !r) {
		return NULL;
	}
	struct node *n = node_init();
	if (!n) {
		return NULL;
	}
	n->lp = l;
	n->rp = r;
	n->value = l->value * r->value;
	n->op = MUL;
	tape_add_node(t, n);
	return n;
}

struct node *node_op_mse(struct tape *t, struct node *y_hat, struct node *y) {
	if (!t || !y || !y_hat) {
		return NULL;
	}
	struct node *n = node_init();
	if (!n) {
		return NULL;
	}
	n->lp = y;
	n->rp = y_hat;
	n->value = powf((y_hat->value - y->value), 2) / 2;
	n->gradient = 1;
	n->op = MSE;
	tape_add_node(t, n);
	return n;
}

struct node *node_op_leaf(float value) {
	struct node *n = node_init();
	if (!n) {
		return NULL;
	}
  n->value = value;
	n->lp = NULL;
	n->rp = NULL;
	n->op = LEAF;
	return n;
}

void tape_backward(struct tape *t) {
	if (!t) {
		return;
	}
	for (int i = t->length - 1; i > -1; i--) {
		struct node *tmp = t->list[i];
		switch (tmp->op) {
		case ADD: {
			tmp->lp->gradient += 1 * tmp->gradient;
			tmp->rp->gradient += 1 * tmp->gradient;
		} break;
		case MUL: {
			tmp->rp->gradient += tmp->lp->value * tmp->gradient;
			tmp->lp->gradient += tmp->rp->value * tmp->gradient;
		} break;
		case MSE: {
			tmp->lp->gradient += (tmp->lp->value - tmp->rp->value) * tmp->gradient;
			tmp->rp->gradient += (tmp->lp->value - tmp->rp->value) * tmp->gradient;
		} break;
		case LEAF: {
		} break;
		}
	}
}
