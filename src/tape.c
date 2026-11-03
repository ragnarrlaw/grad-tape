#include "../include/lib.h"
#include <stddef.h>

enum operation {
	ADD,
	MUL,
	SUB,
	DIV,
	LEAF, // for nodes with no parents
	RELU,
	TANH,
	MSE,
	SIGMOID,
};

struct node {
	struct tensor *data;
	struct tensor *gradients;
	struct node *left;
	struct node *right;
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
void tape_backward(struct tape *t);

struct node *node_init(void);
void node_free(struct node *n);
struct node *node_op_add(struct tape *t, struct node *l, struct node *r);
struct node *node_op_mul(struct tape *t, struct node *l, struct node *r);
struct node *node_op_mse(struct tape *t, struct node *y_hat, struct node *y); // y_hat is the prediction
struct node *node_op_leaf(struct tensor *t);
