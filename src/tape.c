#include "../include/lib.h"
#include <stddef.h>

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
