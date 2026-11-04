#ifndef LIB_H
#define LIB_H

#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#define MAX_DIMS 8
#define MAX_PARENTS_PER_NODE 4
#define ALIGNMENT_WIDTH 32

struct rand_state;
struct storage;
struct tensor;
struct tape;
struct node;

typedef uint8_t storage_flag;
typedef float *(*block_alloc_fn)(size_t size);
typedef void (*block_dealloc_fn)(float *ptr);

struct storage {
	float *block_ptr;
	size_t n_elements; // number of elements
	size_t size;	   // size of the allocated block
	atomic_int refs;
	storage_flag flags;
	block_alloc_fn alloc_fn;
	block_dealloc_fn dealloc_fn;
};

typedef uint8_t tensor_flag;

struct tensor {
	struct storage *st;
	float *data_ptr;
	size_t n_elements;
	size_t ndims;
	size_t dims[MAX_DIMS];
	size_t strides[MAX_DIMS];
	tensor_flag flags;
};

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
	struct node *parents[MAX_PARENTS_PER_NODE];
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

struct rand_state *rng_from_seed(uint64_t seed);
struct rand_state *rng_from_entropy();
void rng_free(struct rand_state *ptr);
uint64_t rng_next_u64(struct rand_state *r);
uint32_t rng_next_u32(struct rand_state *r);
float rng_next_f32(struct rand_state *r);
uint32_t rng_uniform_int(struct rand_state *r, uint32_t n);
void rng_normal_f32(struct rand_state *r, float mean, float stddev, float *out_1, float *out_2);
void rng_linear_block_fill_uniform_f32(struct rand_state *r, float *dst, size_t n, float a, float b);
void rng_linear_block_fill_normal_f32(struct rand_state *r, float *dst, size_t n, float mean, float stddev);
void rng_shuffle_float_array(struct rand_state *r, float *arr, size_t n);

struct storage *storage_init(size_t size);
struct storage *storage_wrap(float *ptr, size_t n_elements, size_t size);
struct storage *storage_retain(struct storage *s);
void storage_release(struct storage *s);

struct tensor *tensor_init(const size_t ndims, const size_t *dims);
struct tensor *tensor_fill(const size_t ndims, const size_t *dims, int value);
struct tensor *tensor_zero(const size_t ndims, const size_t *dims);
struct tensor *tensor_one(const size_t ndims, const size_t *dims);
struct tensor *tensor_eye(const size_t ndims, const size_t *dims);
struct tensor *tensor_init_rand_uniform(struct rand_state *rs, size_t ndims, const size_t *dims, float min, float max);
struct tensor *tensor_init_rand_normal(struct rand_state *rs, size_t ndims, const size_t *dims, float mean, float stddev);
struct tensor *tensor_init_rand_kaiming_uniform(struct rand_state *rs, int ndims, const size_t *dims);
struct tensor *tensor_init_rand_kaiming_normal(struct rand_state *rs, int ndims, const size_t *dims);
struct tensor *tensor_init_rand_glorot_uniform(struct rand_state *rs, int ndims, const size_t *dims);
struct tensor *tensor_init_rand_glorot_normal(struct rand_state *rs, int ndims, const size_t *dims);
struct tensor *tensor_clone(const struct tensor *src);
struct tensor *tensor_copy(const struct tensor *src);
void tensor_copy_to(const struct tensor *src, struct tensor *dst);
struct tensor *tensor_wrap(float *block, size_t n_elements, size_t size, size_t ndims, size_t *dims, size_t *strides);
void tensor_free(struct tensor *t);
#endif // !LIB_H
