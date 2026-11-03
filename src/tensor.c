#include "../include/lib.h"
#include <stdatomic.h>
#include <stddef.h>

typedef uint8_t storage_flag;
typedef uint8_t tensor_flag;

typedef float *(*block_alloc_fn)(size_t size);
typedef void (*block_dealloc_fn)(float *ptr);

#define FLAG_STORAGE_OWNED (1u << 0)	// 0x01 (0000 0001)
#define FLAG_STORAGE_BORROWED (1u << 1) // 0x01 (0000 0010)

#define FLAG_TENSOR_CONTIGUOUS (1u << 0) // 0x01 (0000 0001)
#define FLAG_TENSOR_VIEW (1u << 1)		 // 0x01 (0000 0010)

size_t align(size_t n_elements);
void calculate_strides(size_t ndims, size_t *dims, size_t *strides_out);
size_t calculate_total_elements(size_t ndims, size_t *dims);
float *block_alloc(size_t size);   // allocate a contiguous zeroed out block of size size
void block_free(float *ptr);	   // free the block pointed by ptr
void block_no_op_free(float *ptr); // performs no freeing, used for wrapping

struct storage {
	float *block_ptr;
	size_t n_elements; // number of elements
	size_t size;	   // size of the allocated block
	atomic_int refs;
	storage_flag flags;
	block_alloc_fn alloc_fn;
	block_dealloc_fn dealloc_fn;
};

struct tensor {
	struct storage *st;
	float *data_prt;
	size_t ndims;
	size_t *dims;
	size_t *strides;
	tensor_flag flags;
};

size_t align(size_t n_elements) { return (n_elements + (ALIGNMENT_WIDTH - 1) / ALIGNMENT_WIDTH) * ALIGNMENT_WIDTH; }
void calculate_strides(size_t ndims, size_t *dims, size_t *strides_out);
size_t calculate_total_elements(size_t ndims, size_t *dims);

struct storage *storage_init(size_t n_elements);
void storage_free(struct storage *s);
struct storage *storage_wrap(void *ptr, size_t n_elements, size_t size);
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
struct tensor *tensor_clone(struct tensor *src);
struct tensor *tensor_copy(struct tensor *src);
struct tensor *tensor_copy_to(struct tensor *src, struct tensor *dst);
struct tensor *tensor_wrap(float *block, size_t size, size_t ndims, size_t *dims, size_t *strides);
struct tensor *tensor_free(struct tensor *t);
