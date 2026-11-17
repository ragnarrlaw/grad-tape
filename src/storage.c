#include "../include/lib.h"
#include "internal.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define FLAG_STORAGE_OWNED (1u << 0)	// (0000 0001)
#define FLAG_STORAGE_BORROWED (1u << 1) // (0000 0010)

size_t align_size(size_t alignment, size_t size);
float *block_alloc(size_t size);	  // allocate a contiguous zeroed out block of size size
void block_dealloc(float *ptr);		  // free the block pointed by ptr
void block_dealloc_no_op(float *ptr); // performs no freeing, used for wrapping

size_t align_size(size_t alignment, size_t size) { return ((size + alignment - 1) / alignment) * alignment; }

struct storage *storage_init(size_t n_elements) {
	CHECK_OR_RETURN_NULL(n_elements > 0, TENSOR_ERR_ARGUMENT, "number of elements must be greater than zero, given %zu", n_elements);

	float *block = NULL;
	struct storage *s = NULL;

	CHECK_OR_RETURN_NULL(SIZE_MAX / sizeof(float) >= n_elements, TENSOR_ERR_OVERFLOW, "size_t overflow for total size required for allocating storage");
	size_t size = align_size(ALIGNMENT_WIDTH, n_elements * sizeof(float));

	block = (float *)aligned_alloc(ALIGNMENT_WIDTH, size);
	CHECK_OR_GOTO(block != NULL, cleanup, TENSOR_ERR_ALLOC, "memory allocation failure, cannot allocate %zu bytes with alignment %d", size, ALIGNMENT_WIDTH);

	s = (struct storage *)calloc(1, sizeof(struct storage));
	CHECK_OR_GOTO(s != NULL, cleanup, TENSOR_ERR_ALLOC, "memory allocation failure, cannot allocate %zu bytes", sizeof(struct storage));

	s->block_ptr = block;
	s->n_elements = n_elements;
	s->size = size;
	s->flags = FLAG_STORAGE_OWNED;
	atomic_init(&s->refs, 1);
	s->alloc_fn = block_alloc;
	s->dealloc_fn = block_dealloc;
	return s;

cleanup:
	free(s);
	free(block);
	return NULL;
}

struct storage *storage_wrap(float *ptr, size_t n_elements, size_t total_size) {
	CHECK_OR_RETURN_NULL(ptr != NULL, TENSOR_ERR_ARGUMENT, "block pointer is set to NULL");
	CHECK_OR_RETURN_NULL(n_elements > 0, TENSOR_ERR_ARGUMENT, "number of elements set to zero");
	CHECK_OR_RETURN_NULL(total_size > 0, TENSOR_ERR_ARGUMENT, "total size of the block must be greater than zero");

	struct storage *s;
	s = (struct storage *)calloc(1, sizeof(struct storage));
	CHECK_OR_GOTO(s != NULL, cleanup, TENSOR_ERR_ALLOC, "memory allocation failure, cannot allocate %zu bytes", sizeof(struct storage));

	s->flags = FLAG_STORAGE_BORROWED;
	s->n_elements = n_elements;
	s->size = total_size;
	atomic_init(&s->refs, 1);
	s->block_ptr = ptr;
	s->alloc_fn = block_alloc;
	s->dealloc_fn = block_dealloc_no_op;
	return s;

cleanup:
	free(s);
	return NULL;
}

struct storage *storage_retain(struct storage *s) {
	INTERNAL_ASSERT(s != NULL, "storage pointer is set to NULL");
	atomic_fetch_add(&s->refs, 1);
	return s;
}

void storage_release(struct storage *s) {
	if (!s)
		return;
	int prev = atomic_fetch_sub(&s->refs, 1);
	INTERNAL_ASSERT(prev >= 1, "use-after-free detected, storage release called on already freed up memory");
	if (prev == 1) {
		s->dealloc_fn(s->block_ptr);
		free(s);
	}
}

float *block_alloc(size_t size) {
	INTERNAL_ASSERT(size > 0, "block allocation size must be greater than zero, given %zu", size);
	return (float *)aligned_alloc(ALIGNMENT_WIDTH, align_size(ALIGNMENT_WIDTH, size));
}

void block_dealloc(float *ptr) { free(ptr); }

void block_dealloc_no_op(float *ptr) {}
