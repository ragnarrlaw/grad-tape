#include "../include/lib.h"

#include <assert.h>

#include <stddef.h>
#include <stdlib.h>

#define FLAG_STORAGE_OWNED (1u << 0)	// 0x01 (0000 0001)
#define FLAG_STORAGE_BORROWED (1u << 1) // 0x01 (0000 0010)

size_t align(size_t alignment, size_t size);
float *block_alloc(size_t size);	  // allocate a contiguous zeroed out block of size size
void block_dealloc(float *ptr);		  // free the block pointed by ptr
void block_dealloc_no_op(float *ptr); // performs no freeing, used for wrapping

size_t align(size_t alignment, size_t size) { return (size + (alignment - 1) / alignment) * alignment; }

struct storage *storage_init(size_t n_elements) {
	assert(n_elements && "number of elements set to zero");
	size_t size = align(ALIGNMENT_WIDTH, n_elements * sizeof(float));
	float *block = (float *)aligned_alloc(ALIGNMENT_WIDTH, size);
	if (!block) {
		return NULL;
	}
	struct storage *s = (struct storage *)calloc(1, sizeof(struct storage));
	if (!s) {
		free(block);
		return NULL;
	}
	s->block_ptr = block;
	s->n_elements = n_elements;
	s->size = size;
	s->flags = FLAG_STORAGE_OWNED;
	atomic_init(&s->refs, 1);
	s->alloc_fn = block_alloc;
	s->dealloc_fn = block_dealloc;
	return s;
}

struct storage *storage_wrap(float *ptr, size_t n_elements, size_t total_size) {
	assert(ptr && "block pointer set to NULL");
	assert(n_elements && "number of elements set to zero");
	assert(total_size && "total set to zero");
	struct storage *s = (struct storage *)calloc(1, sizeof(struct storage));
	if (!s) {
		return NULL;
	}
	s->flags = FLAG_STORAGE_BORROWED;
	s->n_elements = n_elements;
	s->size = total_size;
	atomic_init(&s->refs, 1);
	s->block_ptr = ptr;
	s->alloc_fn = block_alloc;
	s->dealloc_fn = block_dealloc_no_op;
	return s;
}

struct storage *storage_retain(struct storage *s) {
	assert(s && "storage is set to NULL");
	atomic_fetch_add(&s->refs, 1);
	return s;
}

void storage_release(struct storage *s) {
	assert(s && "storage pointer set to NULL");
	int prev = atomic_fetch_sub(&s->refs, 1);
	if (prev == 1) {
		s->dealloc_fn(s->block_ptr);
		free(s);
	}
}

float *block_alloc(size_t size) { return (float *)aligned_alloc(ALIGNMENT_WIDTH, align(ALIGNMENT_WIDTH, size)); }

void block_free(float *ptr) {
	if (!ptr)
		free(ptr);
}

void block_dealloc_no_op(float *ptr) {}
