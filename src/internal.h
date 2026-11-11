#ifndef INTERNAL_H
#define INTERNAL_H

#include "../include/lib.h"
#include <stdlib.h>

#define ALIGNMENT_WIDTH 32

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

struct storage *storage_init(size_t size);
struct storage *storage_wrap(float *ptr, size_t n_elements, size_t size);
struct storage *storage_retain(struct storage *s);
void storage_release(struct storage *s);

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

void tensor_error_report(enum tensor_status, const char *file, int line, const char *func, const char *fmt, ...) __attribute__((format(printf, 5, 6)));

#define CHECK_OR_RETURN_NULL(cond, status, ...)                                                                                                                                                        \
	do {                                                                                                                                                                                               \
		if (!(cond)) {                                                                                                                                                                                 \
			tensor_error_report((status), __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                  \
			return NULL;                                                                                                                                                                               \
		}                                                                                                                                                                                              \
		while (0)

#define CHECK_OR_RETURN_STATUS(cond, status, ...)                                                                                                                                                      \
	do {                                                                                                                                                                                               \
		if (!(cond)) {                                                                                                                                                                                 \
			tensor_error_report((status), __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                  \
			return status;                                                                                                                                                                             \
		}                                                                                                                                                                                              \
		while (0)

#define INTERNAL_ASSERT(cond, ...)                                                                                                                                                                     \
	do {                                                                                                                                                                                               \
		if (!(cond)) {                                                                                                                                                                                 \
			tensor_error_report(TENSOR_ERR_INTERNAL, __FILE, __LINE__, __func__, __VA_ARGS__);                                                                                                         \
			abort();                                                                                                                                                                                   \
		}                                                                                                                                                                                              \
	} while (0)

#endif // !INTERNAL_H
