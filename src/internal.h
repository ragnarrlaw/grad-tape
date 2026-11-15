#ifndef INTERNAL_H
#define INTERNAL_H

#include "../include/lib.h"
#include <stdatomic.h>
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

#if defined(__GNUC__) || defined(__clang__)
#define TENSOR_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define TENSOR_UNLIKELY(x) (x)
#endif

#define CHECK_OR_RETURN(cond, status, ...)                                                                                                                                                             \
	do {                                                                                                                                                                                               \
		if (TENSOR_UNLIKELY(!(cond))) {                                                                                                                                                                \
			tensor_error_report((status), __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                  \
			return;                                                                                                                                                                                    \
		}                                                                                                                                                                                              \
	} while (0)

#define CHECK_OR_RETURN_VALUE(cond, status, return_value, ...)                                                                                                                                         \
	do {                                                                                                                                                                                               \
		if (TENSOR_UNLIKELY(!(cond))) {                                                                                                                                                                \
			tensor_error_report((status), __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                  \
			return return_value;                                                                                                                                                                       \
		}                                                                                                                                                                                              \
	} while (0)

#define SET_ERROR(status, ...)                                                                                                                                                                         \
	do {                                                                                                                                                                                               \
		tensor_error_report((status), __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                      \
	} while (0)

#define SET_ERROR_AND_RETURN_STATUS(status, ...)                                                                                                                                                       \
	do {                                                                                                                                                                                               \
		tensor_error_report((status), __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                      \
		return status;                                                                                                                                                                                 \
	} while (0)

#define SET_ERROR_AND_RETURN_VALUE(status, return_value, ...)                                                                                                                                          \
	do {                                                                                                                                                                                               \
		tensor_error_report((status), __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                      \
		return return_value;                                                                                                                                                                           \
	} while (0)

#define CHECK_OR_RETURN_NULL(cond, status, ...)                                                                                                                                                        \
	do {                                                                                                                                                                                               \
		if (TENSOR_UNLIKELY(!(cond))) {                                                                                                                                                                \
			tensor_error_report((status), __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                  \
			return NULL;                                                                                                                                                                               \
		}                                                                                                                                                                                              \
	} while (0)

#define CHECK_OR_RETURN_STATUS(cond, status, ...)                                                                                                                                                      \
	do {                                                                                                                                                                                               \
		if (TENSOR_UNLIKELY(!(cond))) {                                                                                                                                                                \
			enum tensor_status tensor_status_ = (status);                                                                                                                                              \
			tensor_error_report(tensor_status_, __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                            \
			return tensor_status_;                                                                                                                                                                     \
		}                                                                                                                                                                                              \
	} while (0)

#define CHECK_OR_GOTO(cond, label, status, ...)                                                                                                                                                        \
	do {                                                                                                                                                                                               \
		if (!(cond)) {                                                                                                                                                                                 \
			tensor_error_report((status), __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                  \
			goto label;                                                                                                                                                                                \
		}                                                                                                                                                                                              \
	} while (0)

#define INTERNAL_ASSERT(cond, ...)                                                                                                                                                                     \
	do {                                                                                                                                                                                               \
		if (TENSOR_UNLIKELY(!(cond))) {                                                                                                                                                                \
			tensor_error_report(TENSOR_ERR_INTERNAL, __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                       \
			tensor_error_handler_print(tensor_last_error());                                                                                                                                           \
			abort();                                                                                                                                                                                   \
		}                                                                                                                                                                                              \
	} while (0)

#endif // !INTERNAL_H
