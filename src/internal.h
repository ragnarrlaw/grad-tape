#ifndef INTERNAL_H
#define INTERNAL_H

#include "lib.h"
#include <stdatomic.h>
#include <stddef.h>
#include <stdlib.h>

// odometer extraction - one computes the index other advances the index
bool tensor_index_advance(const size_t ndims, const size_t *dims, size_t *idx);
size_t tensor_index_to_offset(const size_t ndims, const size_t *strides, const size_t *idx);
enum tensor_status tensor_calculate_total_elements(const size_t ndims, const size_t *dims, size_t *n_elements);

#define ALIGNMENT_WIDTH 32

typedef uint8_t storage_flag;
typedef void *(*block_alloc_fn)(size_t size);
typedef void (*block_dealloc_fn)(void *ptr);

struct storage {
	void *block_ptr;
	size_t size_in_bytes; // total size(IN BYTES) of the allocated block
	atomic_int refs;
	storage_flag flags;
	block_alloc_fn alloc_fn;
	block_dealloc_fn dealloc_fn;
};

struct storage *storage_init(size_t size_in_bytes);
struct storage *storage_wrap(void *ptr, size_t size_in_bytes);
struct storage *storage_retain(struct storage *s);
void storage_release(struct storage *s);

typedef uint8_t tensor_flag;

struct tensor {
	struct storage *st;
	void *data_ptr;
	enum tensor_data_type dtype;
	size_t n_elements;
	size_t ndims;
	size_t dims[MAX_DIMS];
	size_t strides[MAX_DIMS];
	tensor_flag flags;
};

/* asserts dtype == FLOAT32 and returns a pointer by casting data_ptr to the correct data type */
float *tensor_f32(const struct tensor *t);
/* asserts dtype == INT64 and returns a pointer by casting data_ptr to the correct data type */
int64_t *tensor_i64(const struct tensor *t);
/* asserts dtype == UINT8 and returns a pointer by casting data_ptr to the correct data type */
uint8_t *tensor_u8(const struct tensor *t);
/* find the corresponding size value of a data type */
size_t tensor_data_type_size(enum tensor_data_type type);
/* find whether a tensor has a float data type */
bool tensor_data_type_is_floating(enum tensor_data_type type);
/* find whether a tensor has an integer data type */
bool tensor_data_type_is_signed_integer(enum tensor_data_type type);
/* find whether a tensor has an unsigned integer data type */
bool tensor_data_type_is_unsigned_integer(enum tensor_data_type type);

const char *tensor_dtype_to_char(enum tensor_data_type dtype);

void tensor_error_report(enum tensor_status, const char *file, size_t line, const char *func, const char *fmt, ...) __attribute__((format(printf, 5, 6)));

enum node_operation {
	NODE_OP_LEAF = 0, // for any node without parents
	NODE_OP_ADD,
	NODE_OP_SUB,
	NODE_OP_MUL,
	NODE_OP_SCALE,
	NODE_OP_MATMUL,
	NODE_OP_RELU,
	NODE_OP_TANH,
	NODE_OP_SIGMOID,
	NODE_OP_SUM_ALL,
	NODE_OP_MSE,
	NODE_OP_SOFTMAX,
	NODE_OP_SOFTMAX_CE_HARD_LABELS,
	NODE_OP_SOFTMAX_CE_SOFT_LABELS,
};

union node_op_settings {
	struct {
		double factor;
	} scale;
	struct {
		int64_t axis;
	} reduce;
	struct {
		int64_t axis;
	} softmax;
	struct {
		int64_t stride[2], padding[2];
	} conv2d;
};

struct node {
	struct tensor *value;
	struct tensor *gradient;
	struct node *parents[MAX_NUMBER_OF_INPUTS_PER_NODE];
	size_t input_count;
	bool requires_grad;
	enum node_operation op;
	struct tensor *saved;
	union node_op_settings node_op_settings;
};

/** only tape and the model are the sole owners of the nodes, to avoid double free scenarios these constructors and destructor kept private */
struct node *node_init_param(struct tensor *value);
struct node *node_init(void);
void node_free(struct node *n);

struct tape {
	struct node **list;
	size_t length;
	size_t capacity;
};

// only tape and the model are the sole owners of the nodes, to avoid double free scenarios this constructor is kept private
enum tensor_status tape_add_node(struct tape *t, struct node *n);

enum tensor_status compute_matmul_shape(const struct tensor *a, const struct tensor *b, size_t *out_ndims, size_t *out_dims);

// this tracks a single parameter with a name, a pointer to it's nodes and it's index on the list of parameters list in the model
struct parameter_entry {
	struct node *parameter;
	char name[PARAMETER_NAME_LENGTH];
};

struct model {
	enum tensor_data_type dtype;
	struct parameter_entry *parameters; // every parameter, in order of creation, the model owns them - freed when the model is freed
	size_t parameter_count;
	size_t parameter_capacity;
};

enum tensor_status load_safetensors(struct model *m, const char *path);
enum tensor_status save_safetensors(const struct model *m, const char *path);

#if defined(__GNUC__) || defined(__clang__)
#define TENSOR_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define TENSOR_UNLIKELY(x) (x)
#endif

#define CHECK_OR_RETURN(cond, status, ...)                                                                                                                                                                                                                                                                                                                                                                                                                                                                         \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		if (TENSOR_UNLIKELY(!(cond))) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
			tensor_error_report((status), __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                                                                                                                                                                                                                                                                                                                              \
			return;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
	} while (0)

#define CHECK_OR_RETURN_VALUE(cond, status, return_value, ...)                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		if (TENSOR_UNLIKELY(!(cond))) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
			tensor_error_report((status), __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                                                                                                                                                                                                                                                                                                                              \
			return return_value;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
	} while (0)

#define SET_ERROR(status, ...)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		tensor_error_report((status), __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                                                                                                                                                                                                                                                                                                                                  \
	} while (0)

#define SET_ERROR_AND_RETURN_STATUS(status, ...)                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		tensor_error_report((status), __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                                                                                                                                                                                                                                                                                                                                  \
		return status;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             \
	} while (0)

#define SET_ERROR_AND_RETURN_VALUE(status, return_value, ...)                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		tensor_error_report((status), __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                                                                                                                                                                                                                                                                                                                                  \
		return return_value;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
	} while (0)

#define CHECK_OR_RETURN_NULL(cond, status, ...)                                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		if (TENSOR_UNLIKELY(!(cond))) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
			tensor_error_report((status), __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                                                                                                                                                                                                                                                                                                                              \
			return NULL;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
	} while (0)

#define CHECK_OR_RETURN_STATUS(cond, status, ...)                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		if (TENSOR_UNLIKELY(!(cond))) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
			enum tensor_status tensor_status_ = (status);                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
			tensor_error_report(tensor_status_, __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                                                                                                                                                                                                                                                                                                                        \
			return tensor_status_;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
	} while (0)

#define CHECK_OR_GOTO(cond, label, status, ...)                                                                                                                                                                                                                                                                                                                                                                                                                                                                    \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		if (!(cond)) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             \
			tensor_error_report((status), __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                                                                                                                                                                                                                                                                                                                              \
			goto label;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
	} while (0)

#define INTERNAL_ASSERT(cond, ...)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		if (TENSOR_UNLIKELY(!(cond))) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                            \
			tensor_error_report(TENSOR_ERR_INTERNAL, __FILE__, __LINE__, __func__, __VA_ARGS__);                                                                                                                                                                                                                                                                                                                                                                                                                   \
			tensor_error_handler_print(tensor_last_error());                                                                                                                                                                                                                                                                                                                                                                                                                                                       \
			abort();                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
	} while (0)

#endif // !INTERNAL_H
