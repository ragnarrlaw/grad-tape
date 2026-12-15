#ifndef LIB_H
#define LIB_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define MAX_DIMS 8
#define MAX_NUMBER_OF_INPUTS_PER_NODE 4
#define TENSOR_ERROR_MESSAGE_LENGTH 1024
#define PARAMETER_NAME_LENGTH 256

struct rand_state;
struct storage;
struct tensor;
struct tensor_slice_range;
struct tape;
struct node;
struct tensor_error;
struct tensor_info;
struct model;
struct gradient_check_config;
struct gradient_check_report;

struct rand_state *rng_from_seed(uint64_t seed);
struct rand_state *rng_from_entropy(void);
void rng_free(struct rand_state *ptr);
uint64_t rng_next_u64(struct rand_state *r);
uint32_t rng_next_u32(struct rand_state *r);
float rng_next_f32(struct rand_state *r);
uint32_t rng_uniform_int(struct rand_state *r, uint32_t n);
void rng_normal_f32(struct rand_state *r, float mean, float stddev, float *out_1, float *out_2);
void rng_linear_block_fill_uniform_f32(struct rand_state *r, float *dst, size_t n, float a, float b);
void rng_linear_block_fill_normal_f32(struct rand_state *r, float *dst, size_t n, float mean, float stddev);
void rng_shuffle_float_array(struct rand_state *r, float *arr, size_t n);
void rng_shuffle_i64_array(struct rand_state *r, int64_t *arr, size_t n);
void rng_shuffle_double_array(struct rand_state *r, double *arr, size_t n);
void rng_shuffle_i32_array(struct rand_state *r, int32_t *arr, size_t n);

enum tensor_unary_op_type {
	TENSOR_UNARY_OP_SQUARE,
	TENSOR_UNARY_OP_SIGMOID,
	TENSOR_UNARY_OP_TANH,
	TENSOR_UNARY_OP_RELU,
};

enum tensor_binary_op_type {
	TENSOR_BINARY_OP_ADD,
	TENSOR_BINARY_OP_SUB,
	TENSOR_BINARY_OP_MUL,
	TENSOR_BINARY_OP_DIV,
	TENSOR_BINARY_OP_MAXIMUM,
	TENSOR_BINARY_OP_MINIMUM,
};

enum tensor_data_type {
	DATA_TYPE_FLOAT32 = 0, /* a calloc'd tensor struct defaults to float32 */
	DATA_TYPE_INT64,
	DATA_TYPE_UINT8,
	// the following types come later:
	// DATA_TYPE_FLOAT64 — double-precision gradient checks (v1.1.0)
	// DATA_TYPE_FLOAT16 / DATA_TYPE_BFLOAT16 — GPU, mixed precision (v2.0.0)
	// DATA_TYPE_INT8, DATA_TYPE_INT4 (packed) — quantized inference */
};

enum tensor_status {
	TENSOR_OK = 0,				/* success: always 0, so `if (status)` means "failed" */
	TENSOR_ERR_ARGUMENT,		/* a bad value: NULL pointer, ndims 0 or > MAX_DIMS, a zero dim, min >= max */
	TENSOR_ERR_SHAPE,			/* shapes don't fit: can't broadcast, `out` is the wrong shape, matmul inner dims differ */
	TENSOR_ERR_LAYOUT,			/* shapes are fine, but the memory layout isn't allowed: writing into an expanded view, out overlaps an input, a view reaching outside its storage */
	TENSOR_ERR_OVERFLOW,		/* a size calculation doesn't fit in size_t */
	TENSOR_ERR_ALLOC,			/* malloc / aligned_alloc returned NULL */
	TENSOR_ERR_IO,				/* a file couldn't be opened or read */
	TENSOR_ERR_NOT_IMPLEMENTED, /* a stub, so calling it fails loudly instead of doing nothing */
	TENSOR_ERR_DTYPE,			/* data type errors */
	TENSOR_ERR_FORMAT,			/* for any format related errors in IO */
	TENSOR_ERR_VALUE,			/* for any value related errors in IO */
	TENSOR_ERR_RANGE,			/* for any numerical range issues - if a value doesn't fit another type in casting return this */
	TENSOR_ERR_INTERNAL,		/* a bug inside the library (used by INTERNAL_ASSERT just before it aborts) */
};

struct tensor_info {
	const void *data_ptr;
	enum tensor_data_type dtype;
	size_t n_elements;
	size_t ndims;
	size_t dims[MAX_DIMS];
	size_t strides[MAX_DIMS];
	bool is_contiguous;
	bool is_view;
};

struct tensor_slice_range {
	size_t start;
	size_t end;
	size_t step;
};

struct tensor_error {
	enum tensor_status status;
	const char *file;
	const char *func;
	size_t line;
	char message[TENSOR_ERROR_MESSAGE_LENGTH];
};

struct gradient_check_config {
	double eps;	 // finite-difference step
	double rtol; // relative tolerance
	double atol; // absolute tolerance
};

struct gradient_check_report {
	bool passed;
	bool had_non_finite; // true if any analytical or numerical grad was NaN/Inf

	size_t n_checked; // total scalar elements tested across all params
	size_t n_failed;  // how many elements exceeded tolerance

	double max_abs_err; // largest |analytical - numerical| seen
	double max_rel_err; // largest relative error seen

	// worst-offending element (pinpoints the exact broken layer/tensor)
	size_t worst_param_idx;						  // index into param_store
	char worst_param_name[PARAMETER_NAME_LENGTH]; // optional, if param_store tracks names (NULL otherwise)
	size_t worst_elem_idx;						  // flat element offset inside that parameter tensor
	double worst_analytical;					  // what tape_backward computed
	double worst_numerical;						  // what (L(w+eps) - L(w-eps)) / (2*eps) computed
};

typedef void (*tensor_error_handler_fn)(const struct tensor_error *error);

const struct tensor_error *tensor_last_error(void);
void tensor_clear_error(void);
void tensor_set_error_handler(tensor_error_handler_fn handler);
void tensor_error_handler_print(const struct tensor_error *error);
const char *tensor_status_name(enum tensor_status status);

struct tape *tape_init(size_t capacity);
void tape_reset(struct tape *t);
void tape_free(struct tape *t);
enum tensor_status tape_backward(struct tape *t, struct node *loss);

// a loss node op- every loss has this shape
typedef struct node *(*loss_op_fn)(struct tape *tape, struct node *prediction, struct node *target);

// "build one forward pass (which automatically builds the graph for the back pass) with its loss on this tape" - what training and the gradient checker call
typedef struct node *(*objective_fn)(void *ctx_obj, struct tape *tape);

struct model *model_init(enum tensor_data_type dtype);
void model_free(struct model *m);
enum tensor_status model_rollback(struct model *m, size_t mark);
struct node *model_add_parameter(struct model *m, const char *name, struct tensor *value); // model_add_parameter - takes ownership of value only on success, on failure the caller still owns it.
enum tensor_status model_datatype(const struct model *m, enum tensor_data_type *dtype);
size_t model_parameter_count(const struct model *m);
struct node *model_parameter_at(const struct model *m, size_t index); // for loops - zero-grad, SGD, the checker
enum tensor_status model_zero_grad(struct model *m);
enum tensor_status model_sgd_update(struct model *m, double learning_rate);
enum tensor_status model_save_safetensors(const struct model *m, const char *path);
enum tensor_status model_load_safetensors(struct model *m, const char *path);

enum tensor_status grad_check(struct model *m, objective_fn fn, void *ctx_obj_fn, const struct gradient_check_config *cfg, struct gradient_check_report *out);
void grad_check_report_status(const struct gradient_check_report *report);

enum tensor_status linear_init_param(struct model *m, struct rand_state *rs, size_t in, size_t out, const char *name, struct node **weight_out, struct node **bias_out);
struct node *linear_apply(struct tape *t, struct node *weight, struct node *bias, struct node *x);

struct node *node_init_input(struct tape *t, struct tensor *value);

const struct tensor *node_values(const struct node *n);
const struct tensor *node_gradients(const struct node *n);
bool node_requires_gradients(const struct node *n);
struct node *node_op_matmul(struct tape *t, struct node *a, struct node *b);
struct node *node_op_add(struct tape *t, struct node *a, struct node *b);
struct node *node_op_sub(struct tape *t, struct node *a, struct node *b);
struct node *node_op_mul(struct tape *t, struct node *a, struct node *b);
struct node *node_op_scale(struct tape *t, struct node *x, double scale);
struct node *node_op_tanh(struct tape *t, struct node *x);
struct node *node_op_relu(struct tape *t, struct node *x);
struct node *node_op_sigmoid(struct tape *t, struct node *x);
struct node *node_op_softmax(struct tape *t, struct node *x, size_t axis);
struct node *node_op_sum_all(struct tape *t, struct node *x);
struct node *node_op_softmax_cross_entropy_hard_labels(struct tape *t, struct node *logits, struct node *labels); /* labels -> int64 */
struct node *node_op_softmax_cross_entropy_soft_labels(struct tape *t, struct node *logits, struct node *targets);
struct node *node_op_mse(struct tape *t, struct node *y_hat, struct node *y); // y_hat is the prediction
enum tensor_status node_zero_grad(struct node *param);
enum tensor_status node_sgd_step(struct node *param, double learning_rate);

enum tensor_data_type tensor_dtype(const struct tensor *t);
size_t tensor_nelements(const struct tensor *t);
size_t tensor_ndims(const struct tensor *t);
const size_t *tensor_dims(const struct tensor *t);
const size_t *tensor_strides(const struct tensor *t);
enum tensor_status tensor_info(const struct tensor *t, struct tensor_info *out);
struct tensor *tensor_init(enum tensor_data_type dtype, const size_t ndims, const size_t *dims);
struct tensor *tensor_init_bias(enum tensor_data_type dtype, size_t n_outputs);
struct tensor *tensor_init_fill_f32(size_t ndims, const size_t *dims, float value);
struct tensor *tensor_init_fill_i64(size_t ndims, const size_t *dims, int64_t value);
struct tensor *tensor_init_fill_u8(size_t ndims, const size_t *dims, uint8_t value);
struct tensor *tensor_init_from_f32_array(size_t ndims, const size_t *dims, size_t arr_len, const float *arr);
struct tensor *tensor_init_from_i64_array(size_t ndims, const size_t *dims, size_t arr_len, const int64_t *arr);
struct tensor *tensor_init_from_u8_array(size_t ndims, const size_t *dims, size_t arr_len, const uint8_t *arr);
struct tensor *tensor_init_zero(enum tensor_data_type dtype, const size_t ndims, const size_t *dims);
struct tensor *tensor_init_one(enum tensor_data_type dtype, const size_t ndims, const size_t *dims);
struct tensor *tensor_init_eye(enum tensor_data_type dtype, const size_t ndims, const size_t *dims);
struct tensor *tensor_init_rand_uniform_f32(struct rand_state *rs, size_t ndims, const size_t *dims, float min, float max);
struct tensor *tensor_init_rand_normal_f32(struct rand_state *rs, size_t ndims, const size_t *dims, float mean, float stddev);
struct tensor *tensor_init_rand_kaiming_uniform_f32(struct rand_state *rs, size_t ndims, const size_t *dims);
struct tensor *tensor_init_rand_kaiming_normal_f32(struct rand_state *rs, size_t ndims, const size_t *dims);
struct tensor *tensor_init_rand_glorot_uniform_f32(struct rand_state *rs, size_t ndims, const size_t *dims);
struct tensor *tensor_init_rand_glorot_normal_f32(struct rand_state *rs, size_t ndims, const size_t *dims);
struct tensor *tensor_init_range_i64(int64_t start, int64_t end, int64_t step);
struct tensor *tensor_init_randperm_i64(struct rand_state *rs, size_t n);
struct tensor *tensor_clone(const struct tensor *src);
struct tensor *tensor_copy(const struct tensor *src);
struct tensor *tensor_wrap(enum tensor_data_type dtype, void *block, size_t size_in_bytes, size_t ndims, const size_t *dims, const size_t *strides);
enum tensor_status tensor_fill_in_place_f32(struct tensor *t, float value);
enum tensor_status tensor_fill_in_place_i64(struct tensor *t, int64_t value);
enum tensor_status tensor_fill_in_place_u8(struct tensor *t, uint8_t value);
enum tensor_status tensor_fill_zero_in_place(struct tensor *t);
enum tensor_status tensor_fill_one_in_place(struct tensor *t);
enum tensor_status tensor_copy_to(const struct tensor *src, struct tensor *dst);
void tensor_free(struct tensor *t);

enum tensor_status tensor_add(const struct tensor *a, const struct tensor *b, struct tensor *out);
enum tensor_status tensor_sub(const struct tensor *a, const struct tensor *b, struct tensor *out);
enum tensor_status tensor_mul(const struct tensor *a, const struct tensor *b, struct tensor *out);
enum tensor_status tensor_div(const struct tensor *a, const struct tensor *b, struct tensor *out);
enum tensor_status tensor_maximum(const struct tensor *a, const struct tensor *b, struct tensor *out);
enum tensor_status tensor_minimum(const struct tensor *a, const struct tensor *b, struct tensor *out);
enum tensor_status tensor_binary_op(const struct tensor *a, const struct tensor *b, struct tensor *out, enum tensor_binary_op_type op);

enum tensor_status tensor_unary_op(const struct tensor *a, struct tensor *out, enum tensor_unary_op_type op);

enum tensor_status tensor_scalar_op_f32(const struct tensor *a, struct tensor *out, float scalar, enum tensor_binary_op_type op);
enum tensor_status tensor_scalar_op_i64(const struct tensor *a, struct tensor *out, int64_t scalar, enum tensor_binary_op_type op);

struct tensor *tensor_sum_along_axis(const struct tensor *a, size_t axis);
enum tensor_status tensor_sum_along_axis_and_add_to(const struct tensor *src, size_t axis, struct tensor *dst);

enum tensor_status tensor_get_flat_f32(const struct tensor *t, size_t flat_index, float *value_out);
enum tensor_status tensor_set_flat_f32(struct tensor *t, size_t flat_index, float value);
enum tensor_status tensor_get_flat_i64(const struct tensor *t, size_t flat_index, int64_t *value_out);
enum tensor_status tensor_set_flat_i64(struct tensor *t, size_t flat_index, int64_t value);
enum tensor_status tensor_get_flat_u8(const struct tensor *t, size_t flat_index, uint8_t *value_out);
enum tensor_status tensor_set_flat_u8(struct tensor *t, size_t flat_index, uint8_t value);

enum tensor_status tensor_get_flat_as_f64(const struct tensor *t, size_t flat_index, double *value_out);
enum tensor_status tensor_set_flat_from_f64(struct tensor *t, size_t flat_index, double value);

enum tensor_status tensor_matmul(const struct tensor *a, const struct tensor *b, struct tensor *out);

// axis_order take the INDICES of the dimensions to swap -> [0, 1, 2, 3, 4, 5, 6, 7] -> [0, 3, 1, 5, 4, 2, 6, 7]
struct tensor *tensor_permutate(const struct tensor *src, size_t n_dims, size_t axis_order[MAX_DIMS]);
// axis_to_swap and axis_to_swap_with take the INDICES of the dimensions to swap
struct tensor *tensor_swapaxes(const struct tensor *src, size_t axis_to_swap, size_t axis_to_swap_with);

enum tensor_status tensor_item_f32(const struct tensor *src, float *value);	  // return the value of a [1, 1] - single element tensor
enum tensor_status tensor_item_i64(const struct tensor *src, int64_t *value); // return the value of a [1, 1] - single element tensor
enum tensor_status tensor_item_u8(const struct tensor *src, uint8_t *value);  // return the value of a [1, 1] - single element tensor

enum tensor_status tensor_matmul_add_to(const struct tensor *a, const struct tensor *b, struct tensor *out);
enum tensor_status tensor_sum_over_broadcast_axes_add_to(const struct tensor *src, struct tensor *broadcasted);
enum tensor_status tensor_sum_over_broadcast_axes_scale_add_to(const struct tensor *src, double scale, struct tensor *dst);
enum tensor_status tensor_mul_add_to(const struct tensor *a, const struct tensor *b, struct tensor *out);
enum tensor_status tensor_sum_all(const struct tensor *src, struct tensor *out);
enum tensor_status tensor_sigmoid(const struct tensor *src, struct tensor *out);
enum tensor_status tensor_sigmoid_backward_add_to(const struct tensor *output, const struct tensor *grad_out, struct tensor *grad_in);
enum tensor_status tensor_relu(const struct tensor *src, struct tensor *out);
enum tensor_status tensor_relu_backward_add_to(const struct tensor *input, const struct tensor *grad_out, struct tensor *grad_in); // grad_out means the gradient coming in, the grad_in means what we calculate to send back
enum tensor_status tensor_tanh(const struct tensor *src, struct tensor *out);
enum tensor_status tensor_tanh_backward_add_to(const struct tensor *output, const struct tensor *grad_out, struct tensor *grad_in); // grad_out means the gradient coming in, the grad_in means what we calculate to send back
enum tensor_status tensor_mse(const struct tensor *pred, const struct tensor *target, struct tensor *loss_out);
enum tensor_status tensor_mse_backward_add_to(const struct tensor *input, const struct tensor *target, const struct tensor *grad_out, struct tensor *grad_in);

enum tensor_status tensor_softmax(const struct tensor *logits, size_t axis, struct tensor *out);
enum tensor_status tensor_softmax_backward_add_to(const struct tensor *probabilities, size_t axis, const struct tensor *grad_out, struct tensor *grad_in);

enum tensor_status tensor_softmax_cross_entropy_hard_labels(const struct tensor *logits, const struct tensor *labels, struct tensor *loss_out, struct tensor *probabilities_saved);						   /* labels -> int64 */
enum tensor_status tensor_softmax_cross_entropy_hard_labels_backward_add_to(const struct tensor *probabilities_saved, const struct tensor *labels, const struct tensor *grad_out, struct tensor *grad_in); /* labels -> int64 */
enum tensor_status tensor_softmax_cross_entropy_soft_labels(const struct tensor *logits, const struct tensor *targets, struct tensor *loss_out, struct tensor *probabilities_saved);
enum tensor_status tensor_softmax_cross_entropy_soft_labels_backward_add_to(const struct tensor *probabilities_saved, const struct tensor *targets, const struct tensor *grad_out, struct tensor *grad_in);

enum tensor_status tensor_argmax_along_axis(const struct tensor *src, size_t axis, struct tensor *out); /* out -> int64 */
enum tensor_status tensor_argmax_global(const struct tensor *src, size_t *index_out);

enum tensor_status tensor_sgd_update(const struct tensor *grad, double learning_rate, struct tensor *param);

enum tensor_status tensor_one_hot_encode(const struct tensor *labels, struct tensor *out); /* labels -> int64 */

struct tensor *tensor_view(const struct tensor *src, size_t offset, const size_t ndims, const size_t *dims, const size_t *strides);
struct tensor *tensor_reshape(const struct tensor *a, const size_t ndims, const size_t *dims);
struct tensor *tensor_transpose(const struct tensor *src);
struct tensor *tensor_flatten(const struct tensor *a, size_t start_from_dim);
struct tensor *tensor_slice(const struct tensor *src, size_t n_ranges, const struct tensor_slice_range *ranges);
struct tensor *tensor_slice_dim(const struct tensor *src, const size_t dim_to_slice, const size_t start, const size_t end, const size_t step);
struct tensor *tensor_expand(const struct tensor *src, size_t ndims, const size_t *dims);
enum tensor_status compute_broadcast_tensor_shape(const struct tensor *a, const struct tensor *b, size_t *out_ndims, size_t *out_dims);

// out[i, ...] = src[indices[i], ...]   along dimension `dim`
enum tensor_status tensor_index_select(const struct tensor *src, size_t dim, const struct tensor *indices, struct tensor *out); /* indices -> int64 */

// counts how many positions in two tensors hold the same value
enum tensor_status tensor_count_equal(const struct tensor *a, const struct tensor *b, size_t *count_out);

enum tensor_status tensor_cast(const struct tensor *from, struct tensor *to);
enum tensor_status tensor_cast_affine(const struct tensor *from, double scale, double offset, struct tensor *to);

void tensor_print(const struct tensor *t, const char *label);
void tensor_info_print(const struct tensor_info *info);

// numpy save tensor formats - only v1.0.0 is supported
enum tensor_status tensor_save_npy(const struct tensor *t, const char *path);
struct tensor *tensor_load_npy(const char *path);

#endif // !LIB_H
