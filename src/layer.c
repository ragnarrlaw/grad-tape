#include "internal.h"
#include "lib.h"
#include <stdio.h>
#include <string.h>

#define LINEAR_NDIMS 2

enum tensor_status linear_init_param(struct model *m, struct rand_state *rs, size_t in, size_t out, const char *name, struct node **weight_out, struct node **bias_out) {
	CHECK_OR_RETURN_STATUS(m != NULL, TENSOR_ERR_ARGUMENT, "input model is set to NULL");
	CHECK_OR_RETURN_STATUS(rs != NULL, TENSOR_ERR_ARGUMENT, "input random number generator is set to NULL");
	CHECK_OR_RETURN_STATUS(name != NULL, TENSOR_ERR_ARGUMENT, "input name is set to NULL");
	CHECK_OR_RETURN_STATUS(strlen(name) > 0 && strlen(name) < PARAMETER_NAME_LENGTH, TENSOR_ERR_ARGUMENT, "parameter name must be 1 to %d characters long, got %zu", PARAMETER_NAME_LENGTH - 1, strlen(name));
	CHECK_OR_RETURN_STATUS(in > 0, TENSOR_ERR_ARGUMENT, "input input features must be greater than zero");
	CHECK_OR_RETURN_STATUS(out > 0, TENSOR_ERR_ARGUMENT, "input output features must be greater than zero");
	CHECK_OR_RETURN_STATUS(weight_out != NULL, TENSOR_ERR_ARGUMENT, "input weight out node is set to NULL");
	CHECK_OR_RETURN_STATUS(bias_out != NULL, TENSOR_ERR_ARGUMENT, "input bias out node is set to NULL");

	char weight_name[PARAMETER_NAME_LENGTH];
	const int w_written = snprintf(weight_name, sizeof(weight_name), "%s.weight", name);
	CHECK_OR_RETURN_STATUS(w_written > 0 && (size_t)w_written < sizeof(weight_name), TENSOR_ERR_ARGUMENT, "layer name '%s' is too long", name);
	char bias_name[PARAMETER_NAME_LENGTH];
	const int b_written = snprintf(bias_name, sizeof(bias_name), "%s.bias", name);
	CHECK_OR_RETURN_STATUS(b_written > 0 && (size_t)b_written < sizeof(bias_name), TENSOR_ERR_ARGUMENT, "layer name '%s' is too long", name);

	struct tensor *w = NULL;
	size_t w_dims[LINEAR_NDIMS] = {in, out};
	struct tensor *b = NULL;
	size_t b_dims[LINEAR_NDIMS] = {1, out};

	switch (m->dtype) {
	case DATA_TYPE_FLOAT32: {
		w = tensor_init_rand_kaiming_normal_f32(rs, LINEAR_NDIMS, w_dims);
		if (w == NULL) {
			return tensor_last_error()->status;
		}
		b = tensor_init_zero(DATA_TYPE_FLOAT32, LINEAR_NDIMS, b_dims);
		if (b == NULL) {
			tensor_free(w);
			return tensor_last_error()->status;
		}
	}; break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "datatype is not known, got: %d", (int)m->dtype);
	}

	// make a check point before you add parameters incase there is potential intermediate failure on initialization
	const size_t mark = m->parameter_count;

	struct node *n_w = model_add_parameter(m, weight_name, w);
	if (n_w == NULL) {
		tensor_free(w);
		tensor_free(b);
		return tensor_last_error()->status;
	}

	struct node *n_b = model_add_parameter(m, bias_name, b);
	if (n_b == NULL) {
		model_rollback(m, mark);
		tensor_free(b);
		return tensor_last_error()->status;
	}
	*weight_out = n_w;
	*bias_out = n_b;
	return TENSOR_OK;
}

struct node *linear_apply(struct tape *t, struct node *weight, struct node *bias, struct node *x) {
	CHECK_OR_RETURN_NULL(t != NULL, TENSOR_ERR_ARGUMENT, "input tape is set to NULL");
	CHECK_OR_RETURN_NULL(weight != NULL, TENSOR_ERR_ARGUMENT, "input weight is set to NULL");
	CHECK_OR_RETURN_NULL(bias != NULL, TENSOR_ERR_ARGUMENT, "input bias is set to NULL");
	CHECK_OR_RETURN_NULL(weight->value != NULL, TENSOR_ERR_ARGUMENT, "input weight's value tensor is set to NULL");
	CHECK_OR_RETURN_NULL(bias->value != NULL, TENSOR_ERR_ARGUMENT, "input bias's value tensor is set to NULL");
	CHECK_OR_RETURN_NULL(x != NULL, TENSOR_ERR_ARGUMENT, "inputs for the linear layer is set to NULL");
	CHECK_OR_RETURN_NULL(weight->value->ndims == 2 && bias->value->ndims == 2 && weight->value->dims[weight->value->ndims - 1] == bias->value->dims[bias->value->ndims - 1], TENSOR_ERR_SHAPE, "mismatch between the weights dimensions and the bias dimensions, weight and bias must be 2 dimensional and weight must have [in, out] and bias must have [1, out] as dimensions");
	CHECK_OR_RETURN_NULL(bias->value->dims[0] == 1, TENSOR_ERR_SHAPE, "input bias contains a value tensor with batch dimension greater than one, the shape of bias should be [1, number of neurons], got: [%zu, %zu]", bias->value->dims[0], bias->value->dims[1]);
	CHECK_OR_RETURN_NULL(bias->value->dims[1] == weight->value->dims[1], TENSOR_ERR_SHAPE, "dimension mismatch, weight's value tensor out features don't match bias's value tensors out featueres, weights dims[1]: %zu, bias dims[1]: %zu", weight->value->dims[1], bias->value->dims[1]);
	struct node *im = node_op_matmul(t, x, weight);
	if (im == NULL) {
		return NULL;
	}
	return node_op_add(t, im, bias);
}

#ifdef TENSOR_CORE_TEST

#include "test.h"

static struct node *layer_test_input(struct tape *t, size_t rows, size_t cols, const float *values) {
	struct tensor *v = tensor_init_from_f32_array(2, (size_t[2]){rows, cols}, rows * cols, values);
	if (v == NULL) {
		return NULL;
	}
	struct node *n = node_init_input(t, v);
	if (n == NULL) {
		tensor_free(v);
	}
	return n;
}

static struct node *layer_test_param(struct model *m, const char *name, size_t rows, size_t cols, const float *values) {
	struct tensor *v = tensor_init_from_f32_array(2, (size_t[2]){rows, cols}, rows * cols, values);
	if (v == NULL) {
		return NULL;
	}
	struct node *p = model_add_parameter(m, name, v);
	if (p == NULL) {
		tensor_free(v);
	}
	return p;
}

/* ---- linear_init_param ---------------------------------------------------------------- */

static void test_linear_init_shapes_names_and_zero_bias(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	struct rand_state *rs = rng_from_seed(42);
	REQUIRE_NOT_NULL(m);
	REQUIRE_NOT_NULL(rs);
	struct node *w = NULL;
	struct node *b = NULL;

	ASSERT_STATUS(linear_init_param(m, rs, 4, 3, "fc", &w, &b), TENSOR_OK);
	REQUIRE_NOT_NULL(w);
	REQUIRE_NOT_NULL(b);
	ASSERT_EQ_SIZE_T(model_parameter_count(m), 2);
	ASSERT_EQ_SIZE_T(node_values(w)->ndims, 2);
	ASSERT_EQ_SIZE_T_ARRAY(node_values(w)->dims, ((size_t[2]){4, 3}), 2); /* [in, out] */
	ASSERT_TENSOR(node_values(b), 2, ((size_t[2]){1, 3}), ((float[3]){0, 0, 0}), 0.0f);

	/* the names are "fc.weight" and "fc.bias": adding either again must fail */
	test_silence_errors();
	ASSERT_TRUE(layer_test_param(m, "fc.weight", 1, 1, (float[1]){0}) == NULL);
	ASSERT_TRUE(layer_test_param(m, "fc.bias", 1, 1, (float[1]){0}) == NULL);
	test_restore_errors();

	rng_free(rs);
	model_free(m);
}

/* He (Kaiming) normal: mean 0, standard deviation sqrt(2 / in) */
static void test_linear_init_kaiming_statistics(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	struct rand_state *rs = rng_from_seed(7);
	REQUIRE_NOT_NULL(m);
	REQUIRE_NOT_NULL(rs);
	struct node *w = NULL;
	struct node *b = NULL;
	ASSERT_STATUS(linear_init_param(m, rs, 784, 128, "fc", &w, &b), TENSOR_OK);
	REQUIRE_NOT_NULL(w);

	const struct tensor *values = node_values(w);
	double sum = 0.0;
	double sum_squares = 0.0;
	for (size_t i = 0; i < values->n_elements; i++) {
		double v = 0.0;
		REQUIRE_TRUE(tensor_get_flat_as_f64(values, i, &v) == TENSOR_OK);
		sum += v;
		sum_squares += v * v;
	}
	double n = (double)values->n_elements; /* 100,352 samples */
	double mean = sum / n;
	double std = sqrt(sum_squares / n - mean * mean);
	double expected_std = sqrt(2.0 / 784.0); /* about 0.0505 */

	/* with 100k samples the sample mean's own spread is about 0.00016, so these bounds are generous */
	ASSERT_EQ_FLOAT(mean, 0.0, 0.002);
	ASSERT_NEAR_REL(std, expected_std, 0.03);

	rng_free(rs);
	model_free(m);
}

/* the same seed gives bit-identical weights */
static void test_linear_init_is_deterministic(void) {
	struct model *m1 = model_init(DATA_TYPE_FLOAT32);
	struct model *m2 = model_init(DATA_TYPE_FLOAT32);
	struct rand_state *rs1 = rng_from_seed(123);
	struct rand_state *rs2 = rng_from_seed(123);
	REQUIRE_NOT_NULL(m1);
	REQUIRE_NOT_NULL(m2);
	REQUIRE_NOT_NULL(rs1);
	REQUIRE_NOT_NULL(rs2);
	struct node *w1 = NULL, *b1 = NULL, *w2 = NULL, *b2 = NULL;
	ASSERT_STATUS(linear_init_param(m1, rs1, 5, 4, "fc", &w1, &b1), TENSOR_OK);
	ASSERT_STATUS(linear_init_param(m2, rs2, 5, 4, "fc", &w2, &b2), TENSOR_OK);
	REQUIRE_NOT_NULL(w1);
	REQUIRE_NOT_NULL(w2);

	for (size_t i = 0; i < 20; i++) {
		double a = 0.0, b = 0.0;
		REQUIRE_TRUE(tensor_get_flat_as_f64(node_values(w1), i, &a) == TENSOR_OK);
		REQUIRE_TRUE(tensor_get_flat_as_f64(node_values(w2), i, &b) == TENSOR_OK);
		ASSERT_EQ_FLOAT(a, b, 0.0);
	}
	rng_free(rs1);
	rng_free(rs2);
	model_free(m1);
	model_free(m2);
}

static void test_linear_init_rejects_bad_arguments(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	struct rand_state *rs = rng_from_seed(1);
	REQUIRE_NOT_NULL(m);
	REQUIRE_NOT_NULL(rs);
	struct node *w = NULL;
	struct node *b = NULL;

	/* a name that fits on its own but not with ".weight" appended */
	char too_long_with_suffix[PARAMETER_NAME_LENGTH];
	memset(too_long_with_suffix, 'x', PARAMETER_NAME_LENGTH - 3);
	too_long_with_suffix[PARAMETER_NAME_LENGTH - 3] = '\0';

	test_silence_errors();
	ASSERT_STATUS(linear_init_param(NULL, rs, 2, 2, "fc", &w, &b), TENSOR_ERR_ARGUMENT);
	ASSERT_STATUS(linear_init_param(m, NULL, 2, 2, "fc", &w, &b), TENSOR_ERR_ARGUMENT);
	ASSERT_STATUS(linear_init_param(m, rs, 2, 2, NULL, &w, &b), TENSOR_ERR_ARGUMENT);
	ASSERT_STATUS(linear_init_param(m, rs, 2, 2, "", &w, &b), TENSOR_ERR_ARGUMENT);
	ASSERT_STATUS(linear_init_param(m, rs, 0, 2, "fc", &w, &b), TENSOR_ERR_ARGUMENT);
	ASSERT_STATUS(linear_init_param(m, rs, 2, 0, "fc", &w, &b), TENSOR_ERR_ARGUMENT);
	ASSERT_STATUS(linear_init_param(m, rs, 2, 2, "fc", NULL, &b), TENSOR_ERR_ARGUMENT);
	ASSERT_STATUS(linear_init_param(m, rs, 2, 2, "fc", &w, NULL), TENSOR_ERR_ARGUMENT);
	ASSERT_STATUS(linear_init_param(m, rs, 2, 2, too_long_with_suffix, &w, &b), TENSOR_ERR_ARGUMENT);
	test_restore_errors();

	ASSERT_EQ_SIZE_T(model_parameter_count(m), 0); /* nothing half-added */
	rng_free(rs);
	model_free(m);
}

/* the bias add fails (name already taken), so the weight must be rolled back */
static void test_linear_init_rolls_back_on_partial_failure(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	struct rand_state *rs = rng_from_seed(1);
	REQUIRE_NOT_NULL(m);
	REQUIRE_NOT_NULL(rs);
	REQUIRE_NOT_NULL(layer_test_param(m, "fc.bias", 1, 2, (float[2]){9, 9}));
	struct node *w = NULL;
	struct node *b = NULL;

	test_silence_errors();
	ASSERT_STATUS(linear_init_param(m, rs, 3, 2, "fc", &w, &b), TENSOR_ERR_ARGUMENT);
	test_restore_errors();

	ASSERT_EQ_SIZE_T(model_parameter_count(m), 1); /* only the original fc.bias */
	/* fc.weight is gone, so its name is free again */
	ASSERT_TRUE(layer_test_param(m, "fc.weight", 1, 1, (float[1]){0}) != NULL);
	/* the original parameter is untouched */
	ASSERT_TENSOR(node_values(model_parameter_at(m, 0)), 2, ((size_t[2]){1, 2}), ((float[2]){9, 9}), 0.0f);
	rng_free(rs);
	model_free(m);
}

/* ---- linear_apply --------------------------------------------------------------------- */

static void test_linear_apply_forward_values(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct node *w = layer_test_param(m, "fc.weight", 3, 2, (float[6]){1, 2, 3, 4, 5, 6});
	struct node *b = layer_test_param(m, "fc.bias", 1, 2, (float[2]){1, -1});
	REQUIRE_NOT_NULL(w);
	REQUIRE_NOT_NULL(b);
	struct tape *t = tape_init(4);
	REQUIRE_NOT_NULL(t);
	struct node *x = layer_test_input(t, 2, 3, (float[6]){1, 2, 3, 4, 5, 6});
	REQUIRE_NOT_NULL(x);

	struct node *y = linear_apply(t, w, b, x);
	REQUIRE_NOT_NULL(y);
	/* x @ w = {22, 28, 49, 64}; + {1, -1} per row */
	ASSERT_TENSOR(node_values(y), 2, ((size_t[2]){2, 2}), ((float[4]){23, 27, 50, 63}), 0.0f);
	tape_free(t);
	model_free(m);
}

static void test_linear_apply_backward_values(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct node *w = layer_test_param(m, "fc.weight", 3, 2, (float[6]){1, 2, 3, 4, 5, 6});
	struct node *b = layer_test_param(m, "fc.bias", 1, 2, (float[2]){1, -1});
	REQUIRE_NOT_NULL(w);
	REQUIRE_NOT_NULL(b);
	struct tape *t = tape_init(4);
	REQUIRE_NOT_NULL(t);
	struct node *x = layer_test_input(t, 2, 3, (float[6]){1, 2, 3, 4, 5, 6});
	REQUIRE_NOT_NULL(x);

	struct node *loss = node_op_sum_all(t, linear_apply(t, w, b, x));
	REQUIRE_NOT_NULL(loss);
	ASSERT_STATUS(tape_backward(t, loss), TENSOR_OK);
	/* dW = x^T @ 1: each row k of dW holds column k's sum of x = {5, 7, 9} */
	ASSERT_TENSOR(node_gradients(w), 2, ((size_t[2]){3, 2}), ((float[6]){5, 5, 7, 7, 9, 9}), 0.0f);
	/* db = batch size for every output */
	ASSERT_TENSOR(node_gradients(b), 2, ((size_t[2]){1, 2}), ((float[2]){2, 2}), 0.0f);
	tape_free(t);
	model_free(m);
}

static void test_linear_apply_rejects_bad_shapes(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct node *w = layer_test_param(m, "w", 3, 2, (float[6]){0});
	struct node *bias_two_rows = layer_test_param(m, "b_rows", 2, 2, (float[4]){0});
	struct node *bias_wrong_width = layer_test_param(m, "b_width", 1, 3, (float[3]){0});
	struct node *b = layer_test_param(m, "b", 1, 2, (float[2]){0});
	REQUIRE_NOT_NULL(w);
	REQUIRE_NOT_NULL(bias_two_rows);
	REQUIRE_NOT_NULL(bias_wrong_width);
	REQUIRE_NOT_NULL(b);
	struct tape *t = tape_init(4);
	REQUIRE_NOT_NULL(t);
	struct node *x = layer_test_input(t, 2, 3, (float[6]){0});
	struct node *x_wrong = layer_test_input(t, 2, 4, (float[8]){0});
	REQUIRE_NOT_NULL(x);
	REQUIRE_NOT_NULL(x_wrong);

	test_silence_errors();
	ASSERT_TRUE(linear_apply(t, w, bias_two_rows, x) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_SHAPE);
	ASSERT_TRUE(linear_apply(t, w, bias_wrong_width, x) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_SHAPE);
	ASSERT_TRUE(linear_apply(t, w, b, x_wrong) == NULL); /* x has 4 features, w expects 3 */
	ASSERT_LAST_ERROR(TENSOR_ERR_SHAPE);
	ASSERT_TRUE(linear_apply(NULL, w, b, x) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	ASSERT_TRUE(linear_apply(t, NULL, b, x) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	ASSERT_TRUE(linear_apply(t, w, NULL, x) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	ASSERT_TRUE(linear_apply(t, w, b, NULL) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	test_restore_errors();

	tape_free(t);
	model_free(m);
}

void layer_run_tests(void) {
	RUN_TEST(test_linear_init_shapes_names_and_zero_bias);
	RUN_TEST(test_linear_init_kaiming_statistics);
	RUN_TEST(test_linear_init_is_deterministic);
	RUN_TEST(test_linear_init_rejects_bad_arguments);
	RUN_TEST(test_linear_init_rolls_back_on_partial_failure);
	RUN_TEST(test_linear_apply_forward_values);
	RUN_TEST(test_linear_apply_backward_values);
	RUN_TEST(test_linear_apply_rejects_bad_shapes);
}

#endif /* ifdef TENSOR_CORE_TEST */
