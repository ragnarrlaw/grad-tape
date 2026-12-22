#include "internal.h"
#include "lib.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MODEL_INITIAL_CAPACITY 10

/**
 * A model by definition is the architecture plus the parameters.
 * Architecture - provided through functions
 * Parameters are provided through parameters on the model
 * Parameter is a node
 * Model owns the parameters and the list it frees the parameters when the model is freed.
 * */

struct model *model_init(enum tensor_data_type dtype) {
	CHECK_OR_RETURN_NULL(tensor_data_type_is_floating(dtype) == true, TENSOR_ERR_DTYPE, "model data type must be a floating point data type");
	struct parameter_entry *list = (struct parameter_entry *)calloc(MODEL_INITIAL_CAPACITY, sizeof(struct parameter_entry));
	CHECK_OR_RETURN_NULL(list != NULL, TENSOR_ERR_ALLOC, "model allocation failed cannot allocate parameter entries for the model of size, %zu bytes", 10 * sizeof(struct parameter_entry));
	struct model *m = (struct model *)calloc(1, sizeof(struct model));
	if (m == NULL) {
		free(list);
		SET_ERROR_AND_RETURN_VALUE(TENSOR_ERR_ALLOC, NULL, "model allocation failed cannot allocate memory of size, %zu bytes", sizeof(struct model));
	}
	m->parameter_count = 0;
	m->parameter_capacity = MODEL_INITIAL_CAPACITY;
	m->parameters = list;
	m->dtype = dtype;
	return m;
}

void model_free(struct model *m) {
	if (m == NULL) {
		return;
	}
	if (m->parameters != NULL) {
		for (size_t i = m->parameter_count; i-- > 0;) {
			node_free(m->parameters[i].parameter);
		}
		free(m->parameters);
		m->parameter_count = 0;
		m->parameter_capacity = 0;
	}
	free(m);
}

enum tensor_status model_rollback(struct model *m, size_t mark) {
	CHECK_OR_RETURN_STATUS(m != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	CHECK_OR_RETURN_STATUS(mark <= m->parameter_count, TENSOR_ERR_ARGUMENT, "rollback mark %zu is past the current parameter count %zu", mark, m->parameter_count);
	for (size_t i = m->parameter_count; i-- > mark;) {
		node_free(m->parameters[i].parameter);
		m->parameters[i].name[0] = '\0';
		m->parameters[i].parameter = NULL;
	}
	m->parameter_count = mark;
	return TENSOR_OK;
}

struct node *model_add_parameter(struct model *m, const char *name, struct tensor *value) {
	CHECK_OR_RETURN_NULL(m != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	CHECK_OR_RETURN_NULL(name != NULL, TENSOR_ERR_ARGUMENT, "input parameter name set to NULL");
	const size_t length = strlen(name);
	CHECK_OR_RETURN_NULL(length > 0 && length < PARAMETER_NAME_LENGTH, TENSOR_ERR_ARGUMENT, "parameter name must be 1 to %d characters long, got %zu", PARAMETER_NAME_LENGTH - 1, length);
	CHECK_OR_RETURN_NULL(value != NULL, TENSOR_ERR_ARGUMENT, "input tensor value set to NULL");
	CHECK_OR_RETURN_NULL(value->dtype == m->dtype, TENSOR_ERR_DTYPE, "input tensor and the model have different data types model: %d, tensor %d", (int)m->dtype, (int)value->dtype);
	for (size_t i = 0; i < m->parameter_count; i++) {
		CHECK_OR_RETURN_NULL(strcmp(m->parameters[i].name, name) != 0, TENSOR_ERR_ARGUMENT, "there exists a parameter with the same name in the parameter list at index %zu, with %s", i, m->parameters[i].name);
	}

	struct parameter_entry *list = NULL;
	if (m->parameter_count == m->parameter_capacity) {
		list = realloc(m->parameters, sizeof(struct parameter_entry) * m->parameter_capacity * 2);
		CHECK_OR_RETURN_NULL(list != NULL, TENSOR_ERR_ALLOC, "cannot extend the list of parameters by allocating %zu bytes", sizeof(struct parameter_entry) * m->parameter_capacity * 2);
		m->parameters = list;
		m->parameter_capacity *= 2;
	}

	struct node *n_param = node_init_param(value);
	if (n_param == NULL) {
		return NULL;
	}

	size_t param_index = m->parameter_count++;
	memcpy(m->parameters[param_index].name, name, length + 1);
	m->parameters[param_index].parameter = n_param;
	return n_param;
}

enum tensor_status model_datatype(const struct model *m, enum tensor_data_type *dtype) {
	CHECK_OR_RETURN_STATUS(m != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	CHECK_OR_RETURN_STATUS(dtype != NULL, TENSOR_ERR_ARGUMENT, "input data type set to NULL");
	*dtype = m->dtype;
	return TENSOR_OK;
}

size_t model_parameter_count(const struct model *m) {
	CHECK_OR_RETURN_VALUE(m != NULL, TENSOR_ERR_ARGUMENT, 0, "input model set to NULL");
	return m->parameter_count;
}

/* for loops: zero-grad, SGD, the checker */
struct node *model_parameter_at(const struct model *m, size_t index) {
	CHECK_OR_RETURN_NULL(m != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	CHECK_OR_RETURN_NULL(m->parameter_count > index, TENSOR_ERR_ARGUMENT, "index should be less than the number of parameters in the model %zu, got %zu", m->parameter_count, index);
	return m->parameters[index].parameter;
}

enum tensor_status model_zero_grad(struct model *m) {
	CHECK_OR_RETURN_STATUS(m != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	for (size_t i = m->parameter_count; i-- > 0;) {
		enum tensor_status s = node_zero_grad(m->parameters[i].parameter);
		if (s != TENSOR_OK) {
			return s;
		}
	}
	return TENSOR_OK;
}

enum tensor_status model_sgd_update(struct model *m, double learning_rate) {
	CHECK_OR_RETURN_STATUS(m != NULL, TENSOR_ERR_ARGUMENT, "input model set to NULL");
	CHECK_OR_RETURN_STATUS(learning_rate > 0 && isfinite(learning_rate), TENSOR_ERR_ARGUMENT, "learning rate must be positive and finite");
	for (size_t i = m->parameter_count; i-- > 0;) {
		enum tensor_status s = node_sgd_step(m->parameters[i].parameter, learning_rate);
		if (s != TENSOR_OK) {
			return s;
		}
	}
	return TENSOR_OK;
}

enum tensor_status model_save_safetensors(const struct model *m, const char *path) { return save_safetensors(m, path); }

enum tensor_status model_load_safetensors(struct model *m, const char *path) { return load_safetensors(m, path); }

#ifdef TENSOR_CORE_TEST

#include "test.h"

static struct node *model_test_input(struct tape *t, size_t rows, size_t cols, const float *values) {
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

static struct tensor *model_test_f32(size_t rows, size_t cols, const float *values) { return tensor_init_from_f32_array(2, (size_t[2]){rows, cols}, rows * cols, values); }

/* ---- init ---------------------------------------------------------------------------- */

static void test_model_init_rejects_non_float(void) {
	test_silence_errors();
	struct model *m = model_init(DATA_TYPE_INT64);
	ASSERT_TRUE(m == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_DTYPE);
	test_restore_errors();
}

static void test_model_init_empty(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	ASSERT_EQ_SIZE_T(model_parameter_count(m), 0);
	enum tensor_data_type dtype = DATA_TYPE_INT64;
	ASSERT_STATUS(model_datatype(m, &dtype), TENSOR_OK);
	ASSERT_TRUE(dtype == DATA_TYPE_FLOAT32);
	model_free(m);
}

static void test_model_free_null(void) {
	model_free(NULL);
	ASSERT_TRUE(true);
}

/* ---- adding parameters ---------------------------------------------------------------- */

static void test_model_add_and_get_parameter(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct tensor *v = model_test_f32(1, 3, (float[3]){1, 2, 3});
	REQUIRE_NOT_NULL(v);
	struct node *p = model_add_parameter(m, "w", v);
	REQUIRE_NOT_NULL(p);

	ASSERT_EQ_SIZE_T(model_parameter_count(m), 1);
	ASSERT_TRUE(model_parameter_at(m, 0) == p);
	ASSERT_TRUE(node_requires_gradients(p) == true);
	ASSERT_TENSOR(node_values(p), 2, ((size_t[2]){1, 3}), ((float[3]){1, 2, 3}), 0.0f);
	/* a fresh parameter starts with zero gradients */
	ASSERT_TENSOR(node_gradients(p), 2, ((size_t[2]){1, 3}), ((float[3]){0, 0, 0}), 0.0f);
	model_free(m);
}

/* 25 parameters: past the initial capacity of 10, so the list must grow twice */
static void test_model_grows_past_capacity(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	for (size_t i = 0; i < 25; i++) {
		char name[16];
		snprintf(name, sizeof(name), "p%zu", i);
		struct tensor *v = model_test_f32(1, 1, (float[1]){(float)i});
		REQUIRE_NOT_NULL(v);
		REQUIRE_NOT_NULL(model_add_parameter(m, name, v));
	}
	ASSERT_EQ_SIZE_T(model_parameter_count(m), 25);
	/* order and values survived both reallocations */
	for (size_t i = 0; i < 25; i++) {
		double value = -1.0;
		ASSERT_STATUS(tensor_get_flat_as_f64(node_values(model_parameter_at(m, i)), 0, &value), TENSOR_OK);
		ASSERT_EQ_FLOAT(value, (double)i, 0.0);
	}
	/* the names survived too: re-adding an old name must be rejected */
	struct tensor *duplicate = model_test_f32(1, 1, (float[1]){0});
	REQUIRE_NOT_NULL(duplicate);
	test_silence_errors();
	ASSERT_TRUE(model_add_parameter(m, "p17", duplicate) == NULL);
	test_restore_errors();
	tensor_free(duplicate); /* failure leaves ownership with the caller */
	model_free(m);
}

static void test_model_rejects_duplicate_name(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct tensor *first = model_test_f32(1, 1, (float[1]){1});
	struct tensor *second = model_test_f32(1, 1, (float[1]){2});
	REQUIRE_NOT_NULL(first);
	REQUIRE_NOT_NULL(second);
	REQUIRE_NOT_NULL(model_add_parameter(m, "w", first));

	test_silence_errors();
	ASSERT_TRUE(model_add_parameter(m, "w", second) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	test_restore_errors();
	ASSERT_EQ_SIZE_T(model_parameter_count(m), 1);

	tensor_free(second);
	model_free(m);
}

/* the longest legal name is PARAMETER_NAME_LENGTH - 1 characters (room for the '\0') */
static void test_model_name_length_boundaries(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	char longest_ok[PARAMETER_NAME_LENGTH];
	memset(longest_ok, 'a', PARAMETER_NAME_LENGTH - 1);
	longest_ok[PARAMETER_NAME_LENGTH - 1] = '\0';
	char one_too_long[PARAMETER_NAME_LENGTH + 1];
	memset(one_too_long, 'b', PARAMETER_NAME_LENGTH);
	one_too_long[PARAMETER_NAME_LENGTH] = '\0';

	struct tensor *a = model_test_f32(1, 1, (float[1]){1});
	struct tensor *b = model_test_f32(1, 1, (float[1]){2});
	struct tensor *c = model_test_f32(1, 1, (float[1]){3});
	REQUIRE_NOT_NULL(a);
	REQUIRE_NOT_NULL(b);
	REQUIRE_NOT_NULL(c);

	ASSERT_TRUE(model_add_parameter(m, longest_ok, a) != NULL);

	test_silence_errors();
	ASSERT_TRUE(model_add_parameter(m, one_too_long, b) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	ASSERT_TRUE(model_add_parameter(m, "", c) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	test_restore_errors();

	ASSERT_EQ_SIZE_T(model_parameter_count(m), 1);
	tensor_free(b);
	tensor_free(c);
	model_free(m);
}

static void test_model_add_rejects_bad_arguments(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct tensor *f = model_test_f32(1, 1, (float[1]){1});
	struct tensor *ints = tensor_init(DATA_TYPE_INT64, 2, (size_t[2]){1, 1});
	REQUIRE_NOT_NULL(f);
	REQUIRE_NOT_NULL(ints);

	test_silence_errors();
	ASSERT_TRUE(model_add_parameter(NULL, "w", f) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	ASSERT_TRUE(model_add_parameter(m, NULL, f) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	ASSERT_TRUE(model_add_parameter(m, "w", NULL) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	ASSERT_TRUE(model_add_parameter(m, "w", ints) == NULL); /* int64 tensor in a float32 model */
	ASSERT_LAST_ERROR(TENSOR_ERR_DTYPE);
	test_restore_errors();

	ASSERT_EQ_SIZE_T(model_parameter_count(m), 0);
	tensor_free(f);
	tensor_free(ints);
	model_free(m);
}

static void test_model_parameter_at_out_of_range(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct tensor *v = model_test_f32(1, 1, (float[1]){1});
	REQUIRE_NOT_NULL(v);
	REQUIRE_NOT_NULL(model_add_parameter(m, "w", v));

	test_silence_errors();
	ASSERT_TRUE(model_parameter_at(m, 1) == NULL); /* index == count */
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	ASSERT_TRUE(model_parameter_at(NULL, 0) == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	test_restore_errors();
	model_free(m);
}

/* ---- rollback ------------------------------------------------------------------------- */

static void test_model_rollback(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	for (size_t i = 0; i < 5; i++) {
		char name[16];
		snprintf(name, sizeof(name), "p%zu", i);
		struct tensor *v = model_test_f32(1, 1, (float[1]){(float)i});
		REQUIRE_NOT_NULL(v);
		REQUIRE_NOT_NULL(model_add_parameter(m, name, v));
	}

	ASSERT_STATUS(model_rollback(m, 3), TENSOR_OK);
	ASSERT_EQ_SIZE_T(model_parameter_count(m), 3);

	/* p3's name is free again */
	struct tensor *again = model_test_f32(1, 1, (float[1]){30});
	REQUIRE_NOT_NULL(again);
	ASSERT_TRUE(model_add_parameter(m, "p3", again) != NULL);

	test_silence_errors();
	ASSERT_STATUS(model_rollback(m, 10), TENSOR_ERR_ARGUMENT); /* mark past the count */
	test_restore_errors();
	ASSERT_EQ_SIZE_T(model_parameter_count(m), 4);

	/* rolling back to the current count is a no-op */
	ASSERT_STATUS(model_rollback(m, 4), TENSOR_OK);
	ASSERT_EQ_SIZE_T(model_parameter_count(m), 4);
	model_free(m);
}

/* ---- zero_grad and sgd ---------------------------------------------------------------- */

/* runs loss = sum(w * c), so w's gradient becomes exactly c */
static enum tensor_status model_test_set_gradient(struct node *w, const float *c_values, size_t cols) {
	struct tape *t = tape_init(4);
	if (t == NULL) {
		return tensor_last_error()->status;
	}
	struct node *c = model_test_input(t, 1, cols, c_values);
	struct node *loss = node_op_sum_all(t, node_op_mul(t, w, c));
	enum tensor_status s = (loss == NULL) ? tensor_last_error()->status : tape_backward(t, loss);
	tape_free(t);
	return s;
}

static void test_model_zero_grad(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct tensor *v = model_test_f32(1, 3, (float[3]){1, 2, 3});
	REQUIRE_NOT_NULL(v);
	struct node *w = model_add_parameter(m, "w", v);
	REQUIRE_NOT_NULL(w);

	ASSERT_STATUS(model_test_set_gradient(w, (float[3]){0.5f, -1.0f, 2.0f}, 3), TENSOR_OK);
	ASSERT_TENSOR(node_gradients(w), 2, ((size_t[2]){1, 3}), ((float[3]){0.5f, -1.0f, 2.0f}), 0.0f);

	ASSERT_STATUS(model_zero_grad(m), TENSOR_OK);
	ASSERT_TENSOR(node_gradients(w), 2, ((size_t[2]){1, 3}), ((float[3]){0, 0, 0}), 0.0f);
	model_free(m);
}

static void test_model_sgd_update_exact(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct tensor *v = model_test_f32(1, 3, (float[3]){1, 2, 3});
	REQUIRE_NOT_NULL(v);
	struct node *w = model_add_parameter(m, "w", v);
	REQUIRE_NOT_NULL(w);

	ASSERT_STATUS(model_test_set_gradient(w, (float[3]){0.5f, -1.0f, 2.0f}, 3), TENSOR_OK);
	ASSERT_STATUS(model_sgd_update(m, 0.1), TENSOR_OK);
	/* w - 0.1 * g = {1 - 0.05, 2 + 0.1, 3 - 0.2} */
	ASSERT_TENSOR(node_values(w), 2, ((size_t[2]){1, 3}), ((float[3]){0.95f, 2.1f, 2.8f}), 1e-6f);
	/* the update doesn't touch the gradients */
	ASSERT_TENSOR(node_gradients(w), 2, ((size_t[2]){1, 3}), ((float[3]){0.5f, -1.0f, 2.0f}), 0.0f);
	model_free(m);
}

static void test_model_sgd_rejects_bad_learning_rates(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct tensor *v = model_test_f32(1, 3, (float[3]){1, 2, 3});
	REQUIRE_NOT_NULL(v);
	struct node *w = model_add_parameter(m, "w", v);
	REQUIRE_NOT_NULL(w);
	ASSERT_STATUS(model_test_set_gradient(w, (float[3]){1, 1, 1}, 3), TENSOR_OK);

	const double bad_rates[4] = {0.0, -0.1, NAN, INFINITY};
	test_silence_errors();
	for (size_t i = 0; i < 4; i++) {
		ASSERT_STATUS(model_sgd_update(m, bad_rates[i]), TENSOR_ERR_ARGUMENT);
	}
	ASSERT_STATUS(model_sgd_update(NULL, 0.1), TENSOR_ERR_ARGUMENT);
	test_restore_errors();

	/* nothing moved */
	ASSERT_TENSOR(node_values(w), 2, ((size_t[2]){1, 3}), ((float[3]){1, 2, 3}), 0.0f);
	model_free(m);
}

void model_run_tests(void) {
	RUN_TEST(test_model_init_rejects_non_float);
	RUN_TEST(test_model_init_empty);
	RUN_TEST(test_model_free_null);
	RUN_TEST(test_model_add_and_get_parameter);
	RUN_TEST(test_model_grows_past_capacity);
	RUN_TEST(test_model_rejects_duplicate_name);
	RUN_TEST(test_model_name_length_boundaries);
	RUN_TEST(test_model_add_rejects_bad_arguments);
	RUN_TEST(test_model_parameter_at_out_of_range);
	RUN_TEST(test_model_rollback);
	RUN_TEST(test_model_zero_grad);
	RUN_TEST(test_model_sgd_update_exact);
	RUN_TEST(test_model_sgd_rejects_bad_learning_rates);
}

#endif /* ifdef TENSOR_CORE_TEST */
