#include "internal.h"
#include "lib.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

static const struct gradient_check_config GRAD_CHECK_DEFAULT_F32 = {
	.eps = 1e-3,
	.rtol = 1e-2,
	.atol = 1e-3,
};

/** out until DATA_TYPE_FLOAT64 implementation

static const struct gradient_check_config GRAD_CHECK_DEFAULT_F64 = {
	.eps = 1e-6,
	.rtol = 1e-5,
	.atol = 1e-7,
};

*/

enum tensor_status grad_check(struct model *m, objective_fn obj_fn, void *ctx_obj, const struct gradient_check_config *cfg, struct gradient_check_report *report_out) {
	CHECK_OR_RETURN_STATUS(m != NULL, TENSOR_ERR_ARGUMENT, "input model is set to NULL");
	CHECK_OR_RETURN_STATUS(obj_fn != NULL, TENSOR_ERR_ARGUMENT, "input object function is set to NULL");
	CHECK_OR_RETURN_STATUS(report_out != NULL, TENSOR_ERR_ARGUMENT, "output report of the gradient checker is set to NULL");

	switch (m->dtype) {
	case DATA_TYPE_FLOAT32: {
		if (cfg == NULL) {
			cfg = &GRAD_CHECK_DEFAULT_F32;
		}
	}; break;
	default:
		SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "data type not permitted for this operation, only the float32 is permitted as of now");
	}
	CHECK_OR_RETURN_STATUS(isfinite(cfg->eps) == true && cfg->eps > 0.0, TENSOR_ERR_ARGUMENT, "eps must be finite and positive");
	CHECK_OR_RETURN_STATUS(cfg->atol >= 0.0 && cfg->rtol >= 0.0 && (cfg->atol + cfg->rtol) > 0.0, TENSOR_ERR_ARGUMENT, "tolerances must be non-negative and not both zero");

	struct tape *t = tape_init(10);
	if (t == NULL) {
		return tensor_last_error()->status;
	}

	enum tensor_status s = model_zero_grad(m);
	if (s != TENSOR_OK) {
		tape_free(t);
		return s;
	}

	struct node *loss = obj_fn(ctx_obj, t);
	if (loss == NULL) {
		tape_free(t);
		if (tensor_last_error()->status == TENSOR_OK) {
			SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_ARGUMENT, "objective returned NULL without reporting an error");
		}
		return tensor_last_error()->status;
	}
	s = tape_backward(t, loss);
	if (s != TENSOR_OK) {
		tape_free(t);
		return s;
	}

	tape_reset(t);

	bool passed = true;
	bool had_non_finite = false;
	size_t n_checked = 0;
	size_t n_failed = 0;
	double max_abs_err = 0.0;
	double max_rel_err = 0.0;

	// worse criterion - absolute_error / tolerance
	double worst_criterion = -INFINITY;
	size_t worst_param_idx = 0;
	size_t worst_elem_idx = 0;
	double worst_analytical = 0.0;
	double worst_numerical = 0.0;

	// zero the gradients of each parameter, run the forward pass once, then run the backward pass once.
	// nudge the weights of each an every weight of each parameter on the model and check keep a running record
	// then zero the grads run the forward pass, then the backward again
	// nudge in the opposite direction and measure for a single parameter
	for (size_t i = 0; i < m->parameter_count; i++) {
		for (size_t j = 0; j < m->parameters[i].parameter->value->n_elements; j++) {
			double g_analytical = 0.0;

			s = tensor_get_flat_as_f64(m->parameters[i].parameter->gradient, j, &g_analytical);
			if (s != TENSOR_OK) {
				tape_free(t);
				return s;
			}

			// record the weight
			double weight = 0.0;
			s = tensor_get_flat_as_f64(m->parameters[i].parameter->value, j, &weight);
			if (s != TENSOR_OK) {
				tape_free(t);
				return s;
			}

			// nudge up - record loss
			s = tensor_set_flat_from_f64(m->parameters[i].parameter->value, j, weight + cfg->eps);
			if (s != TENSOR_OK) {
				tensor_set_flat_from_f64(m->parameters[i].parameter->value, j, weight);
				tape_free(t);
				return s;
			}
			double up = 0.0;
			s = tensor_get_flat_as_f64(m->parameters[i].parameter->value, j, &up);
			if (s != TENSOR_OK) {
				tensor_set_flat_from_f64(m->parameters[i].parameter->value, j, weight);
				tape_free(t);
				return s;
			}
			loss = obj_fn(ctx_obj, t);
			if (loss == NULL) {
				tensor_set_flat_from_f64(m->parameters[i].parameter->value, j, weight);
				tape_free(t);
				if (tensor_last_error()->status == TENSOR_OK) {
					SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_ARGUMENT, "objective returned NULL without reporting an error");
				}
				return tensor_last_error()->status;
			}
			if (loss->value->n_elements != 1) {
				tensor_set_flat_from_f64(m->parameters[i].parameter->value, j, weight);
				SET_ERROR(TENSOR_ERR_SHAPE, "objective must return a scalar loss, got %zu elements", loss->value->n_elements);
				tape_free(t);
				return tensor_last_error()->status;
			}

			double nudge_up_loss = 0.0;
			s = tensor_get_flat_as_f64(loss->value, 0, &nudge_up_loss);
			if (s != TENSOR_OK) {
				tensor_set_flat_from_f64(m->parameters[i].parameter->value, j, weight);
				tape_free(t);
				return s;
			}

			tape_reset(t);

			// nudge down - record loss
			s = tensor_set_flat_from_f64(m->parameters[i].parameter->value, j, weight - cfg->eps);
			if (s != TENSOR_OK) {
				tensor_set_flat_from_f64(m->parameters[i].parameter->value, j, weight);
				tape_free(t);
				return s;
			}
			double down = 0.0;
			s = tensor_get_flat_as_f64(m->parameters[i].parameter->value, j, &down);
			if (s != TENSOR_OK) {
				tensor_set_flat_from_f64(m->parameters[i].parameter->value, j, weight);
				tape_free(t);
				return s;
			}
			loss = obj_fn(ctx_obj, t);
			if (loss == NULL) {
				tensor_set_flat_from_f64(m->parameters[i].parameter->value, j, weight);
				tape_free(t);
				if (tensor_last_error()->status == TENSOR_OK) {
					SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_ARGUMENT, "objective returned NULL without reporting an error");
				}
				return tensor_last_error()->status;
			}

			if (loss->value->n_elements != 1) {
				tensor_set_flat_from_f64(m->parameters[i].parameter->value, j, weight);
				SET_ERROR(TENSOR_ERR_SHAPE, "objective must return a scalar loss, got %zu elements", loss->value->n_elements);
				tape_free(t);
				return tensor_last_error()->status;
			}

			double nudge_down_loss = 0.0;
			s = tensor_get_flat_as_f64(loss->value, 0, &nudge_down_loss);
			if (s != TENSOR_OK) {
				tensor_set_flat_from_f64(m->parameters[i].parameter->value, j, weight);
				tape_free(t);
				return s;
			}
			tape_reset(t);

			// rest the weight
			s = tensor_set_flat_from_f64(m->parameters[i].parameter->value, j, weight);
			if (s != TENSOR_OK) {
				tape_free(t);
				return s;
			}

			double actual_step = (double)up - (double)down;
			if (actual_step <= 0.0) {
				tape_free(t);
				SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_ARGUMENT, "eps %g too small for weight %g at parameter %zu, element %zu", cfg->eps, weight, i, j);
			}
			double g_numerical = ((double)nudge_up_loss - (double)nudge_down_loss) / actual_step;

			double absolute_error = fabs(g_analytical - g_numerical);
			double relative_error = ((double)absolute_error / fmax((double)fmax(fabs(g_analytical), fabs(g_numerical)), 1e-12));
			double tolerance = cfg->atol + cfg->rtol * (double)fmax(fabs(g_analytical), fabs(g_numerical));
			bool ok = isfinite(g_analytical) && isfinite(g_numerical) && (absolute_error <= tolerance);
			bool has_inf = !isfinite(g_analytical) || !isfinite(g_numerical);

			if (max_abs_err < absolute_error) {
				max_abs_err = absolute_error;
			}
			if (max_rel_err < relative_error) {
				max_rel_err = relative_error;
			}
			if ((had_non_finite == false) && (has_inf == true)) {
				had_non_finite = true;
			}
			if (ok == false) {
				n_failed++;
			}

			double criterion = (has_inf == true) ? INFINITY : absolute_error / tolerance;

			if (worst_criterion <= criterion) {
				worst_criterion = criterion;
				worst_param_idx = i;
				worst_elem_idx = j;
				worst_analytical = g_analytical;
				worst_numerical = g_numerical;
			}
			n_checked++;
		}
	}

	passed = (n_failed == 0 && had_non_finite == false);

	report_out->passed = passed;
	report_out->had_non_finite = had_non_finite;

	report_out->n_checked = n_checked;
	report_out->n_failed = n_failed;

	report_out->max_rel_err = max_rel_err;
	report_out->max_abs_err = max_abs_err;

	report_out->worst_param_idx = worst_param_idx;
	if (n_checked > 0) {
		memcpy(report_out->worst_param_name, m->parameters[worst_param_idx].name, PARAMETER_NAME_LENGTH);
	} else {
		report_out->worst_param_name[0] = '\0';
	}
	report_out->worst_param_name[PARAMETER_NAME_LENGTH - 1] = '\0';
	report_out->worst_elem_idx = worst_elem_idx;
	report_out->worst_numerical = worst_numerical;
	report_out->worst_analytical = worst_analytical;

	tape_free(t);

	return TENSOR_OK;
}

#define COLOR_RED "\x1b[31m"
#define COLOR_GREEN "\x1b[32m"
#define COLOR_RESET "\x1b[0m"

void grad_check_report_status(const struct gradient_check_report *report) {
	CHECK_OR_RETURN(report != NULL, TENSOR_ERR_ARGUMENT, "gradient checker report is set to NULL");
	if (report->passed == true) {
		printf("gradient check " COLOR_GREEN "passed" COLOR_RESET ", number of total checks performed: %zu.\n", report->n_checked);
		printf("maximum absolute error: %g (largest |analytical - numerical| seen)\n", report->max_abs_err);
		printf("maximum relative error: %g (largest relative error seen)\n", report->max_rel_err);
	} else {
		printf("gradient check " COLOR_RED "failed." COLOR_RESET "\n");
		printf("number of checks failed: %zu out of total checks: %zu\n", report->n_failed, report->n_checked);
		printf("gradients had non-finite values (Inf/NaN): %s\n", report->had_non_finite ? "true" : "false");
		printf("maximum absolute error: %g (largest |analytical - numerical| seen)\n", report->max_abs_err);
		printf("maximum relative error: %g (largest relative error seen)\n", report->max_rel_err);
		printf("worst parameter name: %s\n", report->worst_param_name);
		printf("worst parameter index: %zu (index into the model's parameter list)\n", report->worst_param_idx);
		printf("worst element index: %zu (flat element offset inside that parameter tensor)\n", report->worst_elem_idx);
		printf("worst analytical gradient: %g (what tape_backward computed)\n", report->worst_analytical);
		printf("worst numerical gradient: %g (what (L(w+eps) - L(w-eps)) / (up - down) computed)\n", report->worst_numerical);
	}
}

#undef COLOR_RESET
#undef COLOR_GREEN
#undef COLOR_RED

#ifdef TENSOR_CORE_TEST

#include "test.h"

struct one_weight_ctx;
static struct node *do_nothing_obj(void *ctx, struct tape *t);
static struct node *sum_of_squares_objective(void *ctx, struct tape *t);

struct counting_ctx;
static struct node *scaled_first_call_objective(void *ctx, struct tape *t);

static void test_grad_checker_report_null_responses(void) {
	test_silence_errors();

	grad_check_report_status(NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);

	test_restore_errors();
}

static void test_grad_checker_null_responses(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct gradient_check_report report = {0};
	test_silence_errors();

	ASSERT_STATUS(grad_check(NULL, do_nothing_obj, NULL, NULL, &report), TENSOR_ERR_ARGUMENT);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);

	ASSERT_STATUS(grad_check(m, NULL, NULL, NULL, &report), TENSOR_ERR_ARGUMENT);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);

	ASSERT_STATUS(grad_check(m, do_nothing_obj, NULL, NULL, NULL), TENSOR_ERR_ARGUMENT);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);

	test_restore_errors();
	model_free(m);
}

struct one_weight_ctx {
	struct node *w;
};

static void test_grad_checker_bad_config(void) {
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct gradient_check_report report = {0};
	test_silence_errors();

	struct one_weight_ctx ctx = {
		.w = NULL,
	};

	struct gradient_check_config eps_non_finite_cfg = {
		.eps = NAN,
		.atol = 0.1,
		.rtol = 0.1,
	};

	ASSERT_STATUS(grad_check(m, do_nothing_obj, &ctx, &eps_non_finite_cfg, &report), TENSOR_ERR_ARGUMENT);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);

	struct gradient_check_config eps_zero_cfg = {
		.eps = 0.0,
		.atol = 0.1,
		.rtol = 0.1,
	};

	ASSERT_STATUS(grad_check(m, do_nothing_obj, &ctx, &eps_zero_cfg, &report), TENSOR_ERR_ARGUMENT);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);

	struct gradient_check_config atol_rtol_zero_cfg = {
		.eps = 0.1,
		.atol = 0.0,
		.rtol = 0.0,
	};

	ASSERT_STATUS(grad_check(m, do_nothing_obj, &ctx, &atol_rtol_zero_cfg, &report), TENSOR_ERR_ARGUMENT);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);

	struct gradient_check_config atol_negative_cfg = {
		.eps = 0.1,
		.atol = -0.1,
		.rtol = 0.1,
	};

	ASSERT_STATUS(grad_check(m, do_nothing_obj, &ctx, &atol_negative_cfg, &report), TENSOR_ERR_ARGUMENT);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);

	struct gradient_check_config rtol_negative_cfg = {
		.eps = 0.1,
		.atol = 0.1,
		.rtol = -0.1,
	};

	ASSERT_STATUS(grad_check(m, do_nothing_obj, &ctx, &rtol_negative_cfg, &report), TENSOR_ERR_ARGUMENT);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);

	struct gradient_check_config atol_rtol_negative_cfg = {
		.eps = 0.1,
		.atol = -0.1,
		.rtol = -0.1,
	};

	ASSERT_STATUS(grad_check(m, do_nothing_obj, &ctx, &atol_rtol_negative_cfg, &report), TENSOR_ERR_ARGUMENT);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);

	test_restore_errors();
	model_free(m);
}

struct counting_ctx {
	struct node *w;
	size_t calls;
	double first_call_scale;
};

static struct node *scaled_first_call_objective(void *ctx, struct tape *t) {
	struct counting_ctx *c = (struct counting_ctx *)ctx;
	struct node *loss = node_op_sum_all(t, node_op_mul(t, c->w, c->w));
	double scale = c->calls == 0 ? c->first_call_scale : 1.0;
	c->calls++;
	return node_op_scale(t, loss, scale);
}

static void test_grad_checker_known_analytic(void) {
	test_silence_errors();

	/** to test this we need a method to change the analytical gradient without changing the weights for a single run */

	struct tensor *w_t = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){0.4, 0.1, 0.2});
	REQUIRE_NOT_NULL(w_t);

	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);

	struct node *w = model_add_parameter(m, "w", w_t);
	REQUIRE_NOT_NULL(w);

	// this is inside the tolerance so cannot fail
	struct counting_ctx ctx = {
		.w = w,
		.calls = 0,
		.first_call_scale = 1.005,
	};

	struct gradient_check_report report = {0};

	ASSERT_STATUS(grad_check(m, scaled_first_call_objective, &ctx, NULL, &report), TENSOR_OK);
	ASSERT_TRUE(report.passed);
	ASSERT_EQ_SIZE_T(report.n_checked, 3);

	// this fails outside of tolerance
	struct counting_ctx ctx_2 = {
		.w = w,
		.calls = 0,
		.first_call_scale = 1.05,
	};

	ASSERT_STATUS(grad_check(m, scaled_first_call_objective, &ctx_2, NULL, &report), TENSOR_OK);
	ASSERT_FALSE(report.passed);
	ASSERT_EQ_SIZE_T(report.n_checked, 3);
	ASSERT_EQ_SIZE_T(report.n_failed, 3);

	// this must also fail - outside of tolerance
	struct counting_ctx ctx_3 = {
		.w = w,
		.calls = 0,
		.first_call_scale = 3.0,
	};

	ASSERT_STATUS(grad_check(m, scaled_first_call_objective, &ctx_3, NULL, &report), TENSOR_OK);
	ASSERT_FALSE(report.passed);
	ASSERT_EQ_SIZE_T(report.n_checked, 3);
	ASSERT_EQ_SIZE_T(report.n_failed, 3);

	test_restore_errors();
	model_free(m);
}

struct one_element_ctx {
	struct node *w;
	struct tensor *mask_first_call; /* {1, 3, 1} */
	struct tensor *mask_ones;		/* {1, 1, 1} */
	size_t calls;
};

static struct node *one_bad_element_objective(void *ctx, struct tape *t) {
	struct one_element_ctx *c = (struct one_element_ctx *)ctx;
	struct node *mask = node_init_input(t, tensor_clone((c->calls == 0) ? c->mask_first_call : c->mask_ones));
	c->calls++;
	struct node *masked = node_op_mul(t, node_op_mul(t, c->w, c->w), mask);
	return node_op_sum_all(t, masked);
}

static void test_grad_checker_detects_bad_grad(void) {
	test_silence_errors();

	struct tensor *w_t = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){0.4, 0.1, 0.2});
	REQUIRE_NOT_NULL(w_t);

	struct tensor *mask_first_call = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1, 3, 1});
	REQUIRE_NOT_NULL(mask_first_call);

	struct tensor *mask_ones = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1, 1, 1});
	REQUIRE_NOT_NULL(mask_ones);

	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);

	struct node *w = model_add_parameter(m, "w", w_t);
	REQUIRE_NOT_NULL(w);

	struct gradient_check_report report = {0};

	struct one_element_ctx ctx = {.calls = 0, .mask_ones = mask_ones, .mask_first_call = mask_first_call, .w = w};

	ASSERT_STATUS(grad_check(m, one_bad_element_objective, &ctx, NULL, &report), TENSOR_OK);
	ASSERT_FALSE(report.passed);
	ASSERT_EQ_SIZE_T(report.n_checked, 3);
	ASSERT_EQ_SIZE_T(report.n_failed, 1);
	ASSERT_EQ_SIZE_T(report.worst_elem_idx, 1);
	ASSERT_EQ_STRING(report.worst_param_name, "w");

	tensor_free(mask_first_call);
	tensor_free(mask_ones);
	test_restore_errors();
	model_free(m);
}

static void test_grad_checker_non_finite(void) {
	test_silence_errors();

	struct tensor *w_t = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){0.4, 0.1, 0.2});
	REQUIRE_NOT_NULL(w_t);

	struct tensor *mask_first_call = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1, NAN, 1});
	REQUIRE_NOT_NULL(mask_first_call);

	struct tensor *mask_ones = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1, 1, 1});
	REQUIRE_NOT_NULL(mask_ones);

	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);

	struct node *w = model_add_parameter(m, "w", w_t);
	REQUIRE_NOT_NULL(w);

	struct gradient_check_report report = {0};

	struct one_element_ctx ctx = {.calls = 0, .mask_ones = mask_ones, .mask_first_call = mask_first_call, .w = w};

	ASSERT_STATUS(grad_check(m, one_bad_element_objective, &ctx, NULL, &report), TENSOR_OK);
	ASSERT_FALSE(report.passed);
	ASSERT_EQ_SIZE_T(report.n_checked, 3);
	ASSERT_EQ_SIZE_T(report.n_failed, 1);
	ASSERT_EQ_SIZE_T(report.worst_elem_idx, 1);
	ASSERT_EQ_STRING(report.worst_param_name, "w");
	ASSERT_TRUE(report.had_non_finite);

	tensor_free(mask_first_call);
	tensor_free(mask_ones);
	test_restore_errors();
	model_free(m);
}

static struct node *non_scalar_on_second_call_objective(void *ctx, struct tape *t) {
	struct counting_ctx *c = (struct counting_ctx *)ctx;
	struct node *squared = node_op_mul(t, c->w, c->w);
	if (c->calls++ == 1) {
		return squared;
	}
	return node_op_sum_all(t, squared);
}

static void test_grad_checker_restores_weights_and_obj_on_errors(void) {
	test_silence_errors();

	struct tensor *w_t = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){0.4, 0.1, 0.2});
	REQUIRE_NOT_NULL(w_t);

	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);

	struct node *w = model_add_parameter(m, "w", w_t);
	REQUIRE_NOT_NULL(w);

	struct gradient_check_report report = {0};

	struct counting_ctx ctx = {
		.w = w,
		.calls = 0,
		.first_call_scale = 1.0,
	};

	// it should return TENSOR_OK since there was no error rather the function itself returned NULL on it's own
	ASSERT_STATUS(grad_check(m, non_scalar_on_second_call_objective, &ctx, NULL, &report), TENSOR_ERR_SHAPE);
	ASSERT_TENSOR(node_values(w), 2, ((size_t[2]){1, 3}), ((float[3]){0.4, 0.1, 0.2}), 0.0000f);

	test_restore_errors();
	model_free(m);
}

static struct node *detached_objective(void *ctx, struct tape *t) {
	struct one_weight_ctx *c = (struct one_weight_ctx *)ctx;
	struct node *copy = node_init_input(t, tensor_clone(node_values(c->w)));
	struct node *squared = node_op_mul(t, copy, copy);
	return node_op_sum_all(t, squared);
}

static void test_grad_checker_with_detached_weights(void) {
	test_silence_errors();

	struct tensor *w_t = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){0.4, 0.1, 0.2});
	REQUIRE_NOT_NULL(w_t);

	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);

	struct node *w = model_add_parameter(m, "w", w_t);
	REQUIRE_NOT_NULL(w);

	struct gradient_check_report report = {0};

	struct one_weight_ctx ctx = {.w = w};

	ASSERT_STATUS(grad_check(m, detached_objective, &ctx, NULL, &report), TENSOR_OK);
	ASSERT_FALSE(report.passed);
	ASSERT_EQ_SIZE_T(report.n_checked, 3);
	ASSERT_EQ_SIZE_T(report.n_failed, 3);

	test_restore_errors();
	model_free(m);
}

static void test_grad_checker_is_deterministic(void) {
	struct tensor *w_values = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){0.4f, 0.1f, 0.2f});
	REQUIRE_NOT_NULL(w_values);
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct node *w = model_add_parameter(m, "w", w_values);
	REQUIRE_NOT_NULL(w);

	struct one_weight_ctx ctx = {.w = w};
	struct gradient_check_report first = {0};
	struct gradient_check_report second = {0};

	ASSERT_STATUS(grad_check(m, sum_of_squares_objective, &ctx, NULL, &first), TENSOR_OK);
	ASSERT_STATUS(grad_check(m, sum_of_squares_objective, &ctx, NULL, &second), TENSOR_OK);

	/* every field must match exactly, tolerance zero */
	ASSERT_TRUE(first.passed == second.passed);
	ASSERT_TRUE(first.had_non_finite == second.had_non_finite);
	ASSERT_EQ_SIZE_T(first.n_checked, second.n_checked);
	ASSERT_EQ_SIZE_T(first.n_failed, second.n_failed);
	ASSERT_EQ_SIZE_T(first.worst_param_idx, second.worst_param_idx);
	ASSERT_EQ_SIZE_T(first.worst_elem_idx, second.worst_elem_idx);
	ASSERT_EQ_FLOAT(first.max_abs_err, second.max_abs_err, 0.0);
	ASSERT_EQ_FLOAT(first.max_rel_err, second.max_rel_err, 0.0);
	ASSERT_EQ_FLOAT(first.worst_analytical, second.worst_analytical, 0.0);
	ASSERT_EQ_FLOAT(first.worst_numerical, second.worst_numerical, 0.0);
	ASSERT_EQ_STRING(first.worst_param_name, second.worst_param_name);

	/* two full checks later, the weights are exactly where they started */
	ASSERT_TENSOR(node_values(w), 2, ((size_t[2]){1, 3}), ((float[3]){0.4f, 0.1f, 0.2f}), 0.0f);

	model_free(m);
}

static void test_grad_checker_eps_too_small_for_weight(void) {
	struct tensor *w_values = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1e8f, 0.1f, 0.2f});
	REQUIRE_NOT_NULL(w_values);
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct node *w = model_add_parameter(m, "w", w_values);
	REQUIRE_NOT_NULL(w);

	struct one_weight_ctx ctx = {.w = w};
	struct gradient_check_report report = {0};

	test_silence_errors();
	ASSERT_STATUS(grad_check(m, sum_of_squares_objective, &ctx, NULL, &report), TENSOR_ERR_ARGUMENT);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	test_restore_errors();

	/* the failing element (index 0) must be put back exactly */
	ASSERT_TENSOR(node_values(w), 2, ((size_t[2]){1, 3}), ((float[3]){1e8f, 0.1f, 0.2f}), 0.0f);

	model_free(m);
}

struct two_weight_ctx {
	struct node *w1;
	struct node *w2;
	const struct tensor *w2_mask_first_call; /* {1, 1, 3, 1} */
	const struct tensor *w2_mask_ones;		 /* {1, 1, 1, 1} */
	size_t calls;
};

static struct node *two_weight_one_bad_objective(void *ctx, struct tape *t) {
	struct two_weight_ctx *c = (struct two_weight_ctx *)ctx;
	struct node *mask = node_init_input(t, (c->calls == 0) ? tensor_clone(c->w2_mask_first_call) : tensor_clone(c->w2_mask_ones));
	c->calls++;
	struct node *first = node_op_sum_all(t, node_op_mul(t, c->w1, c->w1));
	struct node *second = node_op_sum_all(t, node_op_mul(t, node_op_mul(t, c->w2, c->w2), mask));
	return node_op_add(t, first, second);
}

static void test_grad_checker_report_with_several_parameters(void) {
	struct tensor *w1_values = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){0.4f, 0.1f, 0.2f});
	REQUIRE_NOT_NULL(w1_values);
	struct tensor *w2_values = tensor_init_from_f32_array(2, (size_t[2]){2, 2}, 4, (float[4]){0.3f, -0.5f, 0.6f, 0.2f});
	REQUIRE_NOT_NULL(w2_values);
	struct tensor *mask_first_call = tensor_init_from_f32_array(2, (size_t[2]){2, 2}, 4, (float[4]){1, 1, 3, 1});
	REQUIRE_NOT_NULL(mask_first_call);
	struct tensor *mask_ones = tensor_init_from_f32_array(2, (size_t[2]){2, 2}, 4, (float[4]){1, 1, 1, 1});
	REQUIRE_NOT_NULL(mask_ones);

	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct node *w1 = model_add_parameter(m, "w1", w1_values);
	REQUIRE_NOT_NULL(w1);
	struct node *w2 = model_add_parameter(m, "w2", w2_values);
	REQUIRE_NOT_NULL(w2);

	struct two_weight_ctx ctx = {
		.w1 = w1,
		.w2 = w2,
		.w2_mask_first_call = mask_first_call,
		.w2_mask_ones = mask_ones,
		.calls = 0,
	};
	struct gradient_check_report report = {0};

	ASSERT_STATUS(grad_check(m, two_weight_one_bad_objective, &ctx, NULL, &report), TENSOR_OK);
	ASSERT_FALSE(report.passed);
	ASSERT_EQ_SIZE_T(report.n_checked, 7);
	ASSERT_EQ_SIZE_T(report.n_failed, 1);
	ASSERT_EQ_SIZE_T(report.worst_param_idx, 1);
	ASSERT_EQ_SIZE_T(report.worst_elem_idx, 2);
	ASSERT_EQ_STRING(report.worst_param_name, "w2");
	/* analytic for that element is 3 x 2 x 0.6 = 3.6, numerical is 2 x 0.6 = 1.2 */
	ASSERT_EQ_FLOAT(report.worst_analytical, 3.6, 1e-4);
	ASSERT_EQ_FLOAT(report.worst_numerical, 1.2, 1e-2);

	tensor_free(mask_first_call);
	tensor_free(mask_ones);
	model_free(m);
}

static void test_backward_sum_of_squares_by_hand(void);
static void test_grad_checker_passes_on_hand_verified_op(void);

void grad_checker_run_tests(void) {
	RUN_TEST(test_backward_sum_of_squares_by_hand);			// must pass
	RUN_TEST(test_grad_checker_passes_on_hand_verified_op); // must pass

	RUN_TEST(test_grad_checker_report_null_responses);
	RUN_TEST(test_grad_checker_null_responses);
	RUN_TEST(test_grad_checker_bad_config);
	RUN_TEST(test_grad_checker_known_analytic);
	RUN_TEST(test_grad_checker_detects_bad_grad);
	RUN_TEST(test_grad_checker_non_finite);
	RUN_TEST(test_grad_checker_restores_weights_and_obj_on_errors);
	RUN_TEST(test_grad_checker_with_detached_weights);
	RUN_TEST(test_grad_checker_is_deterministic);
	RUN_TEST(test_grad_checker_eps_too_small_for_weight);
	RUN_TEST(test_grad_checker_report_with_several_parameters);
}

static struct node *do_nothing_obj(void *ctx, struct tape *t) {
	(void)ctx;
	(void)t;
	return NULL;
}

static struct node *sum_of_squares_objective(void *ctx, struct tape *tape) {
	struct one_weight_ctx *c = (struct one_weight_ctx *)ctx;
	struct node *mul = node_op_mul(tape, c->w, c->w); // element wise op -> mul
	return node_op_sum_all(tape, mul);				  // sum all to give a single value (losses work with single values -> hence sum all)
}

static void test_backward_sum_of_squares_by_hand(void) {
	struct tensor *w_values = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1.0f, 2.0f, 3.0f});
	REQUIRE_NOT_NULL(w_values);
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct node *w = model_add_parameter(m, "w", w_values);
	REQUIRE_NOT_NULL(w);
	struct tape *t = tape_init(4);
	REQUIRE_NOT_NULL(t);

	struct one_weight_ctx ctx = {.w = w};
	struct node *loss = sum_of_squares_objective(&ctx, t);
	REQUIRE_NOT_NULL(loss);
	ASSERT_STATUS(tape_backward(t, loss), TENSOR_OK);

	// ground truth from paper -> d/dw_1 sum(w_1 * w_1) = 2 * w_1
	ASSERT_TENSOR(node_gradients(w), 2, ((size_t[2]){1, 3}), ((float[3]){2.0f, 4.0f, 6.0f}), 0.0f);
	tape_free(t);
	model_free(m);
}

static void test_grad_checker_passes_on_hand_verified_op(void) {
	struct tensor *w_values = tensor_init_from_f32_array(2, (size_t[2]){1, 3}, 3, (float[3]){1.0f, 2.0f, 3.0f});
	REQUIRE_NOT_NULL(w_values);
	struct model *m = model_init(DATA_TYPE_FLOAT32);
	REQUIRE_NOT_NULL(m);
	struct node *w = model_add_parameter(m, "w", w_values);
	REQUIRE_NOT_NULL(w);

	struct one_weight_ctx ctx = {.w = w};
	struct gradient_check_report report = {0};
	ASSERT_STATUS(grad_check(m, sum_of_squares_objective, &ctx, NULL, &report), TENSOR_OK);
	ASSERT_TRUE(report.passed == true);
	ASSERT_EQ_SIZE_T(report.n_checked, 3);

	model_free(m);
}

#endif /* ifdef TENSOR_CORE_TEST */
