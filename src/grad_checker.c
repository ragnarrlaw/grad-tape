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

enum tensor_status grad_check(struct model *m, objective_fn obj_fn, void *ctx_obj_fn, const struct gradient_check_config *cfg, struct gradient_check_report *report_out) {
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

	struct node *loss = obj_fn(ctx_obj_fn, t);
	if (loss == NULL) {
		tape_free(t);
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
			loss = obj_fn(ctx_obj_fn, t);
			if (loss == NULL) {
				tensor_set_flat_from_f64(m->parameters[i].parameter->value, j, weight);
				tape_free(t);
				return tensor_last_error()->status;
			}
			if (loss->value->n_elements != 1) {
				tensor_set_flat_from_f64(m->parameters[i].parameter->value, j, weight);
				tape_free(t);
				SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_SHAPE, "objective must return a scalar loss, got %zu elements", loss->value->n_elements);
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
			loss = obj_fn(ctx_obj_fn, t);
			if (loss == NULL) {
				tensor_set_flat_from_f64(m->parameters[i].parameter->value, j, weight);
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

void grad_checker_run_tests(void) {}

#endif /* ifdef TENSOR_CORE_TEST */
