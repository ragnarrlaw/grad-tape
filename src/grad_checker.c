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

	if (cfg == NULL) {
		switch (m->dtype) {
		case DATA_TYPE_FLOAT32: {
			cfg = &GRAD_CHECK_DEFAULT_F32;
		}; break;
		default:
			SET_ERROR_AND_RETURN_STATUS(TENSOR_ERR_DTYPE, "data type not permitted for this operation, only the float32 is permitted as of now");
		}
	}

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
			float g_analytical_f = 0.0;

			s = tensor_get_flat_f32(m->parameters[i].parameter->gradient, j, &g_analytical_f);
			if (s != TENSOR_OK) {
				tape_free(t);
				return s;
			}
			double g_analytical = (double)g_analytical_f;

			// record the weight
			float weight = 0.0;
			s = tensor_get_flat_f32(m->parameters[i].parameter->value, j, &weight);
			if (s != TENSOR_OK) {
				tape_free(t);
				return s;
			}

			// nudge up - record loss
			s = tensor_set_flat_f32(m->parameters[i].parameter->value, j, weight + cfg->eps);
			if (s != TENSOR_OK) {
				tensor_set_flat_f32(m->parameters[i].parameter->value, j, weight);
				tape_free(t);
				return s;
			}
			loss = obj_fn(ctx_obj_fn, t);
			if (loss == NULL) {
				tensor_set_flat_f32(m->parameters[i].parameter->value, j, weight);
				tape_free(t);
				return tensor_last_error()->status;
			}

			float nudge_up_loss = 0.0;
			s = tensor_item_f32(loss->value, &nudge_up_loss);
			if (s != TENSOR_OK) {
				tensor_set_flat_f32(m->parameters[i].parameter->value, j, weight);
				tape_free(t);
				return s;
			}

			tape_reset(t);

			// nudge down - record loss
			s = tensor_set_flat_f32(m->parameters[i].parameter->value, j, weight - cfg->eps);
			if (s != TENSOR_OK) {
				tensor_set_flat_f32(m->parameters[i].parameter->value, j, weight);
				tape_free(t);
				return s;
			}
			loss = obj_fn(ctx_obj_fn, t);
			if (loss == NULL) {
				tensor_set_flat_f32(m->parameters[i].parameter->value, j, weight);
				tape_free(t);
				return tensor_last_error()->status;
			}

			float nudge_down_loss = 0.0;
			s = tensor_item_f32(loss->value, &nudge_down_loss);
			if (s != TENSOR_OK) {
				tensor_set_flat_f32(m->parameters[i].parameter->value, j, weight);
				tape_free(t);
				return s;
			}
			tape_reset(t);

			// rest the weight
			s = tensor_set_flat_f32(m->parameters[i].parameter->value, j, weight);
			if (s != TENSOR_OK) {
				tape_free(t);
				return s;
			}

			double g_numerical = (nudge_up_loss - nudge_down_loss) / (2 * cfg->eps);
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

			double criterion = (absolute_error / tolerance);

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
	if (report->passed) {
		printf("gradient check " COLOR_GREEN "passed" COLOR_RESET ", number of total checks performed: %zu.\n", report->n_checked);
	} else {
		printf("gradient check " COLOR_RED "failed." COLOR_RESET "\n");
		printf("number of checks failed: %zu out of total checks: %zu\n", report->n_failed, report->n_checked);
		printf("gradients had non-finite values (Inf/NaN): %s\n", report->had_non_finite ? "true" : "false");
		printf("maximum absolute error: %lf (largest |analytical - numerical| seen)\n", report->max_abs_err);
		printf("maximum relative error: %lf (largest relative error seen)\n", report->max_rel_err);
		printf("worst parameter name: %s\n", report->worst_param_name);
		printf("worst parameter index: %zu (index into the mdel's parameter list)\n", report->worst_param_idx);
		printf("worst element index: %zu (flat element offset inside that parameter tensor)\n", report->worst_elem_idx);
		printf("worst analytical gradient: %lf (what tape_backward computed)\n", report->worst_analytical);
		printf("worst numerical gradient: %lf (what (L(w+eps) - L(w-eps)) / (2*eps) computed)\n", report->worst_numerical);
	}
}
