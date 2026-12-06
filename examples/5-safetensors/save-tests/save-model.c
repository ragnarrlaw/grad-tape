#include "lib.h"
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

// clang-format off
static const float house_features[8 * 3] = {
	/* size, bedrooms, age */
	0.8f, 2.0f, 3.0f,
	1.2f, 3.0f, 1.0f,
	1.5f, 3.0f, 2.0f,
	2.0f, 4.0f, 0.5f,
	0.6f, 1.0f, 4.0f,
	1.0f, 2.0f, 1.5f,
	2.5f, 5.0f, 2.5f,
	1.8f, 4.0f, 3.5f,
};
static const float house_prices[8 * 1] = {1.7f, 3.0f, 3.25f, 4.6f, 0.9f, 2.3f, 5.25f, 3.7f};
// clang-format on

struct linear {
	struct node *W;
	struct node *b;
};

struct mlp {
	struct model *model;
	struct linear *l_1;
	struct linear *l_2;
};

struct mlp_ctx {
	struct mlp *net;
	struct tensor *inputs;
	struct tensor *labels;
};

struct node *mlp_objective_fn(void *ctx_obj, struct tape *tape) {
	struct mlp_ctx *ctx = (struct mlp_ctx *)ctx_obj;
	struct node *inputs = node_init_input(tape, tensor_copy(ctx->inputs));
	struct node *labels = node_init_input(tape, tensor_copy(ctx->labels));
	struct node *l1_logits = linear_apply(tape, ctx->net->l_1->W, ctx->net->l_1->b, inputs);
	struct node *activation = node_op_relu(tape, l1_logits);
	struct node *predictions = linear_apply(tape, ctx->net->l_2->W, ctx->net->l_2->b, activation);
	return node_op_mse(tape, predictions, labels);
}

int main(void) {
	const size_t l1_in = 3;
	const size_t l1_out = 10;
	const size_t l2_out = 1;
	const size_t batch_size = 8;

	struct rand_state *rs = rng_from_seed(42);
	struct tape *t = tape_init(10);

	struct tensor *inputs = tensor_wrap(DATA_TYPE_FLOAT32, (void *)house_features, sizeof(float) * l1_in * batch_size, 2, (size_t[2]){batch_size, l1_in}, NULL);
	struct tensor *targets = tensor_wrap(DATA_TYPE_FLOAT32, (void *)house_prices, sizeof(float) * batch_size, 2, (size_t[2]){batch_size, 1}, NULL);

	struct linear l_1;
	struct linear l_2;

	struct model *m = model_init(DATA_TYPE_FLOAT32);

	enum tensor_status s = linear_init_param(m, rs, l1_in, l1_out, "l1", &l_1.W, &l_1.b);
	if (s != TENSOR_OK) {
		tensor_free(inputs);
		tensor_free(targets);
		model_free(m);
		rng_free(rs);
		tape_free(t);
		tensor_error_handler_print(tensor_last_error());
		return EXIT_FAILURE;
	}

	s = linear_init_param(m, rs, l1_out, l2_out, "l2", &l_2.W, &l_2.b);
	if (s != TENSOR_OK) {
		tensor_free(inputs);
		tensor_free(targets);
		model_free(m);
		rng_free(rs);
		tape_free(t);
		tensor_error_handler_print(tensor_last_error());
		return EXIT_FAILURE;
	}

	struct mlp mlp = {
		.model = m,
		.l_1 = &l_1,
		.l_2 = &l_2,
	};

	for (size_t epoch = 0; epoch < 2001; epoch++) {
		struct mlp_ctx ctx = {.net = &mlp, .inputs = inputs, .labels = targets};
		model_zero_grad(m);
		struct node *loss = mlp_objective_fn(&ctx, t);
		if (loss == NULL || tape_backward(t, loss) != TENSOR_OK) {
			tensor_error_handler_print(tensor_last_error());
			break;
		}
		if (epoch == 0 || epoch == 9 || epoch == 99 || epoch == 999 || epoch == 1999) {
			float value = 0.0f;
			tensor_item_f32(node_values(loss), &value);
			printf("epoch %zu: loss %.6f\n", epoch + 1, value);
		}
		model_sgd_update(m, 0.02);
		tape_reset(t);
	}

	node_values(l_1.W);
	node_values(l_1.b);

	struct mlp_ctx ctx = {.net = &mlp, .inputs = inputs, .labels = targets};
	struct gradient_check_config gc_conf = {
		.eps = 1e-3,
		.rtol = 1e-2,
		.atol = 1e-3,
	};

	struct gradient_check_report report = {0};

	s = grad_check(m, mlp_objective_fn, &ctx, &gc_conf, &report);
	if (s != TENSOR_OK) {
		tensor_error_handler_print(tensor_last_error());
		tensor_free(inputs);
		tensor_free(targets);

		model_free(m);
		rng_free(rs);
		tape_free(t);
		return EXIT_FAILURE;
	}

	tensor_free(inputs);
	tensor_free(targets);
  
  s = model_save_safetensors(m, "./examples/5-safetensors/save-tests/mlp-housing.safetensors");
  if (s != TENSOR_OK) {
    tensor_error_handler_fn(tensor_last_tensor());
  }

	model_free(m);
	rng_free(rs);
	tape_free(t);

	return EXIT_SUCCESS;
}
