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
	struct linear *l;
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
	struct node *predictions = linear_apply(tape, ctx->net->l->W, ctx->net->l->b, inputs);
	return node_op_mse(tape, predictions, labels);
}

int main(void) {
	const size_t in_features = 3;
	const size_t batch_size = 8;

	struct rand_state *rs = rng_from_seed(42);
	struct tape *t = tape_init(10);

	struct tensor *inputs = tensor_wrap(DATA_TYPE_FLOAT32, (void *)house_features, sizeof(float) * in_features * batch_size, 2, (size_t[2]){batch_size, in_features}, NULL);
	struct tensor *targets = tensor_wrap(DATA_TYPE_FLOAT32, (void *)house_prices, sizeof(float) * batch_size, 2, (size_t[2]){batch_size, 1}, NULL);

	struct linear l;

	struct model *m = model_init(DATA_TYPE_FLOAT32);

	enum tensor_status s = linear_init_param(m, rs, in_features, 1, "linear", &l.W, &l.b);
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
		.l = &l,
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

	node_values(l.W);
	node_values(l.b);

	tensor_free(inputs);
	tensor_free(targets);

	model_free(m);
	rng_free(rs);
	tape_free(t);

	return EXIT_SUCCESS;
}
