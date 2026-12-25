#include "lib.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

struct linear {
	struct node *W;
	struct node *b;
};

struct net {
	struct model *m;
	struct linear *l_1;
	struct linear *l_2;
	struct linear *l_3;
};

struct net_ctx {
	struct net *n;
	struct tensor *inputs;
	struct tensor *labels;
};

struct node *net_objective_fn(void *ctx_obj, struct tape *t) {
	struct net_ctx *ctx = (struct net_ctx *)ctx_obj;
	struct node *inputs = node_init_input(t, ctx->inputs);
	struct node *labels = node_init_input(t, ctx->labels);
	struct node *l1_out = linear_apply(t, ctx->n->l_1->W, ctx->n->l_1->b, inputs);
	struct node *l1_tanh_out = node_op_tanh(t, l1_out);
	struct node *l2_out = linear_apply(t, ctx->n->l_2->W, ctx->n->l_2->b, l1_tanh_out);
	struct node *l2_tanh_out = node_op_tanh(t, l2_out);
	struct node *predictions = linear_apply(t, ctx->n->l_3->W, ctx->n->l_3->b, l2_tanh_out);
	return node_op_mse(t, predictions, labels);
}

int main(void) {

	struct rand_state *rs = NULL;
	struct tensor *input_t = NULL;
	struct tensor *label_t = NULL;
	struct tape *t = NULL;
	struct model *m = NULL;

	// generate dataset, 100 inputs, 100 labels
	// two features
	size_t data_points = 100;
	size_t input_features = 2;
	size_t l1_out = 2;
	size_t l2_out = 4;
	size_t l3_out = 1;

	float scale = 0.05;

	float inputs[100 * 2] = {0};
	float labels[1 * 100] = {0};

	rs = rng_from_seed(42);

	for (size_t i = 0; i < data_points; i++) {
		int corner = rng_uniform_int(rs, 4); // -1, -1 -> 0 || -1, +1 -> 1 || +1, +1 -> 0 || +1, -1 -> 1
		float alpha = 0.0f;
		float beta = 0.0f;
		rng_normal_f32(rs, 0, 1, &alpha, &beta);
		alpha = scale * alpha;
		beta = scale * beta;
		if (corner == 0) {
			inputs[i * 2 + 0] = -1 + alpha;
			inputs[i * 2 + 1] = -1 + beta;
			labels[i] = 0;
		} else if (corner == 1) {
			inputs[i * 2 + 0] = -1 + alpha;
			inputs[i * 2 + 1] = +1 + beta;
			labels[i] = 1;
		} else if (corner == 2) {
			inputs[i * 2 + 0] = +1 + alpha;
			inputs[i * 2 + 1] = +1 + beta;
			labels[i] = 0;
		} else {
			inputs[i * 2 + 0] = +1 + alpha;
			inputs[i * 2 + 1] = -1 + beta;
			labels[i] = 1;
		}
	}

	input_t = tensor_wrap(DATA_TYPE_FLOAT32, inputs, (sizeof(float)) * 200, 2, (size_t[2]){100, 2}, NULL);
	if (input_t == NULL) {
		tensor_error_handler_print(tensor_last_error());
		goto cleanup;
	}

	label_t = tensor_wrap(DATA_TYPE_FLOAT32, labels, (sizeof(float)) * 100, 2, (size_t[2]){100, 1}, NULL);
	if (label_t == NULL) {
		tensor_error_handler_print(tensor_last_error());
		goto cleanup;
	}

	t = tape_init(20);
	m = model_init(DATA_TYPE_FLOAT32);
	struct linear l_1 = {0};
	struct linear l_2 = {0};
	struct linear l_3 = {0};

	linear_init_param(m, rs, input_features, l1_out, "l1", &l_1.W, &l_1.b);
	linear_init_param(m, rs, l1_out, l2_out, "l2", &l_2.W, &l_2.b);
	linear_init_param(m, rs, l2_out, l3_out, "l3", &l_3.W, &l_3.b);

	struct net n = {
		.m = m,
		.l_1 = &l_1,
		.l_2 = &l_2,
		.l_3 = &l_3,
	};

	for (size_t epoch = 0; epoch < 4001; epoch++) {
		model_zero_grad(m);
		float loss_value = 0.0f;
		for (size_t batch = 0; batch < 10; batch++) {
			size_t slice_start = batch * 10;
			size_t slice_end = slice_start + 10;

			struct tensor *input_slice = tensor_slice_dim(input_t, 0, slice_start, slice_end, 1);
			struct tensor *label_slice = tensor_slice_dim(label_t, 0, slice_start, slice_end, 1);

			struct net_ctx ctx = {.n = &n, .inputs = input_slice, .labels = label_slice};

			struct node *loss = net_objective_fn(&ctx, t);
			if (loss == NULL || tape_backward(t, loss) != TENSOR_OK) {
				tensor_error_handler_print(tensor_last_error());
				break;
			}
			tensor_item_f32(node_values(loss), &loss_value);
			tape_reset(t);
		}
		if (epoch == 0 || epoch == 9 || epoch == 99 || epoch == 999 || epoch == 1999 || epoch == 2999 || epoch == 3999) {
			printf("epoch %zu: loss %.6f\n", epoch + 1, loss_value);
		}
		model_sgd_update(m, 0.02f);
	}

cleanup:
	tape_free(t);
	model_free(m);
	tensor_free(input_t);
	tensor_free(label_t);
	rng_free(rs);
	return EXIT_SUCCESS;
}
