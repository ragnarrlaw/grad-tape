#include "lib.h"
#include "loader.h"
#include <float.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

struct linear {
	struct node *w;
	struct node *b;
};

struct ctx {
	struct tensor *inputs;
	struct tensor *labels;
	struct linear *l1;
	struct linear *l2;
};

struct node *mnist_forward_fn(struct ctx *ctx_obj, struct tape *tape) {
	struct node *inputs = node_init_input(tape, ctx_obj->inputs);
	node_init_input(tape, ctx_obj->labels);
	struct node *o1 = linear_apply(tape, ctx_obj->l1->w, ctx_obj->l1->b, inputs);
	struct node *o2 = node_op_relu(tape, o1);
	return linear_apply(tape, ctx_obj->l2->w, ctx_obj->l2->b, o2);
}

int main(void) {

	struct rand_state *rs = NULL;
	struct tape *t = NULL;
	struct model *m = NULL;
	enum tensor_status s = TENSOR_OK;
	struct tensor *test_images = NULL;
	struct tensor *test_labels = NULL;
	struct tensor *test_images_reshape = NULL;

	test_images = idx_loader("./examples/3-mnist/data/mnist/t10k-images-idx3-ubyte");
	if (test_images == NULL) {
		goto cleanup;
	}

	test_labels = idx_loader("./examples/3-mnist/data/mnist/t10k-labels-idx1-ubyte");
	if (test_labels == NULL) {
		goto cleanup;
	}

	rs = rng_from_seed(42);
	if (rs == NULL) {
		goto cleanup;
	}

	t = tape_init(10);
	if (t == NULL) {
		goto cleanup;
	}

	m = model_init(DATA_TYPE_FLOAT32);
	if (m == NULL) {
		goto cleanup;
	}

	struct linear l1;
	struct linear l2;

	s = linear_init_param(m, rs, 784, 128, "linear1", &l1.w, &l1.b);
	if (s != TENSOR_OK) {
		goto cleanup;
	}

	s = linear_init_param(m, rs, 128, 10, "linear2", &l2.w, &l2.b);
	if (s != TENSOR_OK) {
		goto cleanup;
	}

	s = model_load_safetensors(m, "./examples/3-mnist/train/mnist_8.safetensors");
	if (s != TENSOR_OK) {
		goto cleanup;
	}

	test_images_reshape = tensor_reshape(test_images, 2, (size_t[2]){10000, 784});
	if (test_images_reshape == NULL) {
		goto cleanup;
	}

	struct tensor *test_inputs_cast = tensor_init(DATA_TYPE_FLOAT32, 2, (size_t[2]){10000, 784});
	if (test_inputs_cast == NULL) {
		goto cleanup;
	}

	s = tensor_cast_affine(test_images_reshape, (1.0 / 255.0), 0.0, test_inputs_cast);
	if (s != TENSOR_OK) {
		tensor_free(test_inputs_cast);
		goto cleanup;
	}

	struct tensor *test_labels_cast = tensor_init(DATA_TYPE_INT64, 2, (size_t[2]){10000, 1});
	if (test_labels_cast == NULL) {
		tensor_free(test_inputs_cast);
		goto cleanup;
	}

	s = tensor_cast(test_labels, test_labels_cast);
	if (s != TENSOR_OK) {
		tensor_free(test_inputs_cast);
		tensor_free(test_labels_cast);
		goto cleanup;
	}

	struct ctx c = {.labels = test_labels_cast, .inputs = test_inputs_cast, .l1 = &l1, .l2 = &l2};
	struct node *output = mnist_forward_fn(&c, t);
	if (output == NULL) {
		goto cleanup;
	}

	struct tensor *argmax_out = tensor_init_zero(DATA_TYPE_INT64, 2, (size_t[2]){10000, 1});
	if (argmax_out == NULL) {
		goto cleanup;
	}

	s = tensor_argmax_along_axis(node_values(output), 1, argmax_out);
	if (s != TENSOR_OK) {
		tensor_free(argmax_out);
		goto cleanup;
	}

	size_t is_correct = 0;

	s = tensor_count_equal(test_labels_cast, argmax_out, &is_correct);
	if (s != TENSOR_OK) {
		tensor_free(argmax_out);
		goto cleanup;
	}
	tensor_free(argmax_out);

	float pass_rate = (float)(is_correct / 10000.00) * 100;

	printf("matched: %zu out of: %d, match percentage: %lf\n", is_correct, 10000, pass_rate);

	tensor_free(test_labels);
	tensor_free(test_images_reshape);
	tensor_free(test_images);
	model_free(m);
	tape_free(t);
	rng_free(rs);
	return EXIT_SUCCESS;

cleanup:
	tensor_error_handler_print(tensor_last_error());
	tensor_free(test_labels);
	tensor_free(test_images_reshape);
	tensor_free(test_images);
	model_free(m);
	tape_free(t);
	rng_free(rs);
	return EXIT_FAILURE;
}
