#include "lib.h"
#include "loader.h"
#include <float.h>
#include <stddef.h>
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

struct node *mnist_forward_fn(void *ctx_obj, struct tape *tape) {
	struct ctx *c = (struct ctx *)ctx_obj;
	struct node *inputs = node_init_input(tape, c->inputs);
	struct node *labels = node_init_input(tape, c->labels);
	struct node *o1 = linear_apply(tape, c->l1->w, c->l1->b, inputs);
	struct node *o2 = node_op_relu(tape, o1);
	return linear_apply(tape, c->l2->w, c->l2->b, o2);
}

struct node *mnist_obj_fn(void *ctx_obj, struct tape *tape) {
	struct ctx *c = (struct ctx *)ctx_obj;
	struct node *inputs = node_init_input(tape, c->inputs);
	struct node *labels = node_init_input(tape, c->labels);
	struct node *o1 = linear_apply(tape, c->l1->w, c->l1->b, inputs);
	struct node *o2 = node_op_relu(tape, o1);
	struct node *o3 = linear_apply(tape, c->l2->w, c->l2->b, o2);
	struct node *loss = node_op_softmax_cross_entropy_hard_labels(tape, o3, labels);
	return loss;
}

int main(void) {
	struct tensor *images = NULL;
	struct tensor *labels = NULL;
	struct tensor *images_train = NULL;
	struct tensor *images_validation = NULL;
	struct tensor *labels_train = NULL;
	struct tensor *labels_validation = NULL;
	struct model *m = NULL;
	struct tape *t = NULL;
	struct rand_state *rs = NULL;
	enum tensor_status s = TENSOR_OK;

	images = idx_loader("/home/bobby/playground/grad-tape/examples/3-mnist/data/mnist/train-images-idx3-ubyte");
	if (images == NULL) {
		goto cleanup;
	}

	struct tensor_info images_info;
	s = tensor_info(images, &images_info);
	if (s != TENSOR_OK) {
		goto cleanup;
	}
	tensor_info_print(&images_info);

	images_train = tensor_slice_dim(images, 0, 0, 55000, 1);
	if (images_train == NULL) {
		goto cleanup;
	}

	images_validation = tensor_slice_dim(images, 0, 55000, 60000, 1);
	if (images_train == NULL) {
		goto cleanup;
	}

	labels = idx_loader("/home/bobby/playground/grad-tape/examples/3-mnist/data/mnist/train-labels-idx1-ubyte");
	if (labels == NULL) {
		goto cleanup;
	}

	struct tensor_info labels_info;
	s = tensor_info(labels, &labels_info);
	if (s != TENSOR_OK) {
		goto cleanup;
	}
	tensor_info_print(&labels_info);

	labels_train = tensor_slice_dim(labels, 0, 0, 55000, 1);
	if (labels_train == NULL) {
		goto cleanup;
	}

	labels_validation = tensor_slice_dim(labels, 0, 55000, 60000, 1);
	if (labels_train == NULL) {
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

	size_t batch_size = 64;
	float min_loss = FLT_MAX;

	for (size_t epoch = 0; epoch < 10; epoch++) {
		struct tensor *perm = tensor_init_randperm_i64(rs, 55000); // [1, 55000]
		float loss = 0.0f;
		size_t runs = (55000 + batch_size - 1) / batch_size;
		for (size_t batch = 0; batch < runs; batch++) {
			model_zero_grad(m);
			size_t start = batch * batch_size;
			size_t end = batch < runs - 1 ? start + batch_size : 55000;
			// inputs
			struct tensor *indices = tensor_slice_dim(perm, 1, start, end, 1);
			if (indices == NULL) {
				tensor_free(perm);
				goto cleanup;
			}
			struct tensor *image_slice = tensor_init(DATA_TYPE_UINT8, 3, (size_t[3]){end - start, 28, 28});
			if (image_slice == NULL) {
				tensor_free(indices);
				tensor_free(perm);
				goto cleanup;
			}
			s = tensor_index_select(images_train, 0, indices, image_slice);
			if (s != TENSOR_OK) {
				tensor_free(image_slice);
				tensor_free(indices);
				tensor_free(perm);
				goto cleanup;
			}
			struct tensor *input_reshape = tensor_reshape(image_slice, 2, (size_t[2]){end - start, 784});
			if (input_reshape == NULL) {
				tensor_free(image_slice);
				tensor_free(indices);
				tensor_free(perm);
				goto cleanup;
			}
			struct tensor *input_cast = tensor_init(DATA_TYPE_FLOAT32, 2, (size_t[2]){end - start, 784});
			if (input_cast == NULL) {
				tensor_free(input_reshape);
				tensor_free(image_slice);
				tensor_free(indices);
				tensor_free(perm);
				goto cleanup;
			}
			s = tensor_cast_affine(input_reshape, (1.0 / 255.0), 0.0, input_cast);
			if (s != TENSOR_OK) {
				tensor_free(input_cast);
				tensor_free(input_reshape);
				tensor_free(image_slice);
				tensor_free(indices);
				tensor_free(perm);
				goto cleanup;
			}
			// labels
			struct tensor *label_slice = tensor_init(DATA_TYPE_UINT8, 2, (size_t[2]){end - start, 1});
			if (label_slice == NULL) {
				tensor_free(input_cast);
				tensor_free(input_reshape);
				tensor_free(image_slice);
				tensor_free(indices);
				tensor_free(perm);
				goto cleanup;
			}
			s = tensor_index_select(labels_train, 0, indices, label_slice);
			if (s != TENSOR_OK) {
				tensor_free(label_slice);
				tensor_free(input_cast);
				tensor_free(input_reshape);
				tensor_free(image_slice);
				tensor_free(indices);
				tensor_free(perm);
				goto cleanup;
			}
			struct tensor *label_cast = tensor_init(DATA_TYPE_INT64, 2, (size_t[2]){end - start, 1});
			if (label_cast == NULL) {
				tensor_free(label_slice);
				tensor_free(input_cast);
				tensor_free(input_reshape);
				tensor_free(image_slice);
				tensor_free(indices);
				tensor_free(perm);
				goto cleanup;
			}
			s = tensor_cast(label_slice, label_cast);
			if (s != TENSOR_OK) {
				tensor_free(label_cast);
				tensor_free(label_slice);
				tensor_free(input_cast);
				tensor_free(input_reshape);
				tensor_free(image_slice);
				tensor_free(indices);
				tensor_free(perm);
				goto cleanup;
			}

			struct ctx c = {.labels = label_cast, .inputs = input_cast, .l1 = &l1, .l2 = &l2};
			struct node *l = mnist_obj_fn(&c, t);
			if (l == NULL || tape_backward(t, l) != TENSOR_OK) {
				tensor_error_handler_print(tensor_last_error());
				tensor_free(label_cast);
				tensor_free(label_slice);
				tensor_free(input_cast);
				tensor_free(input_reshape);
				tensor_free(image_slice);
				tensor_free(indices);
				tensor_free(perm);
				goto cleanup;
			}
			tensor_free(label_slice);
			tensor_free(input_reshape);
			tensor_free(image_slice);
			tensor_free(indices);
			tensor_item_f32(node_values(l), &loss);
			tape_reset(t);
			model_sgd_update(m, 0.1f);
		}
		if (min_loss > loss) {
			model_save_safetensors(m, "/home/bobby/playground/grad-tape/examples/3-mnist/train/mnist.safetensors");
			printf("current best loss at epoch %zu: loss %g\n", epoch + 1, loss);
			min_loss = loss;
		}
		printf("epoch %zu: loss %g\n", epoch + 1, loss);
		tensor_free(perm);
	}

	tape_free(t);
	model_free(m);
	tensor_free(labels_validation);
	tensor_free(images_validation);
	tensor_free(labels_train);
	tensor_free(images_train);
	tensor_free(labels);
	tensor_free(images);
	rng_free(rs);

	return EXIT_SUCCESS;

cleanup:
	tensor_error_handler_print(tensor_last_error());
	tape_free(t);
	model_free(m);
	tensor_free(labels_validation);
	tensor_free(images_validation);
	tensor_free(labels_train);
	tensor_free(images_train);
	tensor_free(labels);
	tensor_free(images);
	rng_free(rs);
	return EXIT_FAILURE;
}
