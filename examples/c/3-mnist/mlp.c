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

typedef struct node *(*forward_fn)(struct ctx *ctx_obj, struct tape *tape);

struct node *mnist_forward_fn(struct ctx *ctx_obj, struct tape *tape);
struct node *mnist_obj_fn(void *ctx_obj, struct tape *tape);

enum tensor_status train(struct tensor *inputs, struct tensor *labels, objective_fn obj_fn, size_t epochs, size_t batch_size, struct tensor *images_validation, struct tensor *label_validation);

int main(void) {
	struct tensor *images = NULL;
	struct tensor *labels = NULL;
	struct tensor *images_train = NULL;
	struct tensor *images_validation = NULL;
	struct tensor *labels_train = NULL;
	struct tensor *labels_validation = NULL;
	enum tensor_status s = TENSOR_OK;

	images = idx_loader("./examples/3-mnist/data/mnist/train-images-idx3-ubyte");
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
	if (images_validation == NULL) {
		goto cleanup;
	}

	labels = idx_loader("./examples/3-mnist/data/mnist/train-labels-idx1-ubyte");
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
	if (labels_validation == NULL) {
		goto cleanup;
	}
	s = train(images_train, labels_train, mnist_obj_fn, 10, 64, images_validation, labels_validation);
	if (s != TENSOR_OK) {
		goto cleanup;
	}

	tensor_free(labels_validation);
	tensor_free(labels_train);
	tensor_free(labels);
	tensor_free(images_validation);
	tensor_free(images_train);
	tensor_free(images);

	return EXIT_SUCCESS;

cleanup:
	tensor_error_handler_print(tensor_last_error());
	tensor_free(labels_validation);
	tensor_free(labels_train);
	tensor_free(labels);
	tensor_free(images_validation);
	tensor_free(images_train);
	tensor_free(images);
	return EXIT_FAILURE;
}

struct node *mnist_forward_fn(struct ctx *ctx_obj, struct tape *tape) {
	struct node *inputs = node_init_input(tape, ctx_obj->inputs);
	node_init_input(tape, ctx_obj->labels);
	struct node *o1 = linear_apply(tape, ctx_obj->l1->w, ctx_obj->l1->b, inputs);
	struct node *o2 = node_op_relu(tape, o1);
	return linear_apply(tape, ctx_obj->l2->w, ctx_obj->l2->b, o2);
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

// clang-format off
enum tensor_status train(
  struct tensor *inputs, 
  struct tensor *labels, 
  objective_fn obj_fn, size_t epochs, size_t batch_size, 
  struct tensor *images_validation, struct tensor *label_validation
) {
	// clang-format on

	struct rand_state *rs = NULL;
	struct tape *t = NULL;
	struct model *m = NULL;
	enum tensor_status s = TENSOR_OK;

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

	float pass_rate = -FLT_MAX;

	for (size_t epoch = 0; epoch < epochs; epoch++) {
		struct tensor *perm = NULL;

		perm = tensor_init_randperm_i64(rs, 55000); // [1, 55000]
		if (perm == NULL) {
			goto cleanup;
		}

		double epoch_loss = 0.0;
		float loss = 0.0f;
		size_t runs = (55000 + batch_size - 1) / batch_size;
		for (size_t batch = 0; batch < runs; batch++) {
			struct tensor *indices = NULL;
			struct tensor *image_slice = NULL;
			struct tensor *input_reshape = NULL;
			struct tensor *input_cast = NULL;
			struct tensor *label_slice = NULL;
			struct tensor *label_cast = NULL;

			model_zero_grad(m);
			size_t start = batch * batch_size;
			size_t end = batch < runs - 1 ? start + batch_size : 55000;
			// inputs
			indices = tensor_slice_dim(perm, 1, start, end, 1);
			if (indices == NULL) {
				tensor_free(label_cast);
				tensor_free(label_slice);
				tensor_free(input_cast);
				tensor_free(input_reshape);
				tensor_free(image_slice);
				tensor_free(indices);
				tensor_free(perm);
				goto cleanup;
			}
			image_slice = tensor_init(DATA_TYPE_UINT8, 3, (size_t[3]){end - start, 28, 28});
			if (image_slice == NULL) {
				tensor_free(label_cast);
				tensor_free(label_slice);
				tensor_free(input_cast);
				tensor_free(input_reshape);
				tensor_free(image_slice);
				tensor_free(indices);
				tensor_free(perm);
				goto cleanup;
			}
			s = tensor_index_select(inputs, 0, indices, image_slice);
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
			input_reshape = tensor_reshape(image_slice, 2, (size_t[2]){end - start, 784});
			if (input_reshape == NULL) {
				tensor_free(label_cast);
				tensor_free(label_slice);
				tensor_free(input_cast);
				tensor_free(input_reshape);
				tensor_free(image_slice);
				tensor_free(indices);
				tensor_free(perm);
				goto cleanup;
			}
			input_cast = tensor_init(DATA_TYPE_FLOAT32, 2, (size_t[2]){end - start, 784});
			if (input_cast == NULL) {
				tensor_free(label_cast);
				tensor_free(label_slice);
				tensor_free(input_cast);
				tensor_free(input_reshape);
				tensor_free(image_slice);
				tensor_free(indices);
				tensor_free(perm);
				goto cleanup;
			}
			s = tensor_cast_affine(input_reshape, (1.0 / 255.0), 0.0, input_cast);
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
			// labels
			label_slice = tensor_init(DATA_TYPE_UINT8, 2, (size_t[2]){end - start, 1});
			if (label_slice == NULL) {
				tensor_free(label_cast);
				tensor_free(label_slice);
				tensor_free(input_cast);
				tensor_free(input_reshape);
				tensor_free(image_slice);
				tensor_free(indices);
				tensor_free(perm);
				goto cleanup;
			}
			s = tensor_index_select(labels, 0, indices, label_slice);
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
			label_cast = tensor_init(DATA_TYPE_INT64, 2, (size_t[2]){end - start, 1});
			if (label_cast == NULL) {
				tensor_free(label_cast);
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
			struct node *l = obj_fn(&c, t);
			if (l == NULL || tape_backward(t, l) != TENSOR_OK) {
				tensor_free(label_slice);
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
			s = tensor_item_f32(node_values(l), &loss);
			if (s != TENSOR_OK) {
				tensor_free(perm);
				goto cleanup;
			}
			epoch_loss += loss;
			tape_reset(t);
			model_sgd_update(m, 0.1f);
		}
		tape_reset(t);

		struct tensor *validation_input_cast = NULL;
		struct tensor *validation_label_cast = NULL;
		struct tensor *validation_input_reshape = NULL;
		struct tensor *argmax_out = NULL;

		validation_input_cast = tensor_init(DATA_TYPE_FLOAT32, 2, (size_t[2]){5000, 784});
		if (validation_input_cast == NULL) {
			tensor_free(validation_label_cast);
			tensor_free(validation_input_cast);
			tensor_free(validation_input_reshape);
			tensor_free(argmax_out);
			tensor_free(perm);
			goto cleanup;
		}

		validation_input_reshape = tensor_reshape(images_validation, 2, (size_t[2]){5000, 784});
		if (validation_input_reshape == NULL) {
			tensor_free(validation_label_cast);
			tensor_free(validation_input_cast);
			tensor_free(validation_input_reshape);
			tensor_free(argmax_out);
			tensor_free(perm);
			goto cleanup;
		}

		s = tensor_cast_affine(validation_input_reshape, (1.0 / 255.0), 0.0, validation_input_cast);
		if (s != TENSOR_OK) {
			tensor_free(validation_label_cast);
			tensor_free(validation_input_cast);
			tensor_free(validation_input_reshape);
			tensor_free(argmax_out);
			tensor_free(perm);
			goto cleanup;
		}

		validation_label_cast = tensor_init(DATA_TYPE_INT64, 2, (size_t[2]){5000, 1});
		if (validation_label_cast == NULL) {
			tensor_free(validation_label_cast);
			tensor_free(validation_input_cast);
			tensor_free(validation_input_reshape);
			tensor_free(argmax_out);
			tensor_free(perm);
			goto cleanup;
		}

		s = tensor_cast(label_validation, validation_label_cast);
		if (s != TENSOR_OK) {
			tensor_free(validation_label_cast);
			tensor_free(validation_input_cast);
			tensor_free(validation_input_reshape);
			tensor_free(argmax_out);
			tensor_free(perm);
			goto cleanup;
		}

		struct ctx c = {.inputs = validation_input_cast, .labels = validation_label_cast, .l1 = &l1, .l2 = &l2};
		size_t is_correct = 0;
		struct node *output = mnist_forward_fn(&c, t);
		if (output == NULL) {
			tensor_free(validation_input_reshape);
			tensor_free(argmax_out);
			tensor_free(perm);
			goto cleanup;
		}

		argmax_out = tensor_init_zero(DATA_TYPE_INT64, 2, (size_t[2]){5000, 1});
		if (argmax_out == NULL) {
			tensor_free(validation_input_reshape);
			tensor_free(argmax_out);
			tensor_free(perm);
			goto cleanup;
		}

		s = tensor_argmax_along_axis(node_values(output), 1, argmax_out);
		if (s != TENSOR_OK) {
			tensor_free(validation_input_reshape);
			tensor_free(argmax_out);
			tensor_free(perm);
			goto cleanup;
		}

		s = tensor_count_equal(validation_label_cast, argmax_out, &is_correct);
		if (s != TENSOR_OK) {
			tensor_free(validation_input_reshape);
			tensor_free(argmax_out);
			tensor_free(perm);
			goto cleanup;
		}

		float current_pass_rate = (float)(is_correct / 5000.00) * 100;

		if (pass_rate < current_pass_rate) {
			char buffer[4096] = {0};
			snprintf(buffer, sizeof(buffer), "./examples/3-mnist/train/mnist_%zu.safetensors", epoch + 1);
			model_save_safetensors(m, buffer);
			pass_rate = current_pass_rate;
		}
		printf("current epoch: %zu, epoch loss %g\n", epoch + 1, epoch_loss / runs);
		printf("matched: %zu out of: %d, match percentage: %lf\n", is_correct, 5000, current_pass_rate);

		tensor_free(validation_input_reshape);
		tensor_free(argmax_out);
		tape_reset(t);
		tensor_free(perm);
	}

cleanup:
	tape_free(t);
	model_free(m);
	rng_free(rs);
	return s;
}
