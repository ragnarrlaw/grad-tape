#include "lib.h"
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

// before running this run the python file in this folder to generate the necessary files for testing -> $ python3 to-load.py

void load_reversed_model(void);
void load_gap_model(void);
void load_missing_model(void);
void load_transposed_model(void);

int main(void) {
	load_reversed_model();
	load_gap_model();		 // this must fail with an error message saying there is a gap between tensors in the file
	load_missing_model();	 // this must fail with an error message saying, two parameters required only one given in the file
	load_transposed_model(); // this must fail with an error message saying, the weights parameters have different shapes in the file and the list of parameters
	return EXIT_SUCCESS;
}

void load_reversed_model(void) {
	struct model *m = NULL;
	struct tensor *fc1_weight = NULL;
	struct tensor *fc1_bias = NULL;
	enum tensor_status s = TENSOR_OK;

	m = model_init(DATA_TYPE_FLOAT32);
	if (m == NULL) {
		tensor_error_handler_print(tensor_last_error());
		return;
	}
	fc1_weight = tensor_init(DATA_TYPE_FLOAT32, 2, (size_t[2]){3, 4});
	if (fc1_weight == NULL) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}
	struct node *node_fc1_weight = model_add_parameter(m, "fc1.weight", fc1_weight);
	if (node_fc1_weight == NULL) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}

	fc1_bias = tensor_init(DATA_TYPE_FLOAT32, 2, (size_t[2]){1, 4});
	if (fc1_bias == NULL) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}
	struct node *node_fc1_bias = model_add_parameter(m, "fc1.bias", fc1_bias);
	if (node_fc1_bias == NULL) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}

	s = model_load_safetensors(m, "/home/bobby/playground/grad-tape/examples/5-safetensors/load-tests/reversed.safetensors");
	if (s != TENSOR_OK) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}

	struct tensor_info fc1_w_info;
	tensor_info(fc1_weight, &fc1_w_info);
	tensor_info_print(&fc1_w_info);

	struct tensor_info fc1_b_info;
	tensor_info(fc1_bias, &fc1_b_info);
	tensor_info_print(&fc1_b_info);

	model_free(m);
}

void load_gap_model(void) {
	struct model *m = NULL;
	struct tensor *fc1_weight = NULL;
	struct tensor *fc1_bias = NULL;
	enum tensor_status s = TENSOR_OK;

	m = model_init(DATA_TYPE_FLOAT32);
	if (m == NULL) {
		tensor_error_handler_print(tensor_last_error());
		return;
	}
	fc1_weight = tensor_init(DATA_TYPE_FLOAT32, 2, (size_t[2]){3, 4});
	if (fc1_weight == NULL) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}
	struct node *node_fc1_weight = model_add_parameter(m, "fc1.weight", fc1_weight);
	if (node_fc1_weight == NULL) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}

	fc1_bias = tensor_init(DATA_TYPE_FLOAT32, 2, (size_t[2]){1, 4});
	if (fc1_bias == NULL) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}
	struct node *node_fc1_bias = model_add_parameter(m, "fc1.bias", fc1_bias);
	if (node_fc1_bias == NULL) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}

	s = model_load_safetensors(m, "/home/bobby/playground/grad-tape/examples/5-safetensors/load-tests/gap.safetensors");
	// this must fire, otherwise there is something wrong with the library
	if (s != TENSOR_OK) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}
}

void load_missing_model(void) {
	// in this function we try to load a model with a single layer with weight and bias parameters, with bias missing in the file it should error
	struct model *m = NULL;
	struct tensor *fc1_weight = NULL;
	struct tensor *fc1_bias = NULL;
	enum tensor_status s = TENSOR_OK;

	m = model_init(DATA_TYPE_FLOAT32);
	if (m == NULL) {
		tensor_error_handler_print(tensor_last_error());
		return;
	}
	fc1_weight = tensor_init(DATA_TYPE_FLOAT32, 2, (size_t[2]){3, 4});
	if (fc1_weight == NULL) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}
	struct node *node_fc1_weight = model_add_parameter(m, "fc1.weight", fc1_weight);
	if (node_fc1_weight == NULL) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}

	fc1_bias = tensor_init(DATA_TYPE_FLOAT32, 2, (size_t[2]){1, 4});
	if (fc1_bias == NULL) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}
	struct node *node_fc1_bias = model_add_parameter(m, "fc1.bias", fc1_bias);
	if (node_fc1_bias == NULL) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}

	s = model_load_safetensors(m, "/home/bobby/playground/grad-tape/examples/5-safetensors/load-tests/missing.safetensors");
	// this must fire, otherwise there is something wrong with the library
	if (s != TENSOR_OK) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}
}

void load_transposed_model(void) {
	// in this function we try to load a model with a single layer with weight and bias parameters, with weights having wrong shape in the file it should error
	struct model *m = NULL;
	struct tensor *fc1_weight = NULL;
	struct tensor *fc1_bias = NULL;
	enum tensor_status s = TENSOR_OK;

	m = model_init(DATA_TYPE_FLOAT32);
	if (m == NULL) {
		tensor_error_handler_print(tensor_last_error());
		return;
	}
	fc1_weight = tensor_init(DATA_TYPE_FLOAT32, 2, (size_t[2]){3, 4});
	if (fc1_weight == NULL) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}
	struct node *node_fc1_weight = model_add_parameter(m, "fc1.weight", fc1_weight);
	if (node_fc1_weight == NULL) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}

	fc1_bias = tensor_init(DATA_TYPE_FLOAT32, 2, (size_t[2]){1, 4});
	if (fc1_bias == NULL) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}
	struct node *node_fc1_bias = model_add_parameter(m, "fc1.bias", fc1_bias);
	if (node_fc1_bias == NULL) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}

	s = model_load_safetensors(m, "/home/bobby/playground/grad-tape/examples/5-safetensors/load-tests/transposed.safetensors");
	// this must fire, otherwise there is something wrong with the library
	if (s != TENSOR_OK) {
		tensor_error_handler_print(tensor_last_error());
		model_free(m);
		return;
	}
}
