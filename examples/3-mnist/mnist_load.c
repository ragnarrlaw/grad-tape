#include "lib.h"
#include "loader.h"
#include <stdlib.h>

int main(void) {
	struct tensor *t = idx_loader("/home/bobby/playground/grad-tape/examples/3-mnist/data/mnist/t10k-images-idx3-ubyte");
	if (t == NULL) {
		tensor_error_handler_print(tensor_last_error());
	}
	struct tensor_info info;
	enum tensor_status s = tensor_info(t, &info);
	tensor_info_print(&info);
	if (s != TENSOR_OK) {
		tensor_error_handler_print(tensor_last_error());
		return EXIT_FAILURE;
	}
	tensor_free(t);
	t = NULL;

	t = idx_loader("/home/bobby/playground/grad-tape/examples/3-mnist/data/mnist/t10k-labels-idx1-ubyte");
	if (t == NULL) {
		tensor_error_handler_print(tensor_last_error());
		return EXIT_FAILURE;
	}
	s = tensor_info(t, &info);
	tensor_info_print(&info);
	if (s != TENSOR_OK) {
		tensor_error_handler_print(tensor_last_error());
		return EXIT_FAILURE;
	}
	tensor_free(t);
	t = NULL;

	t = idx_loader("/home/bobby/playground/grad-tape/examples/3-mnist/data/mnist/train-images-idx3-ubyte");
	if (t == NULL) {
		tensor_error_handler_print(tensor_last_error());
		return EXIT_FAILURE;
	}
	s = tensor_info(t, &info);
	tensor_info_print(&info);
	if (s != TENSOR_OK) {
		tensor_error_handler_print(tensor_last_error());
		return EXIT_FAILURE;
	}
	tensor_free(t);
	t = NULL;

	t = idx_loader("/home/bobby/playground/grad-tape/examples/3-mnist/data/mnist/train-labels-idx1-ubyte");
	if (t == NULL) {
		tensor_error_handler_print(tensor_last_error());
		return EXIT_FAILURE;
	}
	s = tensor_info(t, &info);
	tensor_info_print(&info);
	if (s != TENSOR_OK) {
		tensor_error_handler_print(tensor_last_error());
		return EXIT_FAILURE;
	}
	tensor_free(t);
	t = NULL;

	return EXIT_SUCCESS;
}
