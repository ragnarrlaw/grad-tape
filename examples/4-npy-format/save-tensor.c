#include "lib.h"
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {

	struct tensor *t = tensor_init_one(DATA_TYPE_FLOAT32, 4, (size_t[4]){4, 4, 4, 4});
	printf("total tensor bytes: %zu\n", (tensor_nelements(t) * sizeof(float)));
	if (tensor_save_npy(t, "./examples/4-npy-format/t.npy") != TENSOR_OK) {
		tensor_error_handler_print(tensor_last_error());
	}

	struct tensor *read = tensor_load_npy("./examples/4-npy-format/t.npy");
	if (read == NULL) {
		tensor_error_handler_print(tensor_last_error());
	}
	tensor_print(read, "t-read");
	printf("total tensor bytes: %zu\n", (tensor_nelements(read) * sizeof(float)));

	struct tensor *array = tensor_load_npy("./examples/4-npy-format/array.npy");
	if (read == NULL) {
		tensor_error_handler_print(tensor_last_error());
	}
	tensor_print(array, "t-array");

	tensor_free(array);
	tensor_free(read);
	tensor_free(t);
	return EXIT_SUCCESS;
}
