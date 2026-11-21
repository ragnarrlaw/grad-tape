#include "test.h"

int main(void) {
	error_run_tests();
	storage_run_tests();
	tensor_run_tests();
	return EXIT_SUCCESS;
}
