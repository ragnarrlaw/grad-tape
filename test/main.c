#include "test.h"

int main(void) {
	storage_run_tests();
	tensor_run_tests();
	error_run_tests();
	grad_checker_run_tests();
	// node_ops_run_tests();
	// tape_run_tests();
	return EXIT_SUCCESS;
}
