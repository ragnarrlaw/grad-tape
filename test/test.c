#include "test.h"
#include "internal.h"
#include "lib.h"
#include <inttypes.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define COLOR_RED "\x1b[31m"
#define COLOR_GREEN "\x1b[32m"
#define COLOR_RESET "\x1b[0m"

static size_t tests_run = 0;
static size_t tests_passed = 0;
static size_t tests_failed = 0;
static bool current_test_failed = false;
static const char *current_test_name = NULL;

static void do_nothing_on_error(const struct tensor_error *e);

/* clears the "current test failed" flag, prints [RUN] */
void test_begin(const char *test_name) {
	current_test_failed = false;
	current_test_name = test_name;
	printf("[RUN] %s\n", test_name);
}
/* prints PASS or FAIL, updates the counters */
void test_end(void) {
	tests_run++;
	if (current_test_failed) {
		tests_failed++;
		printf("%s test" COLOR_RED " failed" COLOR_RESET "\n", current_test_name);
	} else {
		tests_passed++;
		printf("%s test" COLOR_GREEN " passed" COLOR_RESET "\n", current_test_name);
	}
	current_test_name = NULL;
}

/* marks the current test failed, prints where and why */
void test_fail(const char *file, const char *function, int line, const char *fmt, ...) {
	current_test_failed = true;
	fprintf(stderr, "%s:%d in test function %s ", file, line, function);
	if (fmt) {
		va_list args;
		va_start(args, fmt);
		vfprintf(stderr, fmt, args);
		va_end(args);
	}
	fprintf(stderr, "\n");
}

/* lets the REQUIRE_* macros decide whether to return */
bool test_current_failed(void) { return current_test_failed; }
/* prints the totals; returns 0 if all passed, 1 otherwise */
int test_summary(void) {
	fprintf(stdout, "total number of tests: %zu\ntotal passes: %zu\ntotal failed: %zu\n", tests_run, tests_passed, tests_failed);
	return tests_failed > 0 ? 1 : 0;
}

/* installs a do-nothing error handler for bad-input tests */
void test_silence_errors(void) { tensor_set_error_handler(do_nothing_on_error); }
/* puts the print handler back */
void test_restore_errors(void) { tensor_set_error_handler(tensor_error_handler_print); }

// clang-format off
/* 
 * checks the shape first, then every value, reading through the strides (works on views).
 * reports failures itself and returns false if anything didn't match.
 * for exact matches like testing views, reshapes, and etc. set the tolerance to zero when calling.
*/
bool test_tensor_matches(
    const char *file, 
    const char *function, 
    int line,
    const struct tensor *t,
    size_t expected_ndims, 
    const size_t *expected_dims,
    const void *expected_values,
    float tolerance
) {
	// clang-format on
	if (t == NULL) {
		test_fail(file, function, line, "tensor to test is NULL");
		return false;
	}
	if (t->ndims != expected_ndims) {
		test_fail(file, function, line, "assertion failed, tensor number of dimensions mismatch, expected ndims %zu, got %zu", expected_ndims, t->ndims);
		return false;
	}
	for (size_t i = t->ndims; i-- > 0;) {
		if (t->dims[i] != expected_dims[i]) {
			test_fail(file, function, line, "assertion failed, tensor dimensions mismatch, expected dims %zu, got %zu for %zu dimension", expected_dims[i], t->dims[i], i);
			return false;
		}
	}

	size_t idx[MAX_DIMS] = {0};
	size_t idx_flat = 0;
	bool all_match = true;
	size_t max_mismatch_times = 5;
	for (size_t i = 0; i < t->n_elements; i++) {
		if (max_mismatch_times == 0) {
			break;
		}
		size_t tmp = 0;
		for (size_t j = t->ndims; j-- > 0;) {
			tmp += idx[j] * t->strides[j];
		}
		switch (t->dtype) {
		case DATA_TYPE_FLOAT32: {
			float *t_data_ptr = (float *)t->data_ptr;
			float *expected_values_ptr = (float *)expected_values;
			if (!(fabs((t_data_ptr[tmp]) - (expected_values_ptr[idx_flat])) <= ((tolerance) * (1 + fabs((expected_values_ptr[idx_flat])))))) {
				test_fail(file, function, line, "tensor assert failed, floating point number comparison failed, expected: %.9g +/- %.9g, got: %.9g", expected_values_ptr[idx_flat], ((tolerance) * (1 + fabs((expected_values_ptr[idx_flat])))), t_data_ptr[tmp]);
				all_match = false;
				max_mismatch_times--;
			}
		}; break;
		case DATA_TYPE_INT64: {
			int64_t *t_data_ptr = (int64_t *)t->data_ptr;
			int64_t *expected_values_ptr = (int64_t *)expected_values;
			if (t_data_ptr[tmp] != expected_values_ptr[idx_flat]) {
				test_fail(file, function, line, "tensor assert failed, int64_t number comparison failed, expected: %" PRId64 ", got: %" PRId64, expected_values_ptr[idx_flat], t_data_ptr[tmp]);
				all_match = false;
				max_mismatch_times--;
			}
		}; break;
		case DATA_TYPE_UINT8: {
			uint8_t *t_data_ptr = (uint8_t *)t->data_ptr;
			uint8_t *expected_values_ptr = (uint8_t *)expected_values;
			if (t_data_ptr[tmp] != expected_values_ptr[idx_flat]) {
				test_fail(file, function, line, "tensor assert failed, uint8_t number comparison failed, expected: %" PRIu8 ", got: %" PRIu8, expected_values_ptr[idx_flat], t_data_ptr[tmp]);
				all_match = false;
				max_mismatch_times--;
			}
		}; break;
		default: {
			test_fail(file, function, line, "unknown datatype given: %s", tensor_dtype_to_char(t->dtype));
		}; break;
		}
		for (size_t j = t->ndims; j-- > 0;) {
			idx[j]++;
			if (idx[j] == t->dims[j]) {
				idx[j] = 0;
			} else {
				break;
			}
		}
		idx_flat++;
	}
	return all_match;
}

static void do_nothing_on_error(const struct tensor_error *e) { (void)e; }

bool test_size_t_array_match(const char *file, const char *function, int line, const size_t *actual, const size_t *expected, size_t n) {
	bool all_match = true;
	for (size_t i = 0; i < n; i++) {
		if (actual[i] != expected[i]) {
			test_fail(file, function, line, "size_t array mismatch at position %zu, expected: %zu, got: %zu", i, expected[i], actual[i]);
			all_match = false;
		}
	}
	return all_match;
}
