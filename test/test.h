#ifndef TEST_H
#define TEST_H

#include "internal.h"
#include "lib.h"
#include <math.h>
#include <stdbool.h>
#include <stddef.h>

/* clears the "current test failed" flag, prints [RUN] */
void test_begin(const char *test_name);
/* prints PASS or FAIL, updates the counters */
void test_end(void);

/* marks the current test failed, prints where and why */
void test_fail(const char *file, const char *function, int line, const char *fmt, ...) __attribute__((format(printf, 4, 5)));

/* lets the REQUIRE_* macros decide whether to return */
bool test_current_failed(void);
/* prints the totals; returns 0 if all passed, 1 otherwise */
int test_summary(void);

/* ---- error-path helpers ------------------------------------------------------------ */

void test_silence_errors(void); /* installs a do-nothing error handler for bad-input tests */
void test_restore_errors(void); /* puts the print handler back */

// clang-format off
/* checks the shape first, then every value, reading through the strides (works on views).
   Reports failures itself and returns false if anything didn't match. */
bool test_tensor_matches(
    const char *file, 
    const char *function, 
    int line,
    const struct tensor *t,
    size_t expected_ndims, 
    const size_t *expected_dims,
    const float *expected_values,
    float tolerance
);
// clang-format on

void error_run_tests(void);
void storage_run_tests(void);
void tensor_run_tests(void);

/* ---- macro definitions ------------------------------------------------------------------------ */

#define RUN_TEST(test_function)                                                                                                                                                                                                                                                                            \
	do {                                                                                                                                                                                                                                                                                                   \
		test_begin(#test_function);                                                                                                                                                                                                                                                                        \
		test_function();                                                                                                                                                                                                                                                                                   \
		test_end()                                                                                                                                                                                                                                                                                         \
	} while (0)

#define ASSERT_TRUE(condition)                                                                                                                                                                                                                                                                             \
	do {                                                                                                                                                                                                                                                                                                   \
		if (!(condition)) {                                                                                                                                                                                                                                                                                \
			test_fail(__FILE__, __func__, __LINE__, "condition failed: %s", #condition);                                                                                                                                                                                                                   \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

#define ASSERT_FALSE(condition)                                                                                                                                                                                                                                                                            \
	do {                                                                                                                                                                                                                                                                                                   \
		if ((condition)) {                                                                                                                                                                                                                                                                                 \
			test_fail(__FILE__, __func__, __LINE__, "condition failed: %s", #condition);                                                                                                                                                                                                                   \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

#define ASSERT_EQ_INT(actual, expected)                                                                                                                                                                                                                                                                    \
	do {                                                                                                                                                                                                                                                                                                   \
		if ((actual) != (expected)) {                                                                                                                                                                                                                                                                      \
			test_fail(__FILE__, __func__, __LINE__, "integer comparison failed, expected: %d, got :%d", expected, actual);                                                                                                                                                                                 \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

#define ASSERT_EQ_SIZE_T(actual, expected)                                                                                                                                                                                                                                                                 \
	do {                                                                                                                                                                                                                                                                                                   \
		if ((actual) != (expected)) {                                                                                                                                                                                                                                                                      \
			test_fail(__FILE__, __func__, __LINE__, "size_t comparison failed, expected: %zu, got :%zu", expected, actual);                                                                                                                                                                                \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

/* for small values */
#define ASSERT_EQ_FLOAT(actual, expected, tolerance)                                                                                                                                                                                                                                                       \
	do {                                                                                                                                                                                                                                                                                                   \
		if (!(fabs((actual) - (expected)) <= (tolerance))) {                                                                                                                                                                                                                                               \
			test_fail(__FILE__, __func__, __LINE__, "floating point number comparison failed, expected: %f +/- %f, got :%f", expected, tolerance, actual);                                                                                                                                                 \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

/* for large values - |expected - actual| =< tolerance * (1 + |expected|) */
#define ASSERT_NEAR_REL(actual, expected, tolerance)                                                                                                                                                                                                                                                       \
	do {                                                                                                                                                                                                                                                                                                   \
		if (!(fabs((actual) - (expected)) <= ((tolerance) * (1 + fabs((expected)))))) {                                                                                                                                                                                                                    \
			test_fail(__FILE__, __func__, __LINE__, "floating point number comparison failed, expected: %f +/- %f, got :%f", expected, ((tolerance) * (1 + fabs((expected)))), actual);                                                                                                                    \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

#define ASSERT_STATUS(actual, expected)                                                                                                                                                                                                                                                                    \
	do {                                                                                                                                                                                                                                                                                                   \
		if ((actual) != (expected)) {                                                                                                                                                                                                                                                                      \
			test_fail(__FILE__, __func__, __LINE__, "status comparison failed, expected: %s, got :%s", tensor_status_name(expected), tensor_status_name(actual));                                                                                                                                          \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

/* compares tensor_last_error()->status with expected status */
#define ASSERT_LAST_ERROR(expected)                                                                                                                                                                                                                                                                        \
	do {                                                                                                                                                                                                                                                                                                   \
		if ((tensor_last_error()->status) != (expected)) {                                                                                                                                                                                                                                                 \
			test_fail(__FILE__, __func__, __LINE__, "last error indicates a different status code, test failed, expected: %s, got :%s and with the message: %s", tensor_status_name(expected), tensor_status_name(tensor_last_error()->status), tensor_last_error()->message);                             \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

#define REQUIRE_NOT_NULL(pointer)                                                                                                                                                                                                                                                                          \
	do {                                                                                                                                                                                                                                                                                                   \
		if ((pointer) == (NULL)) {                                                                                                                                                                                                                                                                         \
			test_fail(__FILE__, __func__, __LINE__, "pointer comparison failed, aborting");                                                                                                                                                                                                                \
			return;                                                                                                                                                                                                                                                                                        \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

#define REQUIRE_TRUE(condition)                                                                                                                                                                                                                                                                            \
	do {                                                                                                                                                                                                                                                                                                   \
		if (!(condition)) {                                                                                                                                                                                                                                                                                \
			test_fail(__FILE__, __func__, __LINE__, "condition evaluated to false, aborting");                                                                                                                                                                                                             \
			return;                                                                                                                                                                                                                                                                                        \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

#define ASSERT_TENSOR(t, ndims, dims, values, tolerance)                                                                                                                                                                                                                                                   \
	do {                                                                                                                                                                                                                                                                                                   \
		if (!(test_tensor_matches(__FILE__, __func__, __LINE__, t, ndims, dims, values, tolerance))) {                                                                                                                                                                                                     \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

#endif /* TEST_H */
