#ifndef TEST_H
#define TEST_H

/*
   DO NOT USE ANY INTERNAL IMPLEMENTATIONS AND SHORT-CUTS GIVEN WHEN TESTING
   REIMPLEMENT EVERYTHING FROM SCRATCH IF NEEDED FOR TESTING
 */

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
    const float *expected_values,
    float tolerance
);
// clang-format on

bool test_size_t_array_match(const char *file, const char *function, int line, const size_t *actual, const size_t *expected, size_t n);

void error_run_tests(void);
void storage_run_tests(void);
void tensor_run_tests(void);

/* ---- macro definitions ------------------------------------------------------------------------ */

#define RUN_TEST(test_function)                                                                                                                                                                                                                                                                            \
	do {                                                                                                                                                                                                                                                                                                   \
		test_begin(#test_function);                                                                                                                                                                                                                                                                        \
		test_function();                                                                                                                                                                                                                                                                                   \
		test_end();                                                                                                                                                                                                                                                                                        \
	} while (0)

#define ASSERT_TRUE(condition)                                                                                                                                                                                                                                                                             \
	do {                                                                                                                                                                                                                                                                                                   \
		if (!(condition)) {                                                                                                                                                                                                                                                                                \
			test_fail(__FILE__, __func__, __LINE__, "expected true: %s", #condition);                                                                                                                                                                                                                      \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

#define ASSERT_FALSE(condition)                                                                                                                                                                                                                                                                            \
	do {                                                                                                                                                                                                                                                                                                   \
		if ((condition)) {                                                                                                                                                                                                                                                                                 \
			test_fail(__FILE__, __func__, __LINE__, "expected false: %s", #condition);                                                                                                                                                                                                                     \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

#define ASSERT_EQ_STRING(actual, expected)                                                                                                                                                                                                                                                                 \
	do {                                                                                                                                                                                                                                                                                                   \
		const char *str_actual = (actual);                                                                                                                                                                                                                                                                 \
		const char *str_expected = (expected);                                                                                                                                                                                                                                                             \
		if ((strcmp(str_actual, str_expected) != 0)) {                                                                                                                                                                                                                                                     \
			test_fail(__FILE__, __func__, __LINE__, "expected string: %s, got: %s", str_expected, str_actual);                                                                                                                                                                                             \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

#define ASSERT_EQ_INT(actual, expected)                                                                                                                                                                                                                                                                    \
	do {                                                                                                                                                                                                                                                                                                   \
		int actual_value_ = (actual);                                                                                                                                                                                                                                                                      \
		int expected_value_ = (expected);                                                                                                                                                                                                                                                                  \
		if ((actual_value_) != (expected_value_)) {                                                                                                                                                                                                                                                        \
			test_fail(__FILE__, __func__, __LINE__, "integer comparison failed, expected: %d, got: %d", expected_value_, actual_value_);                                                                                                                                                                   \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

#define ASSERT_EQ_SIZE_T(actual, expected)                                                                                                                                                                                                                                                                 \
	do {                                                                                                                                                                                                                                                                                                   \
		size_t actual_value_ = (actual);                                                                                                                                                                                                                                                                   \
		size_t expected_value_ = (expected);                                                                                                                                                                                                                                                               \
		if ((actual_value_) != (expected_value_)) {                                                                                                                                                                                                                                                        \
			test_fail(__FILE__, __func__, __LINE__, "size_t comparison failed, expected: %zu, got: %zu", expected_value_, actual_value_);                                                                                                                                                                  \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

/* for small values */
#define ASSERT_EQ_FLOAT(actual, expected, tolerance)                                                                                                                                                                                                                                                       \
	do {                                                                                                                                                                                                                                                                                                   \
		double actual_value_ = (actual);                                                                                                                                                                                                                                                                   \
		double expected_value_ = (expected);                                                                                                                                                                                                                                                               \
		double tolerance_value_ = (tolerance);                                                                                                                                                                                                                                                             \
		if (!(fabs((actual_value_) - (expected_value_)) <= (tolerance_value_))) {                                                                                                                                                                                                                          \
			test_fail(__FILE__, __func__, __LINE__, "floating point number comparison failed, expected: %.9g +/- %.9g, got: %.9g", expected_value_, tolerance_value_, actual_value_);                                                                                                                      \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

/* for large values - |expected - actual| =< tolerance * (1 + |expected|) */
#define ASSERT_NEAR_REL(actual, expected, tolerance)                                                                                                                                                                                                                                                       \
	do {                                                                                                                                                                                                                                                                                                   \
		double actual_value_ = (actual);                                                                                                                                                                                                                                                                   \
		double expected_value_ = (expected);                                                                                                                                                                                                                                                               \
		double tolerance_value_ = (tolerance);                                                                                                                                                                                                                                                             \
		if (!(fabs((actual_value_) - (expected_value_)) <= ((tolerance_value_) * (1 + fabs((expected_value_)))))) {                                                                                                                                                                                        \
			test_fail(__FILE__, __func__, __LINE__, "floating point number comparison failed, expected: %.9g +/- %.9g, got: %.9g", expected_value_, ((tolerance_value_) * (1 + fabs((expected_value_)))), actual_value_);                                                                                  \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

#define ASSERT_STATUS(actual, expected)                                                                                                                                                                                                                                                                    \
	do {                                                                                                                                                                                                                                                                                                   \
		enum tensor_status actual_value_ = (actual);                                                                                                                                                                                                                                                       \
		enum tensor_status expected_value_ = (expected);                                                                                                                                                                                                                                                   \
		if ((actual_value_) != (expected_value_)) {                                                                                                                                                                                                                                                        \
			test_fail(__FILE__, __func__, __LINE__, "status comparison failed, expected: %s, got: %s", tensor_status_name(expected_value_), tensor_status_name(actual_value_));                                                                                                                            \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

/* compares tensor_last_error()->status with expected status */
#define ASSERT_LAST_ERROR(expected)                                                                                                                                                                                                                                                                        \
	do {                                                                                                                                                                                                                                                                                                   \
		enum tensor_status expected_status_ = (expected);                                                                                                                                                                                                                                                  \
		const struct tensor_error *actual_error_ = (tensor_last_error());                                                                                                                                                                                                                                  \
		if ((actual_error_->status) != (expected_status_)) {                                                                                                                                                                                                                                               \
			test_fail(__FILE__, __func__, __LINE__, "last error indicates a different status code, test failed, expected: %s, got: %s and with the message: %s", tensor_status_name(expected_status_), tensor_status_name(actual_error_->status), actual_error_->message);                                 \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

#define REQUIRE_NOT_NULL(pointer)                                                                                                                                                                                                                                                                          \
	do {                                                                                                                                                                                                                                                                                                   \
		const void *pointer_value_ = (pointer);                                                                                                                                                                                                                                                            \
		if ((pointer_value_) == (NULL)) {                                                                                                                                                                                                                                                                  \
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

#define REQUIRE_NO_FAILURES()                                                                                                                                                                                                                                                                              \
	do {                                                                                                                                                                                                                                                                                                   \
		if (test_current_failed()) {                                                                                                                                                                                                                                                                       \
			return;                                                                                                                                                                                                                                                                                        \
		}                                                                                                                                                                                                                                                                                                  \
	} while (0)

#define ASSERT_TENSOR(t, ndims, dims, values, tolerance)                                                                                                                                                                                                                                                   \
	do {                                                                                                                                                                                                                                                                                                   \
		(void)test_tensor_matches(__FILE__, __func__, __LINE__, (t), (ndims), (dims), (values), (tolerance));                                                                                                                                                                                              \
	} while (0)

#define ASSERT_EQ_SIZE_T_ARRAY(actual, expected, n)                                                                                                                                                                                                                                                        \
	do {                                                                                                                                                                                                                                                                                                   \
		(void)test_size_t_array_match(__FILE__, __func__, __LINE__, (actual), (expected), (n));                                                                                                                                                                                                            \
	} while (0)

#endif /* TEST_H */
