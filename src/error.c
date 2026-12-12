#include "internal.h"
#include "lib.h"
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>

static _Thread_local struct tensor_error last_error;
static tensor_error_handler_fn error_handler = NULL;

void tensor_error_report(enum tensor_status status, const char *file, size_t line, const char *func, const char *fmt, ...) {
	last_error.status = status;
	last_error.file = file;
	last_error.line = line;
	last_error.func = func;
	if (fmt) {
		va_list args;
		va_start(args, fmt);
		vsnprintf(last_error.message, sizeof(last_error.message), fmt, args);
		va_end(args);
	} else {
		last_error.message[0] = '\0';
	}
	if (error_handler)
		error_handler(&last_error);
}

const struct tensor_error *tensor_last_error(void) { return (const struct tensor_error *)&last_error; }

void tensor_clear_error(void) {
	last_error.status = TENSOR_OK;
	last_error.file = NULL;
	last_error.line = 0;
	last_error.func = NULL;
	last_error.message[0] = '\0';
}

void tensor_set_error_handler(tensor_error_handler_fn handler) { error_handler = handler; }

void tensor_error_handler_print(const struct tensor_error *error) { fprintf(stderr, "%s:%zu in %s: [%s] %s\n", error->file, error->line, error->func, tensor_status_name(error->status), error->message); }

const char *tensor_status_name(enum tensor_status status) {
	switch (status) {
	case TENSOR_OK:
		return "OK";
	case TENSOR_ERR_ARGUMENT:
		return "ARGUMENT";
	case TENSOR_ERR_SHAPE:
		return "SHAPE";
	case TENSOR_ERR_LAYOUT:
		return "LAYOUT";
	case TENSOR_ERR_OVERFLOW:
		return "OVERFLOW";
	case TENSOR_ERR_ALLOC:
		return "ALLOCATION";
	case TENSOR_ERR_IO:
		return "INPUT-OUTPUT";
	case TENSOR_ERR_NOT_IMPLEMENTED:
		return "NOT_IMPLEMENTED";
	case TENSOR_ERR_INTERNAL:
		return "INTERNAL";
	case TENSOR_ERR_DTYPE:
		return "DATA_TYPE";
	case TENSOR_ERR_FORMAT:
		return "FORMAT";
	case TENSOR_ERR_VALUE:
		return "VALUE";
	case TENSOR_ERR_RANGE:
		return "RANGE";
	default:
		return "UNKNOWN";
	}
}

#ifdef TENSOR_CORE_TEST

#include "test.h"
#include <string.h>

static size_t handler_calls = 0;
static void counting_handler(const struct tensor_error *error) {
	(void)error;
	handler_calls++;
}

/* ERR-01 */
void test_tensor_error_report(void) {
	tensor_clear_error();
	tensor_error_report(TENSOR_ERR_SHAPE, "A", 10, "B", "x");
	ASSERT_LAST_ERROR(TENSOR_ERR_SHAPE);
	ASSERT_EQ_STRING(tensor_last_error()->file, (const char *)"A");
	ASSERT_EQ_INT(tensor_last_error()->line, 10);
	ASSERT_EQ_STRING(tensor_last_error()->func, (const char *)"B");
	ASSERT_EQ_STRING(tensor_last_error()->message, (const char *)"x");
}

/* ERR-02 */
static void test_tensor_clear_error(void) {
	test_silence_errors();
	tensor_error_report(TENSOR_ERR_SHAPE, "A", 10, "B", "x"); /* make the record non-empty first */
	test_restore_errors();
	tensor_clear_error();
	ASSERT_LAST_ERROR(TENSOR_OK);
	ASSERT_TRUE(tensor_last_error()->file == NULL);
	ASSERT_TRUE(tensor_last_error()->func == NULL);
	ASSERT_EQ_SIZE_T(tensor_last_error()->line, 0);
	ASSERT_EQ_STRING(tensor_last_error()->message, "");
}

/* ERR-03 */
static void test_handler_called_when_set(void) {
	handler_calls = 0;
	tensor_set_error_handler(counting_handler);
	tensor_error_report(TENSOR_ERR_SHAPE, "A", 10, "B", "x");
	test_restore_errors();
	ASSERT_EQ_SIZE_T(handler_calls, 1);
}

/* ERR-04 */
void test_tensor_set_error_handler_null_no_crashes(void) {
	tensor_clear_error();
	test_silence_errors();
	tensor_error_report(TENSOR_ERR_SHAPE, "A", 10, "B", "x");
	ASSERT_LAST_ERROR(TENSOR_ERR_SHAPE);
	ASSERT_EQ_STRING(tensor_last_error()->file, (const char *)"A");
	ASSERT_EQ_INT(tensor_last_error()->line, 10);
	ASSERT_EQ_STRING(tensor_last_error()->func, (const char *)"B");
	ASSERT_EQ_STRING(tensor_last_error()->message, (const char *)"x");
	test_restore_errors();
}

/* ERR-05 */
void test_tensor_error_status_name(void) {
	ASSERT_EQ_STRING(tensor_status_name(TENSOR_OK), "OK");
	ASSERT_EQ_STRING(tensor_status_name(TENSOR_ERR_ARGUMENT), "ARGUMENT");
	ASSERT_EQ_STRING(tensor_status_name(TENSOR_ERR_SHAPE), "SHAPE");
	ASSERT_EQ_STRING(tensor_status_name(TENSOR_ERR_LAYOUT), "LAYOUT");
	ASSERT_EQ_STRING(tensor_status_name(TENSOR_ERR_OVERFLOW), "OVERFLOW");
	ASSERT_EQ_STRING(tensor_status_name(TENSOR_ERR_ALLOC), "ALLOCATION");
	ASSERT_EQ_STRING(tensor_status_name(TENSOR_ERR_IO), "INPUT-OUTPUT");
	ASSERT_EQ_STRING(tensor_status_name(TENSOR_ERR_NOT_IMPLEMENTED), "NOT_IMPLEMENTED");
	ASSERT_EQ_STRING(tensor_status_name(TENSOR_ERR_INTERNAL), "INTERNAL");
	ASSERT_EQ_STRING(tensor_status_name(TENSOR_ERR_DTYPE), "DATA_TYPE");
	ASSERT_EQ_STRING(tensor_status_name(TENSOR_ERR_FORMAT), "FORMAT");
	ASSERT_EQ_STRING(tensor_status_name(TENSOR_ERR_VALUE), "VALUE");
	ASSERT_EQ_STRING(tensor_status_name(TENSOR_ERR_RANGE), "RANGE");
	ASSERT_EQ_STRING(tensor_status_name(100), "UNKNOWN");
}

// error_test_run
void error_run_tests(void) {
	RUN_TEST(test_tensor_error_report);
	RUN_TEST(test_tensor_clear_error);
	RUN_TEST(test_handler_called_when_set);
	RUN_TEST(test_tensor_set_error_handler_null_no_crashes);
	RUN_TEST(test_tensor_error_status_name);
}

#endif /* ifdef TENSOR_TEST */
