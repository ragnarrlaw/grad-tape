#include "../include/lib.h"
#include "internal.h"
#include <stdarg.h>
#include <stdio.h>

static _Thread_local struct tensor_error last_error;
static tensor_error_handler_fn error_handler = NULL;

void tensor_error_report(enum tensor_status status, const char *file, int line, const char *func, const char *fmt, ...) {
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

void tensor_error_handler_print(const struct tensor_error *error) {
	fprintf(stderr, "%s:%zu in %s: [%s] %s\n", error->file, error->line, error->func, tensor_status_name(error->status), error->message);
}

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
	default:
		return "UNKNOWN";
	}
}
