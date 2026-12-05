#include "internal.h"
#include "json.h"
#include "lib.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define JSON_WRITER_DEFAULT_CAPACITY 256

#define JSON_WRITER_FAIL(writer, status, ...)                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		if ((writer)->first_error == TENSOR_OK) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
			SET_ERROR((status), __VA_ARGS__);                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
			(writer)->first_error = (status);                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
	} while (0)

static bool json_writer_reserve(struct json_writer *writer, size_t extra);
static void json_writer_append_raw(struct json_writer *writer, const char *text, size_t count);
static void json_writer_append_char(struct json_writer *writer, char c);
static void json_writer_append_escaped_string(struct json_writer *writer, const char *text);
static bool json_writer_begin_value(struct json_writer *writer);
static void json_writer_end_value(struct json_writer *writer);
static void json_writer_write_scalar(struct json_writer *writer, const char *text, size_t count);
static void json_writer_open_container(struct json_writer *writer, enum json_container kind, char open_char);
static void json_writer_close_container(struct json_writer *writer, enum json_container kind, char close_char);
static const char *json_container_name(enum json_container kind);

enum tensor_status json_writer_init(struct json_writer *writer, size_t initial_capacity) {
	CHECK_OR_RETURN_STATUS(writer != NULL, TENSOR_ERR_ARGUMENT, "json writer: writer is set to NULL");

	memset(writer, 0, sizeof(*writer));
	writer->first_error = TENSOR_OK;

	size_t capacity = JSON_WRITER_DEFAULT_CAPACITY;
	if (initial_capacity > 0) {
		capacity = initial_capacity;
	}

	writer->buffer = malloc(capacity);
	if (writer->buffer == NULL) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_ALLOC, "json writer: cannot allocate %zu bytes for the buffer", capacity);
		return writer->first_error;
	}
	writer->buffer[0] = '\0';
	writer->capacity = capacity;
	return TENSOR_OK;
}

void json_writer_free(struct json_writer *writer) {
	if (writer == NULL) {
		return;
	}
	free(writer->buffer);
	enum tensor_status first_error = writer->first_error;
	memset(writer, 0, sizeof(*writer));
	writer->first_error = first_error;
}

void json_writer_object_begin(struct json_writer *writer) {
	CHECK_OR_RETURN(writer != NULL, TENSOR_ERR_ARGUMENT, "json writer: writer is set to NULL");
	json_writer_open_container(writer, JSON_CONTAINER_OBJECT, '{');
}

void json_writer_object_end(struct json_writer *writer) {
	CHECK_OR_RETURN(writer != NULL, TENSOR_ERR_ARGUMENT, "json writer: writer is set to NULL");
	json_writer_close_container(writer, JSON_CONTAINER_OBJECT, '}');
}

void json_writer_array_begin(struct json_writer *writer) {
	CHECK_OR_RETURN(writer != NULL, TENSOR_ERR_ARGUMENT, "json writer: writer is set to NULL");
	json_writer_open_container(writer, JSON_CONTAINER_ARRAY, '[');
}

void json_writer_array_end(struct json_writer *writer) {
	CHECK_OR_RETURN(writer != NULL, TENSOR_ERR_ARGUMENT, "json writer: writer is set to NULL");
	json_writer_close_container(writer, JSON_CONTAINER_ARRAY, ']');
}

void json_writer_key(struct json_writer *writer, const char *key) {
	CHECK_OR_RETURN(writer != NULL, TENSOR_ERR_ARGUMENT, "json writer: writer is set to NULL");
	if (writer->first_error != TENSOR_OK) {
		return;
	}
	if (key == NULL) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_ARGUMENT, "json writer: key is set to NULL");
		return;
	}
	if (key[0] == '\0') {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_ARGUMENT, "json writer: empty keys are not allowed in Hosea");
		return;
	}
	if (writer->depth == 0 || writer->container_stack[writer->depth] != JSON_CONTAINER_OBJECT) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_FORMAT, "json writer: key '%s' written outside an object", key);
		return;
	}
	if (writer->key_written == true) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_FORMAT, "json writer: key '%s' written, but the previous key has no value", key);
		return;
	}

	if (writer->needs_comma[writer->depth] == true) {
		json_writer_append_char(writer, ',');
	}
	json_writer_append_escaped_string(writer, key);
	json_writer_append_char(writer, ':');
	writer->key_written = true;
}

void json_writer_string(struct json_writer *writer, const char *value) {
	CHECK_OR_RETURN(writer != NULL, TENSOR_ERR_ARGUMENT, "json writer: writer is set to NULL");
	if (value == NULL) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_ARGUMENT, "json writer: string value is set to NULL");
		return;
	}
	if (json_writer_begin_value(writer) == false) {
		return;
	}
	json_writer_append_escaped_string(writer, value);
	json_writer_end_value(writer);
}

void json_writer_u64(struct json_writer *writer, uint64_t value) {
	CHECK_OR_RETURN(writer != NULL, TENSOR_ERR_ARGUMENT, "json writer: writer is set to NULL");
	char text[32];
	int count = snprintf(text, sizeof(text), "%llu", (unsigned long long)value);
	if (count < 0 || (size_t)count >= sizeof(text)) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_FORMAT, "json writer: cannot format unsigned integer");
		return;
	}
	json_writer_write_scalar(writer, text, (size_t)count);
}

void json_writer_i64(struct json_writer *writer, int64_t value) {
	CHECK_OR_RETURN(writer != NULL, TENSOR_ERR_ARGUMENT, "json writer: writer is set to NULL");
	char text[32];
	int count = snprintf(text, sizeof(text), "%lld", (long long)value);
	if (count < 0 || (size_t)count >= sizeof(text)) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_FORMAT, "json writer: cannot format signed integer");
		return;
	}
	json_writer_write_scalar(writer, text, (size_t)count);
}

void json_writer_f64(struct json_writer *writer, double value) {
	CHECK_OR_RETURN(writer != NULL, TENSOR_ERR_ARGUMENT, "json writer: writer is set to NULL");
	if (isfinite(value) == 0) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_ARGUMENT, "json writer: NaN and infinity are not valid JSON numbers");
		return;
	}
	char text[64];
	int count = snprintf(text, sizeof(text), "%.17g", value);
	if (count < 0 || (size_t)count + 2 >= sizeof(text)) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_FORMAT, "json writer: cannot format floating point number");
		return;
	}
	/* "%.17g" prints 1.0 as "1", which would read back as an integer, keep it a float. */
	if (strpbrk(text, ".eE") == NULL) {
		text[count++] = '.';
		text[count++] = '0';
		text[count] = '\0';
	}
	json_writer_write_scalar(writer, text, (size_t)count);
}

void json_writer_bool(struct json_writer *writer, bool value) {
	CHECK_OR_RETURN(writer != NULL, TENSOR_ERR_ARGUMENT, "json writer: writer is set to NULL");
	if (value == true) {
		json_writer_write_scalar(writer, "true", 4);
	} else {
		json_writer_write_scalar(writer, "false", 5);
	}
}

void json_writer_null(struct json_writer *writer) {
	CHECK_OR_RETURN(writer != NULL, TENSOR_ERR_ARGUMENT, "json writer: writer is set to NULL");
	json_writer_write_scalar(writer, "null", 4);
}

enum tensor_status json_writer_finish(struct json_writer *writer, char **text_out, size_t *length_out) {
	CHECK_OR_RETURN_STATUS(writer != NULL, TENSOR_ERR_ARGUMENT, "json writer: writer is set to NULL");
	CHECK_OR_RETURN_STATUS(text_out != NULL, TENSOR_ERR_ARGUMENT, "json writer: text output is set to NULL");
	CHECK_OR_RETURN_STATUS(length_out != NULL, TENSOR_ERR_ARGUMENT, "json writer: length output is set to NULL");

	*text_out = NULL;
	*length_out = 0;

	if (writer->first_error == TENSOR_OK && writer->depth != 0) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_FORMAT, "json writer: %zu container(s) still open (innermost: %s)", writer->depth, json_container_name(writer->container_stack[writer->depth]));
	}
	if (writer->first_error == TENSOR_OK && writer->length == 0) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_FORMAT, "json writer: no value was written");
	}

	enum tensor_status status = writer->first_error;
	if (status == TENSOR_OK) {
		/* the buffer is always NUL-terminated, every value write adds this, length does not count the NUL. */
		*text_out = writer->buffer;
		*length_out = writer->length;
		writer->buffer = NULL;
	}
	json_writer_free(writer);
	return status;
}

static bool json_writer_reserve(struct json_writer *writer, size_t extra) {
	if (writer->first_error != TENSOR_OK) {
		return false;
	}
	if (writer->buffer == NULL) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_ARGUMENT, "json writer: used before json_writer_init or after finish");
		return false;
	}
	if (extra > SIZE_MAX - writer->length - 1) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_ALLOC, "json writer: buffer size would overflow");
		return false;
	}
	size_t needed = writer->length + extra + 1;
	if (needed <= writer->capacity) {
		return true;
	}

	size_t new_capacity = writer->capacity;
	while (new_capacity < needed) {
		if (new_capacity > SIZE_MAX / 2) {
			new_capacity = needed;
			break;
		}
		new_capacity *= 2;
	}

	char *grown = realloc(writer->buffer, new_capacity);
	if (grown == NULL) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_ALLOC, "json writer: cannot grow the buffer to %zu bytes", new_capacity);
		return false;
	}
	writer->buffer = grown;
	writer->capacity = new_capacity;
	return true;
}

static void json_writer_append_raw(struct json_writer *writer, const char *text, size_t count) {
	if (json_writer_reserve(writer, count) == false) {
		return;
	}
	memcpy(writer->buffer + writer->length, text, count);
	writer->length += count;
	writer->buffer[writer->length] = '\0';
}

static void json_writer_append_char(struct json_writer *writer, char c) { json_writer_append_raw(writer, &c, 1); }

static void json_writer_append_escaped_string(struct json_writer *writer, const char *text) {
	json_writer_append_char(writer, '"');
	for (const unsigned char *p = (const unsigned char *)text; *p != '\0'; p++) {
		switch (*p) {
		case '"':
			json_writer_append_raw(writer, "\\\"", 2);
			break;
		case '\\':
			json_writer_append_raw(writer, "\\\\", 2);
			break;
		case '\b':
			json_writer_append_raw(writer, "\\b", 2);
			break;
		case '\f':
			json_writer_append_raw(writer, "\\f", 2);
			break;
		case '\n':
			json_writer_append_raw(writer, "\\n", 2);
			break;
		case '\r':
			json_writer_append_raw(writer, "\\r", 2);
			break;
		case '\t':
			json_writer_append_raw(writer, "\\t", 2);
			break;
		default:
			if (*p < 0x20) {
				char escaped[7];
				snprintf(escaped, sizeof(escaped), "\\u%04x", (unsigned int)*p);
				json_writer_append_raw(writer, escaped, 6);
			} else {
				json_writer_append_char(writer, (char)*p); /* UTF-8 bytes pass through unchanged */
			}
			break;
		}
	}
	json_writer_append_char(writer, '"');
}

static bool json_writer_begin_value(struct json_writer *writer) {
	if (writer->first_error != TENSOR_OK) {
		return false;
	}
	if (writer->depth == 0) {
		if (writer->length > 0) {
			JSON_WRITER_FAIL(writer, TENSOR_ERR_FORMAT, "json writer: only one top-level value is allowed");
			return false;
		}
		return true;
	}
	if (writer->container_stack[writer->depth] == JSON_CONTAINER_OBJECT) {
		if (writer->key_written == false) {
			JSON_WRITER_FAIL(writer, TENSOR_ERR_FORMAT, "json writer: value inside an object needs a key first");
			return false;
		}
		writer->key_written = false; /* the key is now used up */
		return true;
	}
	if (writer->needs_comma[writer->depth] == true) {
		json_writer_append_char(writer, ',');
	}
	return true;
}

static void json_writer_end_value(struct json_writer *writer) {
	if (writer->depth > 0) {
		writer->needs_comma[writer->depth] = true;
	}
}

static void json_writer_write_scalar(struct json_writer *writer, const char *text, size_t count) {
	if (json_writer_begin_value(writer) == false) {
		return;
	}
	json_writer_append_raw(writer, text, count);
	json_writer_end_value(writer);
}

static void json_writer_open_container(struct json_writer *writer, enum json_container kind, char open_char) {
	if (writer->first_error != TENSOR_OK) {
		return;
	}
	if (writer->depth + 1 >= JSON_MAX_DEPTH) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_FORMAT, "json writer: cannot open %s, nesting limit of %d reached", json_container_name(kind), JSON_MAX_DEPTH - 1);
		return;
	}
	if (json_writer_begin_value(writer) == false) {
		return;
	}
	json_writer_append_char(writer, open_char);
	writer->depth++;
	writer->container_stack[writer->depth] = kind;
	writer->needs_comma[writer->depth] = false;
	writer->key_written = false;
}

static void json_writer_close_container(struct json_writer *writer, enum json_container kind, char close_char) {
	if (writer->first_error != TENSOR_OK) {
		return;
	}
	if (writer->depth == 0) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_FORMAT, "json writer: '%c' with no open %s", close_char, json_container_name(kind));
		return;
	}
	enum json_container open_kind = writer->container_stack[writer->depth];
	if (open_kind != kind) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_FORMAT, "json writer: '%c' cannot close an open %s", close_char, json_container_name(open_kind));
		return;
	}
	if (kind == JSON_CONTAINER_OBJECT && writer->key_written == true) {
		JSON_WRITER_FAIL(writer, TENSOR_ERR_FORMAT, "json writer: object closed, but its last key has no value");
		return;
	}
	json_writer_append_char(writer, close_char);
	writer->depth--;
	json_writer_end_value(writer);
}

static const char *json_container_name(enum json_container kind) {
	if (kind == JSON_CONTAINER_OBJECT) {
		return "object";
	}
	return "array";
}

#undef JSON_WRITER_FAIL
#undef JSON_WRITER_DEFAULT_CAPACITY
