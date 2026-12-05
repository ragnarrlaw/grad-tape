#ifndef JSON_H
#define JSON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "lib.h"

#define JSON_MAX_DEPTH 64

enum json_type {
	JSON_NULL,
	JSON_BOOL,
	JSON_NUMBER_UNSIGNED,
	JSON_NUMBER_SIGNED,
	JSON_NUMBER_FLOAT,
	JSON_STRING,
	JSON_ARRAY,
	JSON_OBJECT,
};

/** single value in an object */
struct json_value;

/* single "key": value pair inside an object. */
struct json_member {
	char *key;
	struct json_value *value;
};

struct json_value {
	enum json_type type;
	union {
		bool bool_value;
		uint64_t unsigned_value;
		int64_t signed_value;
		double float_value;
		char *string_value;
		struct {
			struct json_value **items;
			size_t count;
		} array;
		struct {
			struct json_member *members;
			size_t count;
		} object;
	} data;
};

/** json reader */

enum tensor_status json_parse(const char *text, size_t length, struct json_value **result_out);
void json_free(struct json_value *value);
bool json_is_number(const struct json_value *value);
const struct json_value *json_object_find(const struct json_value *object, const char *key);
enum tensor_status json_get_u64(const struct json_value *value, uint64_t *value_out);
enum tensor_status json_get_i64(const struct json_value *value, int64_t *value_out);
enum tensor_status json_get_f64(const struct json_value *value, double *value_out);
enum tensor_status json_get_string(const struct json_value *value, const char **string_out);

/** json writer */

enum json_container {
	JSON_CONTAINER_OBJECT,
	JSON_CONTAINER_ARRAY,
};

struct json_writer {
	char *buffer;
	size_t length;
	size_t capacity;
	size_t depth;
	enum json_container container_stack[JSON_MAX_DEPTH];
	bool needs_comma[JSON_MAX_DEPTH];
	bool key_written;
	enum tensor_status first_error;
};

enum tensor_status json_writer_init(struct json_writer *writer, size_t initial_capacity);

void json_writer_free(struct json_writer *writer);

void json_writer_object_begin(struct json_writer *writer);
void json_writer_object_end(struct json_writer *writer);
void json_writer_array_begin(struct json_writer *writer);
void json_writer_array_end(struct json_writer *writer);

void json_writer_key(struct json_writer *writer, const char *key);
void json_writer_string(struct json_writer *writer, const char *value);
void json_writer_u64(struct json_writer *writer, uint64_t value);
void json_writer_i64(struct json_writer *writer, int64_t value);
void json_writer_f64(struct json_writer *writer, double value);
void json_writer_bool(struct json_writer *writer, bool value);
void json_writer_null(struct json_writer *writer);

enum tensor_status json_writer_finish(struct json_writer *writer, char **text_out, size_t *length_out);

#endif
