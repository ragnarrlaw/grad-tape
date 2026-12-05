#ifndef JSON_H
#define JSON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define JSON_MAX_DEPTH 64

enum json_type {
	JSON_NULL,
	JSON_BOOL,
	JSON_NUMBER,
	JSON_STRING,
	JSON_ARRAY,
	JSON_OBJECT,
};

struct json_val;

struct json_kv {
	char *key;
	struct json_val *val;
};

struct json_val {
	enum json_type type;
	union {
		bool boolean;
		struct {
			double f64;
			int64_t i64;
			uint64_t u64;
			bool is_int;
			bool is_uint;
		} num;
		char *str;
		struct {
			struct json_val **items;
			size_t len;
		} arr;
		struct {
			struct json_kv *pairs;
			size_t len;
		} obj;
	} as;
};

/* --- reader api --- */
struct json_val *json_parse(const char *src, size_t len);
void json_free(struct json_val *v);

const struct json_val *json_obj_get(const struct json_val *obj, const char *key);
const char *json_as_str(const struct json_val *v);
bool json_as_u64(const struct json_val *v, uint64_t *out);
bool json_as_i64(const struct json_val *v, int64_t *out);
bool json_as_f64(const struct json_val *v, double *out);

/* --- writer api --- */
struct json_writer {
	char *buf;
	size_t len;
	size_t cap;
	bool needs_comma[JSON_MAX_DEPTH];
	int depth;
	bool err;
};

void jw_init(struct json_writer *jw, size_t initial_cap);
void jw_free(struct json_writer *jw);

void jw_obj_begin(struct json_writer *jw);
void jw_obj_end(struct json_writer *jw);
void jw_arr_begin(struct json_writer *jw);
void jw_arr_end(struct json_writer *jw);

void jw_key(struct json_writer *jw, const char *key);
void jw_str(struct json_writer *jw, const char *val);
void jw_u64(struct json_writer *jw, uint64_t val);
void jw_i64(struct json_writer *jw, int64_t val);
void jw_f64(struct json_writer *jw, double val);
void jw_bool(struct json_writer *jw, bool val);
void jw_null(struct json_writer *jw);
void jw_pad_to_alignment(struct json_writer *jw, size_t align);

#endif
