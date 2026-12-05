#include "json.h"
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void jw_reserve(struct json_writer *jw, size_t extra) {
	if (jw->err == true)
		return;
	if (jw->len + extra + 1 <= jw->cap)
		return;

	size_t new_cap = jw->cap ? jw->cap * 2 : 256;
	while (new_cap < jw->len + extra + 1)
		new_cap *= 2;

	char *p = (char *)realloc(jw->buf, new_cap);
	if (p == NULL) {
		jw->err = true;
		return;
	}
	jw->buf = p;
	jw->cap = new_cap;
}

static void jw_append_raw(struct json_writer *jw, const char *s, size_t n) {
	jw_reserve(jw, n);
	if (jw->err)
		return;
	memcpy(jw->buf + jw->len, s, n);
	jw->len += n;
	jw->buf[jw->len] = '\0';
}

static void jw_append_char(struct json_writer *jw, char c) { jw_append_raw(jw, &c, 1); }

static void jw_before_value(struct json_writer *jw) {
	if (jw->depth > 0 && jw->needs_comma[jw->depth]) {
		jw_append_char(jw, ',');
	}
}

static void jw_after_value(struct json_writer *jw) {
	if (jw->depth > 0) {
		jw->needs_comma[jw->depth] = true;
	}
}

static void jw_write_escaped_str(struct json_writer *jw, const char *s) {
	jw_append_char(jw, '"');
	for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
		switch (*p) {
		case '"':
			jw_append_raw(jw, "\\\"", 2);
			break;
		case '\\':
			jw_append_raw(jw, "\\\\", 2);
			break;
		case '\b':
			jw_append_raw(jw, "\\b", 2);
			break;
		case '\f':
			jw_append_raw(jw, "\\f", 2);
			break;
		case '\n':
			jw_append_raw(jw, "\\n", 2);
			break;
		case '\r':
			jw_append_raw(jw, "\\r", 2);
			break;
		case '\t':
			jw_append_raw(jw, "\\t", 2);
			break;
		default:
			if (*p < 0x20) {
				char esc[7];
				snprintf(esc, sizeof(esc), "\\u%04x", *p);
				jw_append_raw(jw, esc, 6);
			} else {
				jw_append_char(jw, (char)*p);
			}
			break;
		}
	}
	jw_append_char(jw, '"');
}

void jw_init(struct json_writer *jw, size_t initial_cap) {
	memset(jw, 0, sizeof(*jw));
	jw_reserve(jw, initial_cap ? initial_cap : 256);
	if (!jw->err)
		jw->buf[0] = '\0';
}

void jw_free(struct json_writer *jw) {
	free(jw->buf);
	memset(jw, 0, sizeof(*jw));
}

void jw_obj_begin(struct json_writer *jw) {
	if (jw->depth + 1 >= JSON_MAX_DEPTH) {
		jw->err = true;
		return;
	}
	jw_before_value(jw);
	jw_append_char(jw, '{');
	jw->depth++;
	jw->needs_comma[jw->depth] = false;
}

void jw_obj_end(struct json_writer *jw) {
	if (jw->depth <= 0) {
		jw->err = true;
		return;
	}
	jw->depth--;
	jw_append_char(jw, '}');
	jw_after_value(jw);
}

void jw_arr_begin(struct json_writer *jw) {
	if (jw->depth + 1 >= JSON_MAX_DEPTH) {
		jw->err = true;
		return;
	}
	jw_before_value(jw);
	jw_append_char(jw, '[');
	jw->depth++;
	jw->needs_comma[jw->depth] = false;
}

void jw_arr_end(struct json_writer *jw) {
	if (jw->depth <= 0) {
		jw->err = true;
		return;
	}
	jw->depth--;
	jw_append_char(jw, ']');
	jw_after_value(jw);
}

void jw_key(struct json_writer *jw, const char *key) {
	if (jw->depth <= 0) {
		jw->err = true;
		return;
	}
	if (jw->needs_comma[jw->depth])
		jw_append_char(jw, ',');
	jw_write_escaped_str(jw, key);
	jw_append_char(jw, ':');
	jw->needs_comma[jw->depth] = false;
}

void jw_str(struct json_writer *jw, const char *val) {
	jw_before_value(jw);
	jw_write_escaped_str(jw, val);
	jw_after_value(jw);
}

void jw_u64(struct json_writer *jw, uint64_t val) {
	char tmp[32];
	int n = snprintf(tmp, sizeof(tmp), "%llu", (unsigned long long)val);
	jw_before_value(jw);
	jw_append_raw(jw, tmp, (size_t)n);
	jw_after_value(jw);
}

void jw_i64(struct json_writer *jw, int64_t val) {
	char tmp[32];
	int n = snprintf(tmp, sizeof(tmp), "%lld", (long long)val);
	jw_before_value(jw);
	jw_append_raw(jw, tmp, (size_t)n);
	jw_after_value(jw);
}

void jw_f64(struct json_writer *jw, double val) {
	char tmp[64];
	int n = snprintf(tmp, sizeof(tmp), "%.17g", val);
	jw_before_value(jw);
	jw_append_raw(jw, tmp, (size_t)n);
	jw_after_value(jw);
}

void jw_bool(struct json_writer *jw, bool val) {
	jw_before_value(jw);
	if (val)
		jw_append_raw(jw, "true", 4);
	else
		jw_append_raw(jw, "false", 5);
	jw_after_value(jw);
}

void jw_null(struct json_writer *jw) {
	jw_before_value(jw);
	jw_append_raw(jw, "null", 4);
	jw_after_value(jw);
}

void jw_pad_to_alignment(struct json_writer *jw, size_t align) {
	if (align == 0)
		return;
	size_t rem = jw->len % align;
	if (rem == 0)
		return;
	size_t pad = align - rem;
	for (size_t i = 0; i < pad; i++)
		jw_append_char(jw, ' ');
}
