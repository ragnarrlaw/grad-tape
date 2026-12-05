#include "json.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct parser {
	const char *src;
	size_t len;
	size_t pos;
};

static void skip_ws(struct parser *p) {
	while (p->pos < p->len) {
		char c = p->src[p->pos];
		if (c == ' ' || c == '\t' || c == '\n' || c == '\r')
			p->pos++;
		else
			break;
	}
}

static bool match_lit(struct parser *p, const char *lit, size_t n) {
	if (p->pos + n > p->len)
		return false;
	if (memcmp(p->src + p->pos, lit, n) != 0)
		return false;
	p->pos += n;
	return true;
}

static int hex_digit(char c) {
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'a' && c <= 'f')
		return c - 'a' + 10;
	if (c >= 'A' && c <= 'F')
		return c - 'A' + 10;
	return -1;
}

static bool parse_hex4(struct parser *p, uint32_t *out) {
	if (p->pos + 4 > p->len)
		return false;
	uint32_t v = 0;
	for (int i = 0; i < 4; i++) {
		int d = hex_digit(p->src[p->pos++]);
		if (d < 0)
			return false;
		v = (v << 4) | (uint32_t)d;
	}
	*out = v;
	return true;
}

static char *parse_raw_string(struct parser *p) {
	if (p->pos >= p->len || p->src[p->pos] != '"')
		return NULL;
	p->pos++; /* skip opening quote */

	size_t cap = 32, out_len = 0;
	char *out = (char *)malloc(cap);
	if (!out)
		return NULL;

	while (p->pos < p->len) {
		unsigned char c = (unsigned char)p->src[p->pos++];
		if (c == '"') {
			out[out_len] = '\0';
			return out;
		}
		if (c < 0x20)
			goto fail; /* unescaped control char illegal in JSON */

		if (out_len + 8 >= cap) {
			cap *= 2;
			char *tmp = (char *)realloc(out, cap);
			if (!tmp)
				goto fail;
			out = tmp;
		}

		if (c != '\\') {
			out[out_len++] = (char)c;
			continue;
		}

		if (p->pos >= p->len)
			goto fail;
		char esc = p->src[p->pos++];
		switch (esc) {
		case '"':
			out[out_len++] = '"';
			break;
		case '\\':
			out[out_len++] = '\\';
			break;
		case '/':
			out[out_len++] = '/';
			break;
		case 'b':
			out[out_len++] = '\b';
			break;
		case 'f':
			out[out_len++] = '\f';
			break;
		case 'n':
			out[out_len++] = '\n';
			break;
		case 'r':
			out[out_len++] = '\r';
			break;
		case 't':
			out[out_len++] = '\t';
			break;
		case 'u': {
			uint32_t cp = 0;
			if (!parse_hex4(p, &cp))
				goto fail;
			/* Handle UTF-16 surrogate pairs */
			if (cp >= 0xD800 && cp <= 0xDBFF) {
				if (!match_lit(p, "\\u", 2))
					goto fail;
				uint32_t low = 0;
				if (!parse_hex4(p, &low) || low < 0xDC00 || low > 0xDFFF)
					goto fail;
				cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
			}
			if (cp <= 0x7F) {
				out[out_len++] = (char)cp;
			} else if (cp <= 0x7FF) {
				out[out_len++] = (char)(0xC0 | (cp >> 6));
				out[out_len++] = (char)(0x80 | (cp & 0x3F));
			} else if (cp <= 0xFFFF) {
				out[out_len++] = (char)(0xE0 | (cp >> 12));
				out[out_len++] = (char)(0x80 | ((cp >> 6) & 0x3F));
				out[out_len++] = (char)(0x80 | (cp & 0x3F));
			} else {
				out[out_len++] = (char)(0xF0 | (cp >> 18));
				out[out_len++] = (char)(0x80 | ((cp >> 12) & 0x3F));
				out[out_len++] = (char)(0x80 | ((cp >> 6) & 0x3F));
				out[out_len++] = (char)(0x80 | (cp & 0x3F));
			}
			break;
		}
		default:
			goto fail;
		}
	}

fail:
	free(out);
	return NULL;
}

static struct json_val *parse_value(struct parser *p, size_t depth);

static struct json_val *parse_number(struct parser *p) {
	size_t start = p->pos;
	bool neg = false, is_float = false;

	if (p->pos < p->len && p->src[p->pos] == '-') {
		neg = true;
		p->pos++;
	}
	if (p->pos >= p->len)
		return NULL;

	if (p->src[p->pos] == '0') {
		p->pos++;
	} else if (p->src[p->pos] >= '1' && p->src[p->pos] <= '9') {
		while (p->pos < p->len && p->src[p->pos] >= '0' && p->src[p->pos] <= '9')
			p->pos++;
	} else {
		return NULL;
	}

	if (p->pos < p->len && p->src[p->pos] == '.') {
		is_float = true;
		p->pos++;
		if (p->pos >= p->len || p->src[p->pos] < '0' || p->src[p->pos] > '9')
			return NULL;
		while (p->pos < p->len && p->src[p->pos] >= '0' && p->src[p->pos] <= '9')
			p->pos++;
	}

	if (p->pos < p->len && (p->src[p->pos] == 'e' || p->src[p->pos] == 'E')) {
		is_float = true;
		p->pos++;
		if (p->pos < p->len && (p->src[p->pos] == '+' || p->src[p->pos] == '-'))
			p->pos++;
		if (p->pos >= p->len || p->src[p->pos] < '0' || p->src[p->pos] > '9')
			return NULL;
		while (p->pos < p->len && p->src[p->pos] >= '0' && p->src[p->pos] <= '9')
			p->pos++;
	}

	size_t num_len = p->pos - start;
	if (num_len >= 128)
		return NULL;
	char buf[128];
	memcpy(buf, p->src + start, num_len);
	buf[num_len] = '\0';

	struct json_val *v = (struct json_val *)calloc(1, sizeof(*v));
	if (!v)
		return NULL;
	v->type = JSON_NUMBER;

	errno = 0;
	v->as.num.f64 = strtod(buf, NULL);
	if (errno == ERANGE) {
		free(v);
		return NULL;
	}

	if (!is_float && !neg) {
		errno = 0;
		uint64_t u = strtoull(buf, NULL, 10);
		if (errno == 0) {
			v->as.num.u64 = u;
			v->as.num.is_uint = true;
			if (u <= (uint64_t)INT64_MAX) {
				v->as.num.i64 = (int64_t)u;
				v->as.num.is_int = true;
			}
		}
	} else if (!is_float && neg) {
		errno = 0;
		int64_t s = strtoll(buf, NULL, 10);
		if (errno == 0) {
			v->as.num.i64 = s;
			v->as.num.is_int = true;
		}
	}
	return v;
}

static struct json_val *parse_array(struct parser *p, size_t depth) {
	p->pos++; /* skip '[' */
	struct json_val *v = (struct json_val *)calloc(1, sizeof(*v));
	if (!v)
		return NULL;
	v->type = JSON_ARRAY;

	skip_ws(p);
	if (p->pos < p->len && p->src[p->pos] == ']') {
		p->pos++;
		return v;
	}

	size_t cap = 4;
	v->as.arr.items = (struct json_val **)calloc(cap, sizeof(struct json_val *));
	if (!v->as.arr.items)
		goto fail;

	for (;;) {
		skip_ws(p);
		struct json_val *elem = parse_value(p, depth + 1);
		if (!elem)
			goto fail;

		if (v->as.arr.len == cap) {
			cap *= 2;
			struct json_val **tmp = (struct json_val **)realloc(v->as.arr.items, cap * sizeof(struct json_val *));
			if (!tmp) {
				json_free(elem);
				goto fail;
			}
			v->as.arr.items = tmp;
		}
		v->as.arr.items[v->as.arr.len++] = elem;

		skip_ws(p);
		if (p->pos < p->len && p->src[p->pos] == ',') {
			p->pos++;
			continue;
		}
		if (p->pos < p->len && p->src[p->pos] == ']') {
			p->pos++;
			return v;
		}
		goto fail;
	}

fail:
	json_free(v);
	return NULL;
}

static struct json_val *parse_object(struct parser *p, size_t depth) {
	p->pos++; /* skip '{' */
	struct json_val *v = (struct json_val *)calloc(1, sizeof(*v));
	if (!v)
		return NULL;
	v->type = JSON_OBJECT;

	skip_ws(p);
	if (p->pos < p->len && p->src[p->pos] == '}') {
		p->pos++;
		return v;
	}

	size_t cap = 8;
	v->as.obj.pairs = (struct json_kv *)calloc(cap, sizeof(struct json_kv));
	if (!v->as.obj.pairs)
		goto fail;

	for (;;) {
		skip_ws(p);
		char *key = parse_raw_string(p);
		if (!key)
			goto fail;

		skip_ws(p);
		if (p->pos >= p->len || p->src[p->pos] != ':') {
			free(key);
			goto fail;
		}
		p->pos++; /* skip ':' */

		skip_ws(p);
		struct json_val *val = parse_value(p, depth + 1);
		if (!val) {
			free(key);
			goto fail;
		}

		if (v->as.obj.len == cap) {
			cap *= 2;
			struct json_kv *tmp = (struct json_kv *)realloc(v->as.obj.pairs, cap * sizeof(struct json_kv));
			if (!tmp) {
				free(key);
				json_free(val);
				goto fail;
			}
			v->as.obj.pairs = tmp;
		}
		v->as.obj.pairs[v->as.obj.len].key = key;
		v->as.obj.pairs[v->as.obj.len].val = val;
		v->as.obj.len++;

		skip_ws(p);
		if (p->pos < p->len && p->src[p->pos] == ',') {
			p->pos++;
			continue;
		}
		if (p->pos < p->len && p->src[p->pos] == '}') {
			p->pos++;
			return v;
		}
		goto fail;
	}

fail:
	json_free(v);
	return NULL;
}

static struct json_val *parse_value(struct parser *p, size_t depth) {
	if (depth > JSON_MAX_DEPTH)
		return NULL;
	skip_ws(p);
	if (p->pos >= p->len)
		return NULL;

	char c = p->src[p->pos];
	if (c == '{')
		return parse_object(p, depth);
	if (c == '[')
		return parse_array(p, depth);
	if (c == '"') {
		char *s = parse_raw_string(p);
		if (!s)
			return NULL;
		struct json_val *v = (struct json_val *)calloc(1, sizeof(*v));
		if (!v) {
			free(s);
			return NULL;
		}
		v->type = JSON_STRING;
		v->as.str = s;
		return v;
	}
	if (match_lit(p, "true", 4) || match_lit(p, "false", 5)) {
		bool b = (p->src[p->pos - 4] == 't');
		struct json_val *v = (struct json_val *)calloc(1, sizeof(*v));
		if (!v)
			return NULL;
		v->type = JSON_BOOL;
		v->as.boolean = b;
		return v;
	}
	if (match_lit(p, "null", 4)) {
		struct json_val *v = (struct json_val *)calloc(1, sizeof(*v));
		if (!v)
			return NULL;
		v->type = JSON_NULL;
		return v;
	}
	if (c == '-' || (c >= '0' && c <= '9'))
		return parse_number(p);
	return NULL;
}

struct json_val *json_parse(const char *src, size_t len) {
	struct parser p = {.src = src, .len = len, .pos = 0};
	struct json_val *root = parse_value(&p, 0);
	if (!root)
		return NULL;
	skip_ws(&p);
	if (p.pos != p.len) { /* reject trailing non-whitespace garbage */
		json_free(root);
		return NULL;
	}
	return root;
}

void json_free(struct json_val *v) {
	if (!v)
		return;
	switch (v->type) {
	case JSON_STRING:
		free(v->as.str);
		break;
	case JSON_ARRAY:
		for (size_t i = 0; i < v->as.arr.len; i++)
			json_free(v->as.arr.items[i]);
		free(v->as.arr.items);
		break;
	case JSON_OBJECT:
		for (size_t i = 0; i < v->as.obj.len; i++) {
			free(v->as.obj.pairs[i].key);
			json_free(v->as.obj.pairs[i].val);
		}
		free(v->as.obj.pairs);
		break;
	default:
		break;
	}
	free(v);
}

const struct json_val *json_obj_get(const struct json_val *obj, const char *key) {
	if (!obj || obj->type != JSON_OBJECT)
		return NULL;
	for (size_t i = 0; i < obj->as.obj.len; i++) {
		if (strcmp(obj->as.obj.pairs[i].key, key) == 0)
			return obj->as.obj.pairs[i].val;
	}
	return NULL;
}

const char *json_as_str(const struct json_val *v) { return (v && v->type == JSON_STRING) ? v->as.str : NULL; }

bool json_as_u64(const struct json_val *v, uint64_t *out) {
	if (!v || v->type != JSON_NUMBER || !v->as.num.is_uint)
		return false;
	*out = v->as.num.u64;
	return true;
}

bool json_as_i64(const struct json_val *v, int64_t *out) {
	if (!v || v->type != JSON_NUMBER || !v->as.num.is_int)
		return false;
	*out = v->as.num.i64;
	return true;
}

bool json_as_f64(const struct json_val *v, double *out) {
	if (!v || v->type != JSON_NUMBER)
		return false;
	*out = v->as.num.f64;
	return true;
}
