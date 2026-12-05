#include "internal.h"
#include "json.h"
#include "lib.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define JSON_MAX_NUMBER_TEXT 512

struct parser {
	const char *text;
	size_t length;
	size_t position;
	enum tensor_status first_error;
};

#define PARSER_FAIL(parser, status, format, ...)                                                                                                                                                                                                                                                                                                                                                                                                                                                                   \
	do {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           \
		if ((parser)->first_error == TENSOR_OK) {                                                                                                                                                                                                                                                                                                                                                                                                                                                                  \
			SET_ERROR((status), "json: " format " (at byte %zu)", __VA_ARGS__, (parser)->position);                                                                                                                                                                                                                                                                                                                                                                                                                \
			(parser)->first_error = (status);                                                                                                                                                                                                                                                                                                                                                                                                                                                                      \
		}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          \
	} while (0)

static struct json_value *parse_value(struct parser *parser, size_t depth);
static struct json_value *parse_object(struct parser *parser, size_t depth);
static struct json_value *parse_array(struct parser *parser, size_t depth);
static struct json_value *parse_number(struct parser *parser);
static char *parse_string(struct parser *parser);
static bool parse_hex4(struct parser *parser, uint32_t *code_out);
static bool match_literal(struct parser *parser, const char *literal, size_t literal_length);
static void skip_whitespace(struct parser *parser);
static bool is_digit(char c);
static int hex_digit_value(char c);
static struct json_value *new_value(struct parser *parser, enum json_type type);
static const char *json_type_name(enum json_type type);

enum tensor_status json_parse(const char *text, size_t length, struct json_value **result_out) {
	CHECK_OR_RETURN_STATUS(result_out != NULL, TENSOR_ERR_ARGUMENT, "json: output value is set to NULL");
	*result_out = NULL;
	CHECK_OR_RETURN_STATUS(text != NULL, TENSOR_ERR_ARGUMENT, "json: input text is set to NULL");

	struct parser parser = {.text = text, .length = length, .position = 0, .first_error = TENSOR_OK};

	struct json_value *root = parse_value(&parser, 0);
	if (root == NULL) {
		return parser.first_error;
	}

	skip_whitespace(&parser);
	if (parser.position != parser.length) {
		PARSER_FAIL(&parser, TENSOR_ERR_FORMAT, "unexpected '%c' after the end of the value", parser.text[parser.position]);
		json_free(root);
		return parser.first_error;
	}

	*result_out = root;
	return TENSOR_OK;
}

void json_free(struct json_value *value) {
	if (value == NULL) {
		return;
	}
	switch (value->type) {
	case JSON_STRING:
		free(value->data.string_value);
		break;
	case JSON_ARRAY:
		for (size_t i = 0; i < value->data.array.count; i++) {
			json_free(value->data.array.items[i]);
		}
		free(value->data.array.items);
		break;
	case JSON_OBJECT:
		for (size_t i = 0; i < value->data.object.count; i++) {
			free(value->data.object.members[i].key);
			json_free(value->data.object.members[i].value);
		}
		free(value->data.object.members);
		break;
	default:
		break;
	}
	free(value);
}

bool json_is_number(const struct json_value *value) {
	if (value == NULL) {
		return false;
	}
	return value->type == JSON_NUMBER_UNSIGNED || value->type == JSON_NUMBER_SIGNED || value->type == JSON_NUMBER_FLOAT;
}

const struct json_value *json_object_find(const struct json_value *object, const char *key) {
	if (object == NULL || key == NULL || object->type != JSON_OBJECT) {
		return NULL;
	}
	for (size_t i = 0; i < object->data.object.count; i++) {
		if (strcmp(object->data.object.members[i].key, key) == 0) {
			return object->data.object.members[i].value;
		}
	}
	return NULL;
}

enum tensor_status json_get_u64(const struct json_value *value, uint64_t *value_out) {
	CHECK_OR_RETURN_STATUS(value != NULL, TENSOR_ERR_ARGUMENT, "json: value is set to NULL");
	CHECK_OR_RETURN_STATUS(value_out != NULL, TENSOR_ERR_ARGUMENT, "json: output is set to NULL");
	if (value->type != JSON_NUMBER_UNSIGNED) {
		SET_ERROR(TENSOR_ERR_FORMAT, "json: expected an unsigned integer, got %s", json_type_name(value->type));
		return TENSOR_ERR_FORMAT;
	}
	*value_out = value->data.unsigned_value;
	return TENSOR_OK;
}

enum tensor_status json_get_i64(const struct json_value *value, int64_t *value_out) {
	CHECK_OR_RETURN_STATUS(value != NULL, TENSOR_ERR_ARGUMENT, "json: value is set to NULL");
	CHECK_OR_RETURN_STATUS(value_out != NULL, TENSOR_ERR_ARGUMENT, "json: output is set to NULL");
	if (value->type == JSON_NUMBER_SIGNED) {
		*value_out = value->data.signed_value;
		return TENSOR_OK;
	}
	if (value->type == JSON_NUMBER_UNSIGNED) {
		if (value->data.unsigned_value > (uint64_t)INT64_MAX) {
			SET_ERROR(TENSOR_ERR_FORMAT, "json: integer %llu does not fit in int64", (unsigned long long)value->data.unsigned_value);
			return TENSOR_ERR_FORMAT;
		}
		*value_out = (int64_t)value->data.unsigned_value;
		return TENSOR_OK;
	}
	SET_ERROR(TENSOR_ERR_FORMAT, "json: expected an integer, got %s", json_type_name(value->type));
	return TENSOR_ERR_FORMAT;
}

enum tensor_status json_get_f64(const struct json_value *value, double *value_out) {
	CHECK_OR_RETURN_STATUS(value != NULL, TENSOR_ERR_ARGUMENT, "json: value is set to NULL");
	CHECK_OR_RETURN_STATUS(value_out != NULL, TENSOR_ERR_ARGUMENT, "json: output is set to NULL");
	switch (value->type) {
	case JSON_NUMBER_FLOAT:
		*value_out = value->data.float_value;
		return TENSOR_OK;
	case JSON_NUMBER_UNSIGNED:
		*value_out = (double)value->data.unsigned_value;
		return TENSOR_OK;
	case JSON_NUMBER_SIGNED:
		*value_out = (double)value->data.signed_value;
		return TENSOR_OK;
	default:
		SET_ERROR(TENSOR_ERR_FORMAT, "json: expected a number, got %s", json_type_name(value->type));
		return TENSOR_ERR_FORMAT;
	}
}

enum tensor_status json_get_string(const struct json_value *value, const char **string_out) {
	CHECK_OR_RETURN_STATUS(value != NULL, TENSOR_ERR_ARGUMENT, "json: value is set to NULL");
	CHECK_OR_RETURN_STATUS(string_out != NULL, TENSOR_ERR_ARGUMENT, "json: output is set to NULL");
	if (value->type != JSON_STRING) {
		SET_ERROR(TENSOR_ERR_FORMAT, "json: expected a string, got %s", json_type_name(value->type));
		return TENSOR_ERR_FORMAT;
	}
	*string_out = value->data.string_value;
	return TENSOR_OK;
}

static struct json_value *parse_value(struct parser *parser, size_t depth) {
	skip_whitespace(parser);
	if (parser->position >= parser->length) {
		PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "unexpected end of input, expected a value");
		return NULL;
	}

	char c = parser->text[parser->position];
	if (c == '{' || c == '[') {
		if (depth + 1 >= JSON_MAX_DEPTH) {
			PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "nesting deeper than %d levels", JSON_MAX_DEPTH - 1);
			return NULL;
		}
		if (c == '{') {
			return parse_object(parser, depth + 1);
		}
		return parse_array(parser, depth + 1);
	}

	if (c == '"') {
		char *string = parse_string(parser);
		if (string == NULL) {
			return NULL;
		}
		struct json_value *value = new_value(parser, JSON_STRING);
		if (value == NULL) {
			free(string);
			return NULL;
		}
		value->data.string_value = string;
		return value;
	}

	if (c == '-' || is_digit(c) == true) {
		return parse_number(parser);
	}

	if (match_literal(parser, "true", 4) == true || match_literal(parser, "false", 5) == true) {
		struct json_value *value = new_value(parser, JSON_BOOL);
		if (value == NULL) {
			return NULL;
		}
		value->data.bool_value = (c == 't');
		return value;
	}

	if (match_literal(parser, "null", 4) == true) {
		return new_value(parser, JSON_NULL);
	}

	PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "unexpected '%c', expected a value", c);
	return NULL;
}

static struct json_value *parse_object(struct parser *parser, size_t depth) {
	parser->position++; /* skip '{' */

	struct json_value *object = new_value(parser, JSON_OBJECT);
	if (object == NULL) {
		return NULL;
	}

	skip_whitespace(parser);
	if (parser->position < parser->length && parser->text[parser->position] == '}') {
		parser->position++;
		return object;
	}

	size_t capacity = 0;
	for (;;) {
		skip_whitespace(parser);
		if (parser->position >= parser->length || parser->text[parser->position] != '"') {
			PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "expected a key string inside the object");
			goto fail;
		}

		size_t key_position = parser->position;
		char *key = parse_string(parser);
		if (key == NULL) {
			goto fail;
		}

		/* reject duplicate keys. linear scan: fine for headers with hundreds of keys. */
		if (json_object_find(object, key) != NULL) {
			parser->position = key_position;
			PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "duplicate key '%s'", key);
			free(key);
			goto fail;
		}

		skip_whitespace(parser);
		if (parser->position >= parser->length || parser->text[parser->position] != ':') {
			PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "expected ':' after key '%s'", key);
			free(key);
			goto fail;
		}
		parser->position++; /* skip ':' */

		struct json_value *member_value = parse_value(parser, depth);
		if (member_value == NULL) {
			free(key);
			goto fail;
		}

		if (object->data.object.count == capacity) {
			size_t new_capacity = (capacity == 0) ? 8 : capacity * 2;
			struct json_member *grown = realloc(object->data.object.members, new_capacity * sizeof(struct json_member));
			if (grown == NULL) {
				PARSER_FAIL(parser, TENSOR_ERR_ALLOC, "cannot grow object to %zu members", new_capacity);
				free(key);
				json_free(member_value);
				goto fail;
			}
			object->data.object.members = grown;
			capacity = new_capacity;
		}
		object->data.object.members[object->data.object.count].key = key;
		object->data.object.members[object->data.object.count].value = member_value;
		object->data.object.count++;

		skip_whitespace(parser);
		if (parser->position < parser->length && parser->text[parser->position] == ',') {
			parser->position++;
			continue;
		}
		if (parser->position < parser->length && parser->text[parser->position] == '}') {
			parser->position++;
			return object;
		}
		PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "expected ',' or '}' in object");
		goto fail;
	}

fail:
	json_free(object);
	return NULL;
}

static struct json_value *parse_array(struct parser *parser, size_t depth) {
	parser->position++; /* skip '[' */

	struct json_value *array = new_value(parser, JSON_ARRAY);
	if (array == NULL) {
		return NULL;
	}

	skip_whitespace(parser);
	if (parser->position < parser->length && parser->text[parser->position] == ']') {
		parser->position++;
		return array;
	}

	size_t capacity = 0;
	for (;;) {
		struct json_value *item = parse_value(parser, depth);
		if (item == NULL) {
			goto fail;
		}

		if (array->data.array.count == capacity) {
			size_t new_capacity = (capacity == 0) ? 4 : capacity * 2;
			struct json_value **grown = realloc(array->data.array.items, new_capacity * sizeof(struct json_value *));
			if (grown == NULL) {
				PARSER_FAIL(parser, TENSOR_ERR_ALLOC, "cannot grow array to %zu items", new_capacity);
				json_free(item);
				goto fail;
			}
			array->data.array.items = grown;
			capacity = new_capacity;
		}
		array->data.array.items[array->data.array.count++] = item;

		skip_whitespace(parser);
		if (parser->position < parser->length && parser->text[parser->position] == ',') {
			parser->position++;
			continue;
		}
		if (parser->position < parser->length && parser->text[parser->position] == ']') {
			parser->position++;
			return array;
		}
		PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "expected ',' or ']' in array");
		goto fail;
	}

fail:
	json_free(array);
	return NULL;
}

static struct json_value *parse_number(struct parser *parser) {
	size_t start = parser->position;
	bool is_negative = false;
	bool is_float = false;

	if (parser->text[parser->position] == '-') {
		is_negative = true;
		parser->position++;
	}

	/* integer part: "0" or [1-9][0-9]*  (leading zeros like "01" are not JSON) */
	if (parser->position >= parser->length || is_digit(parser->text[parser->position]) == false) {
		PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "expected a digit");
		return NULL;
	}
	if (parser->text[parser->position] == '0') {
		parser->position++;
		if (parser->position < parser->length && is_digit(parser->text[parser->position]) == true) {
			PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "leading zeros are not allowed");
			return NULL;
		}
	} else {
		while (parser->position < parser->length && is_digit(parser->text[parser->position]) == true) {
			parser->position++;
		}
	}
	size_t integer_end = parser->position;

	/* fraction */
	if (parser->position < parser->length && parser->text[parser->position] == '.') {
		is_float = true;
		parser->position++;
		if (parser->position >= parser->length || is_digit(parser->text[parser->position]) == false) {
			PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "expected a digit after '.'");
			return NULL;
		}
		while (parser->position < parser->length && is_digit(parser->text[parser->position]) == true) {
			parser->position++;
		}
	}

	/* exponent */
	if (parser->position < parser->length && (parser->text[parser->position] == 'e' || parser->text[parser->position] == 'E')) {
		is_float = true;
		parser->position++;
		if (parser->position < parser->length && (parser->text[parser->position] == '+' || parser->text[parser->position] == '-')) {
			parser->position++;
		}
		if (parser->position >= parser->length || is_digit(parser->text[parser->position]) == false) {
			PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "expected a digit in the exponent");
			return NULL;
		}
		while (parser->position < parser->length && is_digit(parser->text[parser->position]) == true) {
			parser->position++;
		}
	}

	if (is_float == true) {
		size_t text_length = parser->position - start;
		if (text_length >= JSON_MAX_NUMBER_TEXT) {
			PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "number longer than %d characters", JSON_MAX_NUMBER_TEXT - 1);
			return NULL;
		}
		char buffer[JSON_MAX_NUMBER_TEXT];
		memcpy(buffer, parser->text + start, text_length);
		buffer[text_length] = '\0';

		double parsed = strtod(buffer, NULL);
		if (isinf(parsed) != 0) {
			PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "number is too large for a double");
			return NULL;
		}
		struct json_value *value = new_value(parser, JSON_NUMBER_FLOAT);
		if (value == NULL) {
			return NULL;
		}
		value->data.float_value = parsed; /* tiny values round to 0 or a denormal, which is fine */
		return value;
	}

	/* integer: accumulate the magnitude exactly, with an overflow check. */
	size_t digits_start = start + (is_negative == true ? 1 : 0);
	uint64_t magnitude = 0;
	for (size_t i = digits_start; i < integer_end; i++) {
		uint64_t digit = (uint64_t)(parser->text[i] - '0');
		if (magnitude > (UINT64_MAX - digit) / 10) {
			parser->position = start;
			PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "integer does not fit in 64 bits");
			return NULL;
		}
		magnitude = magnitude * 10 + digit;
	}

	if (is_negative == false) {
		struct json_value *value = new_value(parser, JSON_NUMBER_UNSIGNED);
		if (value == NULL) {
			return NULL;
		}
		value->data.unsigned_value = magnitude;
		return value;
	}

	/* the most negative int64 has magnitude 2^63, one more than INT64_MAX. */
	if (magnitude > (uint64_t)INT64_MAX + 1) {
		parser->position = start;
		PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "negative integer does not fit in int64");
		return NULL;
	}
	struct json_value *value = new_value(parser, JSON_NUMBER_SIGNED);
	if (value == NULL) {
		return NULL;
	}
	if (magnitude == (uint64_t)INT64_MAX + 1) {
		value->data.signed_value = INT64_MIN;
	} else {
		value->data.signed_value = -(int64_t)magnitude;
	}
	return value;
}

static char *parse_string(struct parser *parser) {
	parser->position++; /* skip opening '"' */

	size_t capacity = 32;
	size_t count = 0;
	char *result = malloc(capacity);
	if (result == NULL) {
		PARSER_FAIL(parser, TENSOR_ERR_ALLOC, "cannot allocate %zu bytes for a string", capacity);
		return NULL;
	}

	while (parser->position < parser->length) {
		unsigned char c = (unsigned char)parser->text[parser->position];

		if (c == '"') {
			parser->position++;
			result[count] = '\0';
			return result;
		}
		if (c < 0x20) {
			PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "control character 0x%02x inside a string must be escaped", (unsigned int)c);
			goto fail;
		}

		/* room for the longest single step (4 UTF-8 bytes) plus the NUL. */
		if (count + 5 > capacity) {
			size_t new_capacity = capacity * 2;
			char *grown = realloc(result, new_capacity);
			if (grown == NULL) {
				PARSER_FAIL(parser, TENSOR_ERR_ALLOC, "cannot grow a string to %zu bytes", new_capacity);
				goto fail;
			}
			result = grown;
			capacity = new_capacity;
		}

		if (c != '\\') {
			result[count++] = (char)c; /* UTF-8 bytes pass through unchanged */
			parser->position++;
			continue;
		}

		parser->position++; /* skip '\' */
		if (parser->position >= parser->length) {
			PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "unexpected end of input after '\\'");
			goto fail;
		}
		char escape = parser->text[parser->position];
		parser->position++;

		switch (escape) {
		case '"':
			result[count++] = '"';
			break;
		case '\\':
			result[count++] = '\\';
			break;
		case '/':
			result[count++] = '/';
			break;
		case 'b':
			result[count++] = '\b';
			break;
		case 'f':
			result[count++] = '\f';
			break;
		case 'n':
			result[count++] = '\n';
			break;
		case 'r':
			result[count++] = '\r';
			break;
		case 't':
			result[count++] = '\t';
			break;
		case 'u': {
			uint32_t code = 0;
			if (parse_hex4(parser, &code) == false) {
				goto fail;
			}
			if (code >= 0xDC00 && code <= 0xDFFF) {
				PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "unpaired low surrogate in \\u escape");
				goto fail;
			}
			if (code >= 0xD800 && code <= 0xDBFF) {
				if (match_literal(parser, "\\u", 2) == false) {
					PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "high surrogate not followed by a \\u low surrogate");
					goto fail;
				}
				uint32_t low = 0;
				if (parse_hex4(parser, &low) == false) {
					goto fail;
				}
				if (low < 0xDC00 || low > 0xDFFF) {
					PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "invalid low surrogate in \\u escape");
					goto fail;
				}
				code = 0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
			}
			if (code == 0) {
				PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "\\u0000 is not supported in strings");
				goto fail;
			}
			if (code <= 0x7F) {
				result[count++] = (char)code;
			} else if (code <= 0x7FF) {
				result[count++] = (char)(0xC0 | (code >> 6));
				result[count++] = (char)(0x80 | (code & 0x3F));
			} else if (code <= 0xFFFF) {
				result[count++] = (char)(0xE0 | (code >> 12));
				result[count++] = (char)(0x80 | ((code >> 6) & 0x3F));
				result[count++] = (char)(0x80 | (code & 0x3F));
			} else {
				result[count++] = (char)(0xF0 | (code >> 18));
				result[count++] = (char)(0x80 | ((code >> 12) & 0x3F));
				result[count++] = (char)(0x80 | ((code >> 6) & 0x3F));
				result[count++] = (char)(0x80 | (code & 0x3F));
			}
			break;
		}
		default:
			parser->position--;
			PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "invalid escape '\\%c'", escape);
			goto fail;
		}
	}

	PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "unterminated string");

fail:
	free(result);
	return NULL;
}

static bool parse_hex4(struct parser *parser, uint32_t *code_out) {
	if (parser->length - parser->position < 4) {
		PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "%s", "\\u escape needs 4 hex digits");
		return false;
	}
	uint32_t code = 0;
	for (int i = 0; i < 4; i++) {
		int digit = hex_digit_value(parser->text[parser->position]);
		if (digit < 0) {
			PARSER_FAIL(parser, TENSOR_ERR_FORMAT, "invalid hex digit '%c' in \\u escape", parser->text[parser->position]);
			return false;
		}
		code = (code << 4) | (uint32_t)digit;
		parser->position++;
	}
	*code_out = code;
	return true;
}

static bool match_literal(struct parser *parser, const char *literal, size_t literal_length) {
	if (parser->length - parser->position < literal_length) {
		return false;
	}
	if (memcmp(parser->text + parser->position, literal, literal_length) != 0) {
		return false;
	}
	parser->position += literal_length;
	return true;
}

static void skip_whitespace(struct parser *parser) {
	while (parser->position < parser->length) {
		char c = parser->text[parser->position];
		if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
			return;
		}
		parser->position++;
	}
}

static bool is_digit(char c) { return c >= '0' && c <= '9'; }

static int hex_digit_value(char c) {
	if (c >= '0' && c <= '9') {
		return c - '0';
	}
	if (c >= 'a' && c <= 'f') {
		return c - 'a' + 10;
	}
	if (c >= 'A' && c <= 'F') {
		return c - 'A' + 10;
	}
	return -1;
}

static struct json_value *new_value(struct parser *parser, enum json_type type) {
	struct json_value *value = calloc(1, sizeof(struct json_value));
	if (value == NULL) {
		PARSER_FAIL(parser, TENSOR_ERR_ALLOC, "cannot allocate %zu bytes for a value", sizeof(struct json_value));
		return NULL;
	}
	value->type = type;
	return value;
}

static const char *json_type_name(enum json_type type) {
	switch (type) {
	case JSON_NULL:
		return "null";
	case JSON_BOOL:
		return "bool";
	case JSON_NUMBER_UNSIGNED:
		return "unsigned integer";
	case JSON_NUMBER_SIGNED:
		return "signed integer";
	case JSON_NUMBER_FLOAT:
		return "float";
	case JSON_STRING:
		return "string";
	case JSON_ARRAY:
		return "array";
	case JSON_OBJECT:
		return "object";
	}
	return "unknown";
}

#undef PARSER_FAIL
#undef JSON_MAX_NUMBER_TEXT
