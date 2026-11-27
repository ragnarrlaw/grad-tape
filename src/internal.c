#include "internal.h"
#include "lib.h"

float *tensor_f32(const struct tensor *t) {
	INTERNAL_ASSERT(t->dtype == DATA_TYPE_FLOAT32, "tensors must have the type float, got %d", (int)t->dtype);
	return (float *)t->data_ptr;
}

int64_t *tensor_i64(const struct tensor *t) {
	INTERNAL_ASSERT(t->dtype == DATA_TYPE_INT64, "tensors must have the type int64_t, got %d", (int)t->dtype);
	return (int64_t *)t->data_ptr;
}

size_t tensor_data_type_size(enum tensor_data_type type) {
	switch (type) {
	case DATA_TYPE_FLOAT32:
		return sizeof(float);
	case DATA_TYPE_INT64:
		return sizeof(int64_t);
	}
	INTERNAL_ASSERT(false, "unknown data type %d", (int)type);
	return 0;
}

bool tensor_data_type_is_floating(enum tensor_data_type type) {
	switch (type) {
	case DATA_TYPE_FLOAT32:
		return true;
	case DATA_TYPE_INT64:
		return false;
	}
	INTERNAL_ASSERT(false, "unknown data type %d", (int)type);
	return false;
}
