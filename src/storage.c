#include "internal.h"
#include "lib.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define FLAG_STORAGE_OWNED (1u << 0)	// (0000 0001)
#define FLAG_STORAGE_BORROWED (1u << 1) // (0000 0010)

size_t align_size(size_t alignment, size_t size);
float *block_alloc(size_t size);	  // allocate a contiguous zeroed out block of size size
void block_dealloc(float *ptr);		  // free the block pointed by ptr
void block_dealloc_no_op(float *ptr); // performs no freeing, used for wrapping

size_t align_size(size_t alignment, size_t size) { return ((size + alignment - 1) / alignment) * alignment; }

struct storage *storage_init(size_t n_elements) {
	CHECK_OR_RETURN_NULL(n_elements > 0, TENSOR_ERR_ARGUMENT, "number of elements must be greater than zero, given %zu", n_elements);

	float *block = NULL;
	struct storage *s = NULL;

	/*
	 * condition: n_elements <= (SIZE_MAX - (ALIGNMENT_WIDTH - 1)) / sizeof(float),
	 * must hold and the reason for this SIZE_MAX - (ALIGNMENT_WIDTH - 1) is that in the align
	 * we add alignment - 1 to the requested bytes, this addition itself can overflow
	 * if the n_elements is set to SIZE_MAX or near that
	 */
	CHECK_OR_RETURN_NULL(n_elements <= (SIZE_MAX - (ALIGNMENT_WIDTH - 1)) / sizeof(float), TENSOR_ERR_OVERFLOW, "size_t overflow for total size required for allocating storage");
	size_t size = align_size(ALIGNMENT_WIDTH, n_elements * sizeof(float));

	block = (float *)aligned_alloc(ALIGNMENT_WIDTH, size);
	CHECK_OR_GOTO(block != NULL, cleanup, TENSOR_ERR_ALLOC, "memory allocation failure, cannot allocate %zu bytes with alignment %d", size, ALIGNMENT_WIDTH);

	s = (struct storage *)calloc(1, sizeof(struct storage));
	CHECK_OR_GOTO(s != NULL, cleanup, TENSOR_ERR_ALLOC, "memory allocation failure, cannot allocate %zu bytes", sizeof(struct storage));

	s->block_ptr = block;
	s->n_elements = n_elements;
	s->size = size;
	s->flags = FLAG_STORAGE_OWNED;
	atomic_init(&s->refs, 1);
	s->alloc_fn = block_alloc;
	s->dealloc_fn = block_dealloc;
	return s;

cleanup:
	free(s);
	free(block);
	return NULL;
}

struct storage *storage_wrap(float *ptr, size_t n_elements, size_t total_size) {
	CHECK_OR_RETURN_NULL(ptr != NULL, TENSOR_ERR_ARGUMENT, "block pointer is set to NULL");
	CHECK_OR_RETURN_NULL(n_elements > 0, TENSOR_ERR_ARGUMENT, "number of elements set to zero");
	CHECK_OR_RETURN_NULL(total_size > 0, TENSOR_ERR_ARGUMENT, "total size of the block must be greater than zero");
	CHECK_OR_RETURN_NULL(total_size >= n_elements * sizeof(float), TENSOR_ERR_ARGUMENT, "total size of the block must be greater than or equal to the size required for the total number of elements");

	struct storage *s = NULL;
	s = (struct storage *)calloc(1, sizeof(struct storage));
	CHECK_OR_GOTO(s != NULL, cleanup, TENSOR_ERR_ALLOC, "memory allocation failure, cannot allocate %zu bytes", sizeof(struct storage));

	s->flags = FLAG_STORAGE_BORROWED;
	s->n_elements = n_elements;
	s->size = total_size;
	atomic_init(&s->refs, 1);
	s->block_ptr = ptr;
	s->alloc_fn = block_alloc;
	s->dealloc_fn = block_dealloc_no_op;
	return s;

cleanup:
	free(s);
	return NULL;
}

struct storage *storage_retain(struct storage *s) {
	INTERNAL_ASSERT(s != NULL, "storage pointer is set to NULL");
	atomic_fetch_add_explicit(&s->refs, 1, memory_order_relaxed);
	return s;
}

void storage_release(struct storage *s) {
	if (s == NULL)
		return;
	int prev = atomic_fetch_sub_explicit(&s->refs, 1, memory_order_acq_rel);
	INTERNAL_ASSERT(prev >= 1, "use-after-free detected, storage release called on already freed up memory");
	if (prev == 1) {
		s->dealloc_fn(s->block_ptr);
		free(s);
	}
}

float *block_alloc(size_t size) {
	INTERNAL_ASSERT(size > 0, "block allocation size must be greater than zero, given %zu", size);
	return (float *)aligned_alloc(ALIGNMENT_WIDTH, align_size(ALIGNMENT_WIDTH, size));
}

void block_dealloc(float *ptr) { free(ptr); }

void block_dealloc_no_op(float *ptr) {}

#ifdef TENSOR_CORE_TEST

#include "test.h"
#include <stdint.h>

/* STO-01 */
static void test_align_size(void) {
	ASSERT_EQ_SIZE_T(align_size(32, 1), 32);
	ASSERT_EQ_SIZE_T(align_size(32, 32), 32);
	ASSERT_EQ_SIZE_T(align_size(32, 33), 64);
	ASSERT_EQ_SIZE_T(align_size(32, 0), 0);
}

/* STO-02, STO-03 */
static void test_storage_init_basic(void) {
	struct storage *s = storage_init(6);
	REQUIRE_NOT_NULL(s);
	ASSERT_EQ_SIZE_T(s->n_elements, 6);
	ASSERT_EQ_INT(atomic_load(&s->refs), 1);
	ASSERT_TRUE(s->flags == FLAG_STORAGE_OWNED);
	ASSERT_EQ_SIZE_T((uintptr_t)s->block_ptr % ALIGNMENT_WIDTH, 0);
	storage_release(s);
}

/* STO-04 */
static void test_storage_init_size_rounding(void) {
	struct storage *s = storage_init(6); /* 24 bytes -> 32 */
	REQUIRE_NOT_NULL(s);
	ASSERT_EQ_SIZE_T(s->size, 32);
	storage_release(s);

	s = storage_init(8); /* 32 bytes -> 32 */
	REQUIRE_NOT_NULL(s);
	ASSERT_EQ_SIZE_T(s->size, 32);
	storage_release(s);

	s = storage_init(9); /* 36 bytes -> 64 */
	REQUIRE_NOT_NULL(s);
	ASSERT_EQ_SIZE_T(s->size, 64);
	storage_release(s);
}

/* STO-05: the sanitizer reports any out-of-bounds access */
static void test_storage_init_block_usable(void) {
	struct storage *s = storage_init(6);
	REQUIRE_NOT_NULL(s);
	for (size_t i = 0; i < s->n_elements; i++) {
		s->block_ptr[i] = (float)i;
	}
	for (size_t i = 0; i < s->n_elements; i++) {
		ASSERT_EQ_FLOAT(s->block_ptr[i], (float)i, 0.0);
	}
	storage_release(s);
}

/* STO-06 */
static void test_storage_init_rejects_zero(void) {
	tensor_clear_error();
	test_silence_errors();
	struct storage *s = storage_init(0);
	test_restore_errors();
	ASSERT_TRUE(s == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
}

/* STO-07 */
static void test_storage_init_rejects_overflow(void) {
	tensor_clear_error();
	test_silence_errors();
	struct storage *s = storage_init(SIZE_MAX / sizeof(float) + 1);
	test_restore_errors();
	ASSERT_TRUE(s == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_OVERFLOW);
}

/* STO-07b: the alignment rounding must not wrap around */
static void test_storage_init_rejects_alignment_overflow(void) {
	tensor_clear_error();
	test_silence_errors();
	struct storage *s = storage_init(SIZE_MAX / sizeof(float));
	test_restore_errors();
	ASSERT_TRUE(s == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_OVERFLOW);
	storage_release(s); /* NULL-safe; cleans up if the check above failed */
}

/* STO-08 */
static void test_storage_wrap_basic(void) {
	float buffer[6] = {0, 1, 2, 3, 4, 5};
	struct storage *s = storage_wrap(buffer, 6, sizeof(buffer));
	REQUIRE_NOT_NULL(s);
	ASSERT_TRUE(s->block_ptr == buffer);
	ASSERT_EQ_SIZE_T(s->n_elements, 6);
	ASSERT_TRUE(s->flags == FLAG_STORAGE_BORROWED);
	ASSERT_EQ_INT(atomic_load(&s->refs), 1);
	storage_release(s);
}

/* STO-09: a heap buffer, so the sanitizer catches both a wrong free and a use-after-free */
static void test_storage_wrap_does_not_free_buffer(void) {
	float *buffer = malloc(6 * sizeof(float));
	REQUIRE_NOT_NULL(buffer);
	struct storage *s = storage_wrap(buffer, 6, 6 * sizeof(float));
	if (s == NULL) {
		free(buffer);
		REQUIRE_NOT_NULL(s);
	}
	storage_release(s);
	buffer[0] = 42.0f; /* use-after-free would be reported here */
	ASSERT_EQ_FLOAT(buffer[0], 42.0f, 0.0);
	free(buffer); /* double free would be reported here */
}

/* STO-10 */
static void test_storage_wrap_rejects_bad_arguments(void) {
	float buffer[6] = {0};
	struct storage *s = NULL;
	test_silence_errors();

	tensor_clear_error();
	s = storage_wrap(NULL, 6, sizeof(buffer));
	ASSERT_TRUE(s == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	storage_release(s);

	tensor_clear_error();
	s = storage_wrap(buffer, 0, sizeof(buffer));
	ASSERT_TRUE(s == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	storage_release(s);

	tensor_clear_error();
	s = storage_wrap(buffer, 6, 0);
	ASSERT_TRUE(s == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	storage_release(s);

	test_restore_errors();
}

/* STO-11 */
static void test_storage_retain_returns_same_pointer(void) {
	struct storage *s = storage_init(4);
	REQUIRE_NOT_NULL(s);
	ASSERT_TRUE(storage_retain(s) == s);
	ASSERT_EQ_INT(atomic_load(&s->refs), 2);
	storage_release(s);
	storage_release(s);
}

/* STO-12 */
static void test_storage_retain_release_counting(void) {
	struct storage *s = storage_init(4);
	REQUIRE_NOT_NULL(s);
	storage_retain(s);
	storage_release(s);
	ASSERT_EQ_INT(atomic_load(&s->refs), 1);
	s->block_ptr[3] = 7.0f;
	ASSERT_EQ_FLOAT(s->block_ptr[3], 7.0f, 0.0);
	storage_release(s);
}

/* STO-13 */
static void test_storage_release_null(void) {
	storage_release(NULL);
	ASSERT_TRUE(true);
}

void storage_run_tests(void) {
	RUN_TEST(test_align_size);
	RUN_TEST(test_storage_init_basic);
	RUN_TEST(test_storage_init_size_rounding);
	RUN_TEST(test_storage_init_block_usable);
	RUN_TEST(test_storage_init_rejects_zero);
	RUN_TEST(test_storage_init_rejects_overflow);
	RUN_TEST(test_storage_init_rejects_alignment_overflow);
	RUN_TEST(test_storage_wrap_basic);
	RUN_TEST(test_storage_wrap_does_not_free_buffer);
	RUN_TEST(test_storage_wrap_rejects_bad_arguments);
	RUN_TEST(test_storage_retain_returns_same_pointer);
	RUN_TEST(test_storage_retain_release_counting);
	RUN_TEST(test_storage_release_null);
}

#endif /* TENSOR_CORE_TEST */
