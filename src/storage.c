#include "internal.h"
#include "lib.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define FLAG_STORAGE_OWNED (1u << 0)	// (0000 0001)
#define FLAG_STORAGE_BORROWED (1u << 1) // (0000 0010)

size_t align_size(size_t alignment, size_t size_in_bytes);
void *block_alloc(size_t size_in_bytes);		 // allocate a contiguous block of size size_in_bytes
void block_dealloc(void *ptr);		 // free the block pointed by ptr
void block_dealloc_no_op(void *ptr); // performs no freeing, used for wrapping

size_t align_size(size_t alignment, size_t size) { return ((size + alignment - 1) / alignment) * alignment; }

struct storage *storage_init(size_t size_in_bytes) {
	CHECK_OR_RETURN_NULL(size_in_bytes > 0, TENSOR_ERR_ARGUMENT, "size of the block to allocated must be greater than zero, given %zu", size_in_bytes);

	void *block = NULL;
	struct storage *s = NULL;

	CHECK_OR_RETURN_NULL(size_in_bytes <= SIZE_MAX - (ALIGNMENT_WIDTH - 1), TENSOR_ERR_OVERFLOW, "size %zu bytes overflows when rounded up to the %d-byte alignment", size_in_bytes, ALIGNMENT_WIDTH);
	size_t aligned_size_in_bytes = align_size(ALIGNMENT_WIDTH, size_in_bytes);

	block = aligned_alloc(ALIGNMENT_WIDTH, aligned_size_in_bytes);
	CHECK_OR_GOTO(block != NULL, cleanup, TENSOR_ERR_ALLOC, "memory allocation failure, cannot allocate %zu bytes with alignment %d", size_in_bytes, ALIGNMENT_WIDTH);

	s = (struct storage *)calloc(1, sizeof(struct storage));
	CHECK_OR_GOTO(s != NULL, cleanup, TENSOR_ERR_ALLOC, "memory allocation failure, cannot allocate %zu bytes", sizeof(struct storage));

	s->block_ptr = block;
	s->size_in_bytes = aligned_size_in_bytes;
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

struct storage *storage_wrap(void *ptr, size_t total_size_in_bytes) {
	CHECK_OR_RETURN_NULL(ptr != NULL, TENSOR_ERR_ARGUMENT, "block pointer is set to NULL");
	CHECK_OR_RETURN_NULL(total_size_in_bytes > 0, TENSOR_ERR_ARGUMENT, "total size of the block must be greater than zero");

	struct storage *s = NULL;
	s = (struct storage *)calloc(1, sizeof(struct storage));
	CHECK_OR_GOTO(s != NULL, cleanup, TENSOR_ERR_ALLOC, "memory allocation failure, cannot allocate %zu bytes", sizeof(struct storage));

	s->flags = FLAG_STORAGE_BORROWED;
	s->size_in_bytes = total_size_in_bytes;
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

void *block_alloc(size_t size_in_bytes) {
	INTERNAL_ASSERT(size_in_bytes > 0, "block allocation size must be greater than zero, given %zu", size_in_bytes);
	return (void *)aligned_alloc(ALIGNMENT_WIDTH, align_size(ALIGNMENT_WIDTH, size_in_bytes));
}

void block_dealloc(void *ptr) { free(ptr); }

void block_dealloc_no_op(void *ptr) {
	(void)ptr;
}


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
	struct storage *s = storage_init(24);
	REQUIRE_NOT_NULL(s);
	ASSERT_EQ_INT(atomic_load(&s->refs), 1);
	ASSERT_TRUE(s->flags == FLAG_STORAGE_OWNED);
	ASSERT_EQ_SIZE_T((uintptr_t)s->block_ptr % ALIGNMENT_WIDTH, 0);
	storage_release(s);
}

/* STO-04: sizes are rounded up to the alignment */
static void test_storage_init_size_rounding(void) {
	const size_t requested[] = {1, 24, 32, 36};
	const size_t expected[] = {32, 32, 32, 64};
	for (size_t i = 0; i < 4; i++) {
		struct storage *s = storage_init(requested[i]);
		REQUIRE_NOT_NULL(s);
		ASSERT_EQ_SIZE_T(s->size_in_bytes, expected[i]);
		storage_release(s);
	}
}

/* STO-05: the whole block is usable, as any type (the sanitizer reports out-of-bounds access) */
static void test_storage_init_block_usable(void) {
	struct storage *s = storage_init(6 * sizeof(float));
	REQUIRE_NOT_NULL(s);
	float *values = (float *)s->block_ptr;
	for (size_t i = 0; i < 6; i++) {
		values[i] = (float)i;
	}
	for (size_t i = 0; i < 6; i++) {
		ASSERT_EQ_FLOAT(values[i], (float)i, 0.0);
	}
	storage_release(s);

	s = storage_init(3 * sizeof(int64_t));
	REQUIRE_NOT_NULL(s);
	int64_t *integers = (int64_t *)s->block_ptr;
	integers[2] = INT64_MAX;
	ASSERT_TRUE(integers[2] == INT64_MAX);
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

/* STO-07: the alignment rounding must not wrap around */
static void test_storage_init_rejects_alignment_overflow(void) {
	test_silence_errors();

	tensor_clear_error();
	struct storage *s = storage_init(SIZE_MAX);
	ASSERT_TRUE(s == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_OVERFLOW);
	storage_release(s);

	tensor_clear_error();
	s = storage_init(SIZE_MAX - (ALIGNMENT_WIDTH - 2)); /* one byte past the largest size that can be rounded */
	ASSERT_TRUE(s == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_OVERFLOW);
	storage_release(s);

	test_restore_errors();
}

/* STO-08 */
static void test_storage_wrap_basic(void) {
	float buffer[6] = {0, 1, 2, 3, 4, 5};
	struct storage *s = storage_wrap(buffer, sizeof(buffer));
	REQUIRE_NOT_NULL(s);
	ASSERT_TRUE(s->block_ptr == (void *)buffer);
	ASSERT_EQ_SIZE_T(s->size_in_bytes, sizeof(buffer));
	ASSERT_TRUE(s->flags == FLAG_STORAGE_BORROWED);
	ASSERT_EQ_INT(atomic_load(&s->refs), 1);
	storage_release(s);
}

/* STO-09: a heap buffer, so the sanitizer catches both a wrong free and a use-after-free */
static void test_storage_wrap_does_not_free_buffer(void) {
	float *buffer = malloc(6 * sizeof(float));
	REQUIRE_NOT_NULL(buffer);
	struct storage *s = storage_wrap(buffer, 6 * sizeof(float));
	if (s == NULL) {
		free(buffer);
		REQUIRE_NOT_NULL(s);
	}
	storage_release(s);
	buffer[0] = 42.0f; /* a use-after-free would be reported here */
	ASSERT_EQ_FLOAT(buffer[0], 42.0f, 0.0);
	free(buffer); /* a double free would be reported here */
}

/* STO-10 */
static void test_storage_wrap_rejects_bad_arguments(void) {
	float buffer[6] = {0};
	struct storage *s = NULL;
	test_silence_errors();

	tensor_clear_error();
	s = storage_wrap(NULL, sizeof(buffer));
	ASSERT_TRUE(s == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	storage_release(s);

	tensor_clear_error();
	s = storage_wrap(buffer, 0);
	ASSERT_TRUE(s == NULL);
	ASSERT_LAST_ERROR(TENSOR_ERR_ARGUMENT);
	storage_release(s);

	test_restore_errors();
}

/* STO-11 */
static void test_storage_retain_returns_same_pointer(void) {
	struct storage *s = storage_init(16);
	REQUIRE_NOT_NULL(s);
	ASSERT_TRUE(storage_retain(s) == s);
	ASSERT_EQ_INT(atomic_load(&s->refs), 2);
	storage_release(s);
	storage_release(s);
}

/* STO-12 */
static void test_storage_retain_release_counting(void) {
	struct storage *s = storage_init(4 * sizeof(float));
	REQUIRE_NOT_NULL(s);
	storage_retain(s);  /* 2 */
	storage_release(s); /* 1: must still be alive */
	ASSERT_EQ_INT(atomic_load(&s->refs), 1);
	float *values = (float *)s->block_ptr;
	values[3] = 7.0f; /* the sanitizer reports this if the block was already freed */
	ASSERT_EQ_FLOAT(values[3], 7.0f, 0.0);
	storage_release(s); /* 0: freed */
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
	RUN_TEST(test_storage_init_rejects_alignment_overflow);
	RUN_TEST(test_storage_wrap_basic);
	RUN_TEST(test_storage_wrap_does_not_free_buffer);
	RUN_TEST(test_storage_wrap_rejects_bad_arguments);
	RUN_TEST(test_storage_retain_returns_same_pointer);
	RUN_TEST(test_storage_retain_release_counting);
	RUN_TEST(test_storage_release_null);
}

#endif /* TENSOR_CORE_TEST */
