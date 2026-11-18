#include "test.h"

static size_t tests_run = 0;
static size_t tests_passed = 0;
static size_t tests_failed = 0;
static bool current_test_failed = false;
static const char *current_test_name = NULL;
