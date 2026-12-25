CC     := cc
CFLAGS := -std=c11 -Wall -Wextra -Wpedantic -Iinclude -Isrc
LDLIBS := -lm
BUILD  := build
SAN := -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=undefined -fno-omit-frame-pointer -g -O1
DEBUG  := $(SAN)
LUA_DIR := embed/lua-5.5.1
LUA_LIB := $(LUA_DIR)/src/liblua.a

# if you make a new file add it to this as well
SOURCES := src/error.c \
           src/internal.c \
           src/rand_state.c \
           src/model.c \
           src/layer.c \
           src/storage.c \
           src/tensor.c \
           src/tape.c \
           src/json/json_writer.c \
           src/json/json_parser.c \
           src/grad_checker.c \
           src/loader/idx.c \
           src/safetensor.c

# never edit these two lines
OBJECTS      := $(SOURCES:src/%.c=$(BUILD)/%.o)
TEST_OBJECTS := $(SOURCES:src/%.c=$(BUILD)/test/%.o)

# build the library - name is hosea
$(BUILD)/libhosea.a: $(OBJECTS)
	ar rcs $@ $^

$(BUILD)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -O2 -MMD -MP -c $< -o $@

# build the tests, sanitizers on, in-file tests turned on
$(BUILD)/test/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEBUG) -DTENSOR_CORE_TEST -Itest -MMD -MP -c $< -o $@

$(BUILD)/run_tests: $(TEST_OBJECTS) test/test.c test/main.c
	$(CC) $(CFLAGS) $(DEBUG) -DTENSOR_CORE_TEST -Itest $^ -o $@ $(LDLIBS)

test: $(BUILD)/run_tests
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1 ./$(BUILD)/run_tests

init:
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)

reset: clean init

xor-mlp: $(SOURCES) examples/1-xor/xor.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(SAN) $(SOURCES) examples/1-xor/xor.c -o build/xor-mlp $(LDLIBS)

run-xor-mlp: xor-mlp
	./build/xor-mlp

housing-neuron-gc: $(SOURCES) examples/2-housing/neuron-grad-check.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(SAN) $(SOURCES) examples/2-housing/neuron-grad-check.c -o build/housing-neuron-grad-check $(LDLIBS)

run-housing-neuron-gc: housing-neuron-gc
	./build/housing-neuron-grad-check

housing-mlp: $(SOURCES) examples/2-housing/mlp.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(SAN) $(SOURCES) examples/2-housing/mlp.c -o build/housing-mlp $(LDLIBS)

mnist-load: $(SOURCES) examples/3-mnist/mnist_load.c
	$(CC) $(CFLAGS) $(SAN) $(SOURCES) examples/3-mnist/mnist_load.c -o build/mnist-load $(LDLIBS)

run-mnist-load: mnist-load
	./build/mnist-load

mnist-train-asan: $(SOURCES) examples/3-mnist/mlp.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(SAN) $(SOURCES) examples/3-mnist/mlp.c -o build/mnist-train $(LDLIBS)

run-mnist-train-asan: mnist-train-asan
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1 ./$(BUILD)/mnist-train

mnist-train: $(SOURCES) examples/3-mnist/mlp.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -O2 $(SOURCES) examples/3-mnist/mlp.c -o $(BUILD)/mnist-train-fast $(LDLIBS)

run-mnist-train: mnist-train
	./$(BUILD)/mnist-train-fast

run-mnist-eval: $(SOURCES) examples/3-mnist/eval/main.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -O2 $(SOURCES) examples/3-mnist/eval/main.c -o $(BUILD)/mnist-eval $(LDLIBS)
	./$(BUILD)/mnist-eval

run-housing-mlp: housing-mlp
	./build/housing-mlp

npy-format: $(SOURCES) examples/4-npy-format/save-tensor.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(SAN) $(SOURCES) examples/4-npy-format/save-tensor.c -o build/save-tensor-npy-format $(LDLIBS)

run-npy-format: npy-format
	./build/save-tensor-npy-format

safetensors-format-save: $(SOURCES) examples/5-safetensors/save-tests/save-model.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(SAN) $(SOURCES) examples/5-safetensors/save-tests/save-model.c -o build/safetensors-format-save $(LDLIBS)

run-safetensors-format-save: safetensors-format-save
	./build/safetensors-format-save

safetensors-format-load: $(SOURCES) examples/5-safetensors/load-tests/load-model.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(SAN) $(SOURCES) examples/5-safetensors/load-tests/load-model.c -o build/safetensors-format-load $(LDLIBS)

run-safetensors-format-load: safetensors-format-load
	./build/safetensors-format-load

$(LUA_LIB):
	$(MAKE) -C $(LUA_DIR) linux

BINDING_SOURCES := lua/bind.c lua/main.c

$(BUILD)/libhosea: $(BINDING_SOURCES) $(BUILD)/libhosea.a $(LUA_LIB)
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -O2 -I$(LUA_DIR)/src $(BINDING_SOURCES) $(BUILD)/libhosea.a $(LUA_LIB) -o $@ $(LDLIBS)

.PHONY: clean test reset 
-include $(OBJECTS:.o=.d) $(TEST_OBJECTS:.o=.d)
