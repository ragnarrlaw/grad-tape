CC     := cc
CFLAGS := -std=c11 -Wall -Wextra -Wpedantic -Iinclude -Isrc
DEBUG  := -g -O0 -fsanitize=address,undefined -fno-omit-frame-pointer
LDLIBS := -lm
BUILD  := build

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
	./$(BUILD)/run_tests

init:
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)

reset: clean init

xor-mlp: $(SOURCES) examples/1-xor/xor.c
	$(CC) $(CFLAGS) $(SAN) $(SOURCES) examples/1-xor/xor.c -o build/xor-mlp -lm

run-xor-mlp: xor-mlp
	./build/xor-mlp

housing-neuron-gc: $(SOURCES) examples/2-housing/neuron-grad-check.c
	$(CC) $(CFLAGS) $(SAN) $(SOURCES) examples/2-housing/neuron-grad-check.c -o build/housing-neuron-grad-check -lm

run-housing-neuron-gc: housing-neuron-gc
	./build/housing-neuron-grad-check

housing-mlp: $(SOURCES) examples/2-housing-with-activation/mlp.c
	$(CC) $(CFLAGS) $(SAN) $(SOURCES) examples/2-housing/mlp.c -o build/housing-mlp -lm

mnist-load: $(SOURCES) examples/3-mnist/mnist_load.c
	$(CC) $(CFLAGS) $(SAN) $(SOURCES) examples/3-mnist/mnist_load.c -o build/mnist-load -lm

run-mnist-load: mnist-load
	./build/mnist-load

run-housing-mlp: housing-mlp
	./build/housing-mlp

npy-format: $(SOURCES) examples/4-npy-format/save-tensor.c
	$(CC) $(CFLAGS) $(SAN) $(SOURCES) examples/4-npy-format/save-tensor.c -o build/save-tensor-npy-format -lm

run-npy-format: npy-format
	./build/save-tensor-npy-format

safetensors-format-save: $(SOURCES) examples/5-safetensors/save-tests/save-model.c
	$(CC) $(CFLAGS) $(SAN) $(SOURCES) examples/5-safetensors/save-tests/save-model.c -o build/safetensors-format-save -lm

run-safetensors-format-save: safetensors-format-save
	./build/safetensors-format-save

safetensors-format-load: $(SOURCES) examples/5-safetensors/load-tests/load-model.c
	$(CC) $(CFLAGS) $(SAN) $(SOURCES) examples/5-safetensors/load-tests/load-model.c -o build/safetensors-format-load -lm

run-safetensors-format-load: safetensors-format-load
	./build/safetensors-format-load

.PHONY: clean test clean init
-include $(OBJECTS:.o=.d) $(TEST_OBJECTS:.o=.d)
