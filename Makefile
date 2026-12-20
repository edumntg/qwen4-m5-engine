CC      := clang
CXX     := clang++
CFLAGS  := -O3 -std=c11 -Wall -Wextra -Wno-unused-parameter -march=armv8.5-a -pthread
OBJCXX  := -O3 -std=c++17 -fobjc-arc -Wall -Wextra -Wno-unused-parameter -pthread
FRAMEWORKS := -framework Foundation -framework Metal

.PHONY: all clean test serve

all: build/pack_m5 build/qwen4_m5

build:
	@mkdir -p build

build/pack_m5: tools/pack_m5.c src/m5_format.h | build
	$(CC) $(CFLAGS) tools/pack_m5.c -lm -o $@

build/tokenizer.o: src/tokenizer.c src/tokenizer.h | build
	$(CC) $(CFLAGS) -c src/tokenizer.c -o $@

build/engram.o: src/engram.c src/engram.h src/m5_format.h | build
	$(CC) $(CFLAGS) -c src/engram.c -o $@

build/engine.o: src/engine.mm src/engine.h src/expert_stats.h src/expert_cache.h src/m5_format.h src/engram.h | build
	$(CXX) $(OBJCXX) -c src/engine.mm -o $@

build/server.o: src/server.mm src/server.h src/engine.h src/tokenizer.h src/m5_format.h | build
	$(CXX) $(OBJCXX) -c src/server.mm -o $@

build/main.o: src/main.mm src/engine.h src/tokenizer.h src/m5_format.h src/server.h | build
	$(CXX) $(OBJCXX) -c src/main.mm -o $@

build/qwen4_m5: build/tokenizer.o build/engram.o build/engine.o build/server.o build/main.o | build
	$(CXX) $(OBJCXX) $^ $(FRAMEWORKS) -lm -o $@

serve: build/qwen4_m5
	./build/qwen4_m5 --serve --port 8080

build/test_kernels: tests/test_kernels.mm build/engram.o src/m5_format.h src/engram.h | build
	$(CXX) $(OBJCXX) tests/test_kernels.mm build/engram.o $(FRAMEWORKS) -lm -o $@

build/test_routes: tests/test_routes.cpp src/expert_stats.h src/expert_cache.h src/engine.h src/m5_format.h src/engram.h | build
	$(CXX) -std=c++17 -Wall -Wextra $< -o $@

test: build/test_kernels build/test_routes
	./build/test_routes
	./build/test_kernels

clean:
	rm -rf build

.PHONY: bench-verify
build/bench_verify: benchmarks/verify.mm src/m5_format.h | build
	$(CXX) $(OBJCXX) $< $(FRAMEWORKS) -o $@

bench-verify: build/bench_verify build/bench_guard
	./build/bench_guard ./build/bench_verify $(CANDIDATE)

build/bench_guard: benchmarks/guard.mm | build
	$(CXX) $(OBJCXX) $< -framework Foundation -o $@

.PHONY: bench-layers
build/bench_layers: benchmarks/layers.mm src/engine.mm src/engine.h src/expert_stats.h src/expert_cache.h src/m5_format.h build/engram.o build/tokenizer.o | build
	$(CXX) $(OBJCXX) $< build/engram.o build/tokenizer.o $(FRAMEWORKS) -o $@

bench-layers: build/bench_layers build/bench_guard
	./build/bench_guard ./build/bench_layers

.PHONY: bench-recurrent
build/bench_recurrent: benchmarks/recurrent.mm src/engine.mm src/engine.h src/expert_stats.h src/expert_cache.h src/m5_format.h build/engram.o build/tokenizer.o | build
	$(CXX) $(OBJCXX) $< build/engram.o build/tokenizer.o $(FRAMEWORKS) -o $@

bench-recurrent: build/bench_recurrent build/bench_guard
	./build/bench_guard ./build/bench_recurrent

.PHONY: up up-observability down
up: build/qwen4_m5
	./scripts/run.sh

up-observability: build/qwen4_m5
	./scripts/run.sh --observability

down:
	docker compose --profile observability down
