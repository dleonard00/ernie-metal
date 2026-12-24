SDK := macosx
METAL := xcrun -sdk $(SDK) metal -std=metal4.1 -O3 -ffast-math -I metal
METALLIB := xcrun -sdk $(SDK) metallib
CXX := xcrun -sdk $(SDK) clang++ -O3 -std=c++20 -arch arm64

INCLUDES := -I native -I src
LDFLAGS := -lpthread -framework Metal -framework Foundation -framework Accelerate

HAS_METAL := $(shell xcrun --find metal >/dev/null 2>&1 && echo 1 || echo 0)

ifeq ($(HAS_METAL),1)
all: build/ernie.metallib build/ernie-test build/ernie-http build/libernie_metal.dylib
else
all: build/ernie-test build/ernie-http build/libernie_metal.dylib
endif

native: build/ernie-test build/ernie-http build/libernie_metal.dylib

build:
	mkdir -p build

build/kernels_ernie.air: metal/kernels_ernie.metal metal/common.metal | build
	$(METAL) -c metal/kernels_ernie.metal -o $@

build/kernels_prefill.air: metal/kernels_prefill.metal metal/common.metal | build
	$(METAL) -c metal/kernels_prefill.metal -o $@

build/kernels_dspark.air: metal/kernels_dspark.metal metal/common.metal | build
	$(METAL) -c metal/kernels_dspark.metal -o $@

build/kernels_r2.air: metal/kernels_r2.metal metal/common.metal | build
	$(METAL) -c metal/kernels_r2.metal -o $@

build/kernels_r3.air: metal/kernels_r3.metal metal/common.metal | build
	$(METAL) -c metal/kernels_r3.metal -o $@

build/kernels_r4.air: metal/kernels_r4.metal metal/common.metal | build
	$(METAL) -c metal/kernels_r4.metal -o $@

build/kernels_r5.air: metal/kernels_r5.metal metal/common.metal | build
	$(METAL) -c metal/kernels_r5.metal -o $@

build/kernels_r6.air: metal/kernels_r6.metal metal/common.metal | build
	$(METAL) -c metal/kernels_r6.metal -o $@

build/kernels_r7.air: metal/kernels_r7.metal metal/common.metal | build
	$(METAL) -c metal/kernels_r7.metal -o $@

build/kernels_r8.air: metal/kernels_r8.metal metal/common.metal | build
	$(METAL) -c metal/kernels_r8.metal -o $@

build/kernels_r9.air: metal/kernels_r9.metal metal/common.metal | build
	$(METAL) -c metal/kernels_r9.metal -o $@

build/ernie.metallib: build/kernels_ernie.air build/kernels_prefill.air build/kernels_dspark.air build/kernels_r2.air build/kernels_r3.air build/kernels_r4.air build/kernels_r5.air build/kernels_r6.air build/kernels_r7.air build/kernels_r8.air build/kernels_r9.air
	$(METALLIB) $^ -o $@

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(CXX) -fobjc-arc -fPIC -I native -c native/metal_bridge.mm -o $@

build/test_main.o: src/test_main.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(INCLUDES) -c src/test_main.cpp -o $@

build/http_server.o: src/http_server.cpp src/bpe_detok.hpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(INCLUDES) -c src/http_server.cpp -o $@

build/c_api.o: src/c_api.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) -fPIC $(INCLUDES) -c src/c_api.cpp -o $@

build/ernie-test: build/test_main.o build/metal_bridge.o
	$(CXX) $^ $(LDFLAGS) -o $@

build/ernie-http: build/http_server.o build/metal_bridge.o
	$(CXX) $^ $(LDFLAGS) -o $@

build/libernie_metal.dylib: build/c_api.o build/metal_bridge.o
	$(CXX) -shared $^ $(LDFLAGS) -o $@

clean:
	rm -rf build

.PHONY: all native clean
