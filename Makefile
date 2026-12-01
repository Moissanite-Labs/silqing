# SPDX-License-Identifier: Apache-2.0
# Silqing 2.0: Bare-Metal CUDA sm_86 + Intel AVX-512 Inference Engine Makefile.
# Builds strictly into /tmp/silqing_build/ so the source tree remains 0-ELF, 0-weights, 0-__pycache__.

SHELL := /bin/bash
.SHELLFLAGS := -euo pipefail -c

GCC       ?= gcc
CXX       ?= g++
NVCC      ?= $(shell command -v nvcc 2>/dev/null || echo /opt/cuda/bin/nvcc)
CUOBJDUMP ?= $(shell command -v cuobjdump 2>/dev/null || echo /opt/cuda/bin/cuobjdump)
PYTHON    ?= python3
CUDA_ARCH ?= -arch=sm_86
BUILD_DIR := /tmp/silqing_build

HOST_WARN         := -Wall,-Wextra,-Werror
CXX_CPU_FLAGS     := -O3 -std=c++20 -Wall -Wextra -Werror
AVX512_EXTRA_FLAGS ?=
AVX512_CFLAGS     := -O3 -fno-math-errno -mavx512f -mavx512bw -mavx512dq -mavx512vl -std=c11 -Wall -Wextra -Werror -pthread $(AVX512_EXTRA_FLAGS)
NVCC_FLAGS        := $(CUDA_ARCH) -O3 -std=c++20 --ptxas-options=-v --Werror all-warnings -Xcompiler $(HOST_WARN)

.PHONY: all compile-cpu compile-avx512 compile-cuda compile-shared audit-sass test-cpu clean

all: test-cpu

$(BUILD_DIR):
	@mkdir -p /tmp/silqing_build

compile-cpu: $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(CXX) $(CXX_CPU_FLAGS) -I. tests/silqing_cpu_selftest.cpp -ldl -lpthread -o /tmp/silqing_build/silqing_cpu_selftest

compile-avx512: $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(GCC) $(AVX512_CFLAGS) silqing_avx512.c -lm -o /tmp/silqing_build/silqing_avx512_test
	CUDA_VISIBLE_DEVICES="" $(GCC) $(AVX512_CFLAGS) -fPIC -DSILQING_AVX512_LIB -c silqing_avx512.c -o /tmp/silqing_build/silqing_avx512.o
	CUDA_VISIBLE_DEVICES="" $(GCC) $(AVX512_CFLAGS) -shared -fPIC -DSILQING_AVX512_LIB silqing_avx512.c -lm -o /tmp/silqing_build/libsilqing_avx512.so

compile-cuda: $(BUILD_DIR) compile-avx512
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(NVCC_FLAGS) -I. -c silqing_kernels_sm86.cu -o /tmp/silqing_build/silqing_kernels_sm86.o 2> /tmp/silqing_build/ptxas_kernels.log
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(NVCC_FLAGS) -I. -c silqing_bench_sm86.cu -o /tmp/silqing_build/silqing_bench_sm86.o 2> /tmp/silqing_build/ptxas_bench.log
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(CUDA_ARCH) -O3 -std=c++20 -Xcompiler $(HOST_WARN),-pthread /tmp/silqing_build/silqing_bench_sm86.o /tmp/silqing_build/silqing_avx512.o -lm -ldl -lpthread -o /tmp/silqing_build/silqing_bench_sm86

compile-shared: $(BUILD_DIR) compile-avx512
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(NVCC_FLAGS),-fPIC,-pthread -shared -DSILQING_SHARED_LIB -I. silqing_bench_sm86.cu /tmp/silqing_build/silqing_avx512.o -lm -ldl -lpthread -o /tmp/silqing_build/libsilqing.so 2> /tmp/silqing_build/ptxas_shared.log

audit-sass: compile-cuda compile-shared
	CUDA_VISIBLE_DEVICES="" $(CUOBJDUMP) --dump-sass /tmp/silqing_build/silqing_kernels_sm86.o > /tmp/silqing_build/silqing_kernels_sm86.sass
	CUDA_VISIBLE_DEVICES="" $(CUOBJDUMP) --dump-sass /tmp/silqing_build/silqing_bench_sm86.o > /tmp/silqing_build/silqing_bench_sm86.sass
	CUDA_VISIBLE_DEVICES="" $(CUOBJDUMP) --dump-sass /tmp/silqing_build/libsilqing.so > /tmp/silqing_build/silqing_shared_sm86.sass
	@cat /tmp/silqing_build/ptxas_kernels.log
	@cat /tmp/silqing_build/ptxas_bench.log
	@cat /tmp/silqing_build/ptxas_shared.log
	@if grep -E '([1-9][0-9]* bytes stack frame|[1-9][0-9]* bytes spill stores|[1-9][0-9]* bytes spill loads)' /tmp/silqing_build/ptxas_kernels.log /tmp/silqing_build/ptxas_bench.log /tmp/silqing_build/ptxas_shared.log; then \
		echo "ERROR: non-zero stack frame or register spill detected" >&2; \
		exit 1; \
	fi
	@if grep -E '\b(LDL|STL)(\.[A-Z0-9]+)?\b' /tmp/silqing_build/silqing_kernels_sm86.sass /tmp/silqing_build/silqing_bench_sm86.sass /tmp/silqing_build/silqing_shared_sm86.sass; then \
		echo "ERROR: local memory instruction LDL/STL detected in SASS" >&2; \
		exit 1; \
	fi
	@$(PYTHON) -I -B -c 'import re, sys; files = sys.argv[1:]; regs = [int(m.group(1)) for p in files for m in re.finditer(r"Used\s+(\d+)\s+registers", open(p, encoding="utf-8").read())]; bad = [r for r in regs if r > 48]; (print(f"PTXAS_REGS_CHECK_PASS count={len(regs)} max={max(regs)}") if regs and not bad else sys.exit(f"ERROR: registers > 48: {bad}"))' /tmp/silqing_build/ptxas_kernels.log /tmp/silqing_build/ptxas_bench.log /tmp/silqing_build/ptxas_shared.log
	@echo "ZERO_SPILL_SASS_AUDIT_PASS=1"

test-cpu: compile-cpu compile-avx512
	CUDA_VISIBLE_DEVICES="" /tmp/silqing_build/silqing_cpu_selftest
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -I -B tests/test_silqing_cpu.py

clean:
	rm -f /tmp/silqing_build/silqing_cpu_selftest \
	      /tmp/silqing_build/silqing_avx512_test \
	      /tmp/silqing_build/silqing_avx512.o \
	      /tmp/silqing_build/libsilqing_avx512.so \
	      /tmp/silqing_build/silqing_kernels_sm86.o \
	      /tmp/silqing_build/silqing_bench_sm86.o \
	      /tmp/silqing_build/silqing_bench_sm86 \
	      /tmp/silqing_build/libsilqing.so \
	      /tmp/silqing_build/ptxas_kernels.log \
	      /tmp/silqing_build/ptxas_bench.log \
	      /tmp/silqing_build/ptxas_shared.log \
	      /tmp/silqing_build/silqing_kernels_sm86.sass \
	      /tmp/silqing_build/silqing_bench_sm86.sass \
	      /tmp/silqing_build/silqing_shared_sm86.sass
	@rmdir /tmp/silqing_build 2>/dev/null || true
