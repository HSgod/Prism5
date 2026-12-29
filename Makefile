# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 HSgod & Prism5 Contributors
#
# Prism5 build system.
# Heavy PS5 cross-compilation (`make ps5`) is designed to run in GitHub Actions
# (`ubuntu-latest`) with ps5-payload-sdk + LLVM 18; local Mac/Linux machines only
# need lightweight `make test` and `make host`.

SHELL := /usr/bin/env bash

CC      ?= cc
CXX     ?= c++
PYTHON3 ?= python3

BUILD_DIR := build
DIST_DIR  := dist
TEST_BIN  := tests/bin

PREFIX_MAP := -ffile-prefix-map=$(abspath $(CURDIR))=. -ffile-prefix-map=$(HOME)=~

GIT_SHA ?= $(shell git rev-parse --short=7 HEAD 2>/dev/null || printf '%s' "$${GITHUB_SHA:0:7}")
ifeq ($(strip $(GIT_SHA)),)
GIT_SHA := dev
endif
GIT_SHA_DEFINE := -DOPTI_BUILD_GIT_SHA=\"$(GIT_SHA)\"

COMMON_INC := -Iinclude -Isrc -Isrc/core -Isrc/gpu -Isrc/adapters -Isrc/loader -Isrc/webui -Isrc/module -Ithird_party -Ithird_party/ps5vk -Iprofiles -I$(BUILD_DIR)
WARN_FLAGS := -Wall -Wextra -Werror -Wno-unused-parameter

HOST_CFLAGS  := -std=gnu11 -O2 -g $(WARN_FLAGS) $(COMMON_INC) $(PREFIX_MAP) $(GIT_SHA_DEFINE) -D_POSIX_C_SOURCE=200809L
HOST_LDFLAGS := -lpthread -lm

# AddressSanitizer + UBSan flags for host unit tests
SAN_FLAGS ?= -fsanitize=address,undefined -fno-omit-frame-pointer
TEST_CFLAGS := -std=gnu11 -O1 -g $(WARN_FLAGS) $(SAN_FLAGS) $(COMMON_INC) $(GIT_SHA_DEFINE) -D_POSIX_C_SOURCE=200809L
TEST_LDFLAGS := $(SAN_FLAGS) -lpthread -lm

# PS5 cross-compilation settings (executed in GitHub Actions ubuntu-latest)
PS5_PAYLOAD_SDK ?= $(CURDIR)/.toolchain/ps5-payload-sdk
GPU_DEPS_DIR    ?= $(CURDIR)/.toolchain/gpu-deps
PS5_CC          := $(PS5_PAYLOAD_SDK)/bin/prospero-clang
PS5_CFLAGS      := -std=gnu11 -O2 $(WARN_FLAGS) -Wno-unreachable-code-generic-assoc $(COMMON_INC) $(PREFIX_MAP) $(GIT_SHA_DEFINE) -D_POSIX_C_SOURCE=200809L
PS5_LIBS        ?= -lSceSystemService -lSceUserService -lSceVideoOut -lSceNotification -lpthread

# Discovered source modules (populated dynamically as modules are integrated)
CORE_SRCS    := $(sort $(wildcard src/core/*.c))
GPU_SRCS     := $(sort $(wildcard src/gpu/*.c) $(wildcard third_party/ps5-fgng/gpu/*.c))
ADAPTER_SRCS := $(sort $(wildcard src/adapters/*.c))
WEBUI_SRCS   := $(sort $(wildcard src/webui/*.c))
LOADER_SRCS     := $(sort $(wildcard src/loader/*.c))
LOADER_LIB_SRCS := $(filter-out src/loader/main.c,$(LOADER_SRCS))
MODULE_SRCS     := $(sort $(wildcard src/module/*.c))
ALL_SRCS        := $(CORE_SRCS) $(GPU_SRCS) $(ADAPTER_SRCS) $(WEBUI_SRCS) $(LOADER_SRCS)
LIB_SRCS        := $(CORE_SRCS) $(GPU_SRCS) $(ADAPTER_SRCS) $(WEBUI_SRCS) $(MODULE_SRCS) $(LOADER_LIB_SRCS)

SHADER_SRCS  := $(sort $(wildcard src/gpu/*.comp src/gpu/shaders/*.comp third_party/shaders/*.comp))
SHADER_HDR   := $(BUILD_DIR)/shaders_spv.h
MOD_ELF_OUT  := $(BUILD_DIR)/prism5_module.elf
MOD_BLOB_S   := $(BUILD_DIR)/prism5_module_blob.S

ELF_OUT      := $(DIST_DIR)/prism5.elf
HOST_OUT     := $(BUILD_DIR)/prism5-host

.PHONY: all help embed check-embed shaders gpu-deps ps5-module check-headers test host ps5 clean

all: help

help:
	@echo "Prism5 targets:"
	@echo "  make test         - Run all host unit tests with -Wall -Wextra -Werror + ASan/UBSan"
	@echo "  make host         - Build host daemon binary ($(HOST_OUT))"
	@echo "  make embed        - Regenerate embedded Web UI & profile headers"
	@echo "  make check-embed  - Verify embedded headers match web/ and profiles/"
	@echo "  make shaders      - Compile & validate GLSL compute shaders to SPIR-V"
	@echo "  make ps5          - Cross-compile standalone $(ELF_OUT) (run in CI / Linux)"
	@echo "  make clean        - Remove build/, dist/, tests/bin/"

embed:
	$(PYTHON3) scripts/embed_compat.py
	@if [ -f web/embed.py ]; then \
		$(PYTHON3) web/embed.py; \
	fi
	@if [ -d profiles ] && ls profiles/*.ini >/dev/null 2>&1; then \
		$(PYTHON3) scripts/embed_profiles.py; \
	fi

check-embed:
	$(PYTHON3) scripts/embed_compat.py --check
	@if [ -f web/embed.py ] && [ -f src/webui/webui_assets.h ]; then \
		$(PYTHON3) web/embed.py --check; \
	fi
	@if [ -d profiles ] && [ -f profiles/profiles_embedded.h ]; then \
		$(PYTHON3) scripts/embed_profiles.py --check; \
	fi

shaders:
	@if [ -n "$(SHADER_SRCS)" ]; then \
		bash scripts/build_shaders.sh "$(BUILD_DIR)/shaders" "$(SHADER_HDR)"; \
	else \
		echo "[make shaders] No .comp shader sources found; skipping."; \
	fi

gpu-deps:
	@GPU_DEPS_DIR="$(GPU_DEPS_DIR)" bash scripts/fetch_gpu_deps.sh

ps5-module: shaders
	@PS5_PAYLOAD_SDK="$(PS5_PAYLOAD_SDK)" GPU_DEPS_DIR="$(GPU_DEPS_DIR)" GIT_SHA="$(GIT_SHA)" bash scripts/build_module.sh

check-headers:
	@mkdir -p $(BUILD_DIR)
	@echo "[check-headers] Verifying include/*.h under strict C11 and C++17..."
	@printf '#include "opti_config.h"\n#include "opti_adapter.h"\n#include "opti_backend.h"\n#include "opti_profile.h"\n#include "opti_ipc.h"\nint opti_hdr_ok(void){return 0;}\n' > $(BUILD_DIR)/hdr_check.c
	@$(CC) -std=c11 -Wall -Wextra -Werror -pedantic -Iinclude -fsyntax-only $(BUILD_DIR)/hdr_check.c
	@cp $(BUILD_DIR)/hdr_check.c $(BUILD_DIR)/hdr_check.cpp
	@$(CXX) -std=c++17 -Wall -Wextra -Werror -Iinclude -fsyntax-only $(BUILD_DIR)/hdr_check.cpp
	@rm -f $(BUILD_DIR)/hdr_check.c $(BUILD_DIR)/hdr_check.cpp
	@echo "[check-headers] PASS"

test: check-headers
	@if command -v node >/dev/null 2>&1; then node tests/webui/test_requests.js; else echo "[skip] Web UI request ordering (node unavailable)"; fi
	@mkdir -p $(TEST_BIN) $(BUILD_DIR)
	@set -euo pipefail; \
	ran=0; \
	if [ -f tests/host/test_contracts.c ]; then \
		echo "[test] Building & running tests/host/test_contracts.c"; \
		$(CC) $(TEST_CFLAGS) -o $(TEST_BIN)/test_contracts tests/host/test_contracts.c $(TEST_LDFLAGS); \
		$(TEST_BIN)/test_contracts; \
		ran=$$((ran + 1)); \
	fi; \
	if [ -f tests/host/test_pm4_walker.c ] && [ -n "$(GPU_SRCS)" ]; then \
		echo "[test] Building & running tests/host/test_pm4_walker.c"; \
		$(CC) $(TEST_CFLAGS) -o $(TEST_BIN)/test_pm4_walker tests/host/test_pm4_walker.c $(CORE_SRCS) $(GPU_SRCS) $(TEST_LDFLAGS); \
		$(TEST_BIN)/test_pm4_walker; \
		ran=$$((ran + 1)); \
	fi; \
	if [ -f tests/host/test_core_stability.c ] && [ -n "$(CORE_SRCS)" ]; then \
		echo "[test] Building & running tests/host/test_core_stability.c"; \
		$(CC) $(TEST_CFLAGS) -o $(TEST_BIN)/test_core_stability tests/host/test_core_stability.c $(CORE_SRCS) $(TEST_LDFLAGS); \
		$(TEST_BIN)/test_core_stability; \
		ran=$$((ran + 1)); \
	fi; \
	if [ -f tests/host/test_integration.c ] && [ -n "$(LIB_SRCS)" ]; then \
		echo "[test] Building & running tests/host/test_integration.c"; \
		$(CC) $(TEST_CFLAGS) -o $(TEST_BIN)/test_integration tests/host/test_integration.c $(LIB_SRCS) $(TEST_LDFLAGS); \
		$(TEST_BIN)/test_integration; \
		ran=$$((ran + 1)); \
	fi; \
	if [ -f tests/host/test_module_bootstrap.c ] && [ -n "$(MODULE_SRCS)" ]; then \
		echo "[test] Building & running tests/host/test_module_bootstrap.c"; \
		$(CC) $(TEST_CFLAGS) -o $(TEST_BIN)/test_module_bootstrap tests/host/test_module_bootstrap.c $(CORE_SRCS) $(GPU_SRCS) $(ADAPTER_SRCS) $(MODULE_SRCS) $(TEST_LDFLAGS); \
		$(TEST_BIN)/test_module_bootstrap; \
		ran=$$((ran + 1)); \
	fi; \
	if [ -f tests/host/test_hfw03_budget.c ]; then \
		echo "[test] Building & running tests/host/test_hfw03_budget.c"; \
		$(CC) $(TEST_CFLAGS) -o $(TEST_BIN)/test_hfw03_budget tests/host/test_hfw03_budget.c src/loader/hfw03_budget.c src/core/config_store.c $(TEST_LDFLAGS); \
		$(TEST_BIN)/test_hfw03_budget; \
		ran=$$((ran + 1)); \
	fi; \
	if [ -f tests/host/test_gy04_policy.c ]; then \
		echo "[test] Building & running tests/host/test_gy04_policy.c"; \
		$(CC) $(TEST_CFLAGS) -o $(TEST_BIN)/test_gy04_policy tests/host/test_gy04_policy.c src/loader/gy04_policy.c $(TEST_LDFLAGS); \
		$(TEST_BIN)/test_gy04_policy; \
		ran=$$((ran + 1)); \
	fi; \
	if [ -f tests/host/test_gy_pacer.c ] && [ -n "$(LIB_SRCS)" ]; then \
		echo "[test] Building & running tests/host/test_gy_pacer.c"; \
		$(CC) $(TEST_CFLAGS) -o $(TEST_BIN)/test_gy_pacer tests/host/test_gy_pacer.c $(LIB_SRCS) $(TEST_LDFLAGS); \
		$(TEST_BIN)/test_gy_pacer; \
		ran=$$((ran + 1)); \
	fi; \
	if [ -f tests/host/test_hfw10_queue.c ]; then \
		echo "[test] Building & running tests/host/test_hfw10_queue.c"; \
		$(CC) $(TEST_CFLAGS) -o $(TEST_BIN)/test_hfw10_queue tests/host/test_hfw10_queue.c $(TEST_LDFLAGS); \
		$(TEST_BIN)/test_hfw10_queue; \
		ran=$$((ran + 1)); \
	fi; \
	if [ -f tests/host/test_lsfg4.c ] && [ -n "$(GPU_SRCS)" ]; then \
		echo "[test] Building & running tests/host/test_lsfg4.c"; \
		$(CC) $(TEST_CFLAGS) -o $(TEST_BIN)/test_lsfg4 tests/host/test_lsfg4.c \
			src/core/sha256.c src/gpu/fg_lsfg4.c \
			third_party/ps5-fgng/gpu/ng_gpu_words.c third_party/ps5-fgng/gpu/ng_graph.c \
			$(TEST_LDFLAGS); \
		$(TEST_BIN)/test_lsfg4; \
		ran=$$((ran + 1)); \
	fi; \
	if [ -f tests/host/test_custom_ml_v2.c ] && [ -n "$(GPU_SRCS)" ]; then \
		echo "[test] Building & running tests/host/test_custom_ml_v2.c"; \
		$(CC) $(TEST_CFLAGS) -o $(TEST_BIN)/test_custom_ml_v2 tests/host/test_custom_ml_v2.c $(CORE_SRCS) $(GPU_SRCS) $(TEST_LDFLAGS); \
		$(TEST_BIN)/test_custom_ml_v2; \
		ran=$$((ran + 1)); \
	fi; \
	for t in $$(find tests/adapters -maxdepth 1 -name 'test_*.c' 2>/dev/null | LC_ALL=C sort); do \
		name=$$(basename "$$t" .c); \
		echo "[test] Building & running $$t"; \
		$(CC) $(TEST_CFLAGS) -o "$(TEST_BIN)/$$name" "$$t" $(ADAPTER_SRCS) $(TEST_LDFLAGS); \
		"$(TEST_BIN)/$$name"; \
		ran=$$((ran + 1)); \
	done; \
	for t in $$(find tests/webui -maxdepth 1 -name 'test_*.c' 2>/dev/null | LC_ALL=C sort); do \
		name=$$(basename "$$t" .c); \
		echo "[test] Building & running $$t"; \
		$(CC) $(TEST_CFLAGS) -o "$(TEST_BIN)/$$name" "$$t" $(WEBUI_SRCS) $(ADAPTER_SRCS) $(TEST_LDFLAGS); \
		"$(TEST_BIN)/$$name"; \
		ran=$$((ran + 1)); \
	done; \
	echo "[test] Completed $$ran test suite(s) cleanly."

host:
	@if [ ! -f src/loader/main.c ]; then \
		echo "[make host] src/loader/main.c not present yet; skipping host daemon binary."; \
	else \
		mkdir -p $(BUILD_DIR); \
		echo "[host] Building $(HOST_OUT)..."; \
		$(CC) $(HOST_CFLAGS) -o $(HOST_OUT) $(ALL_SRCS) $(HOST_LDFLAGS); \
		echo "[host] Built $(HOST_OUT)"; \
	fi

ps5: embed
	@test -x "$(PS5_CC)" || { echo "ERROR: prospero-clang not found at $(PS5_CC). Run scripts/setup_ps5_sdk.sh in CI." >&2; exit 1; }
	@test -f src/loader/main.c || { echo "ERROR: src/loader/main.c not found." >&2; exit 1; }
	# With an embedded module, only its worker executes shaders on PS5.
	@mkdir -p $(BUILD_DIR) $(DIST_DIR)/profiles
	@set -euo pipefail; \
	SHADER_DEFINE=""; \
	MOD_DEFINE=""; \
	MOD_EXTRA=""; \
	CHECK_FLAGS=""; \
	if [ -n "$(SHADER_SRCS)" ] && command -v glslangValidator >/dev/null 2>&1; then \
		bash scripts/build_shaders.sh "$(BUILD_DIR)/shaders" "$(SHADER_HDR)"; \
		if [ -f "$(SHADER_HDR)" ]; then SHADER_DEFINE="-DOPTI_HAVE_SHADERS_SPV=1"; fi; \
	fi; \
	if [ -f src/module/module_main.c ] && [ -f "$(GPU_DEPS_DIR)/driver/lib/libps5vk.ps5.a" ]; then \
		PS5_PAYLOAD_SDK="$(PS5_PAYLOAD_SDK)" GPU_DEPS_DIR="$(GPU_DEPS_DIR)" GIT_SHA="$(GIT_SHA)" bash scripts/build_module.sh; \
		SHADER_DEFINE=""; \
		MOD_DEFINE="-DOPTI_HAVE_EMBEDDED_MODULE=1"; \
		MOD_EXTRA="$(MOD_BLOB_S)"; \
		CHECK_FLAGS="--require-gpu-module"; \
	fi; \
	echo "[ps5] Cross-compiling $(ELF_OUT) with $(PS5_CC)..."; \
	"$(PS5_CC)" $(PS5_CFLAGS) $$SHADER_DEFINE $$MOD_DEFINE -o "$(ELF_OUT)" $(ALL_SRCS) $$MOD_EXTRA $(PS5_LIBS); \
	STRIP_BIN="$$(command -v llvm-strip || command -v llvm-strip-18 || command -v strip || true)"; \
	if [ -n "$$STRIP_BIN" ]; then \
		echo "[ps5] Stripping symbol tables from $(ELF_OUT) with $$STRIP_BIN..."; \
		"$$STRIP_BIN" --strip-all "$(ELF_OUT)"; \
	fi; \
	bash scripts/check_elf.sh "$(ELF_OUT)" $$CHECK_FLAGS
	@if ls profiles/*.ini >/dev/null 2>&1; then cp profiles/*.ini "$(DIST_DIR)/profiles/"; fi
	@(cd "$(DIST_DIR)" && \
		if command -v sha256sum >/dev/null 2>&1; then \
			sha256sum prism5.elf profiles/*.ini > SHA256SUMS.txt; \
		else \
			shasum -a 256 prism5.elf profiles/*.ini > SHA256SUMS.txt; \
		fi)
	@echo "[ps5] Checksums written to $(DIST_DIR)/SHA256SUMS.txt:"
	@cat "$(DIST_DIR)/SHA256SUMS.txt"

clean:
	rm -rf $(BUILD_DIR) $(DIST_DIR) $(TEST_BIN)
