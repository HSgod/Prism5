#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 HSgod & Prism5 Contributors
#
# Fetches and SHA-256 verifies pinned GPL-3.0/MIT PS5 GPU build dependencies
# from windystrife/ps5-vicefx (libps5vk prebuilt archives, Mesa util objects,
# and ps5-native-tool source) into a cached CI toolchain directory so Prism5
# git history stays completely lean.
#
# Environment overrides:
#   GPU_DEPS_DIR  - target cache directory (default: $PWD/.toolchain/gpu-deps)
#   VICEFX_COMMIT - pinned commit SHA (default: 6ef7e96c6f3733ac6304fe1ac84f8ce6361bd5a9)
#   CXX           - host C++20 compiler for ps5-native-tool (default: auto clang++-18/clang++/g++)

set -euo pipefail

VICEFX_COMMIT="${VICEFX_COMMIT:-6ef7e96c6f3733ac6304fe1ac84f8ce6361bd5a9}"
BASE_URL="https://raw.githubusercontent.com/windystrife/ps5-vicefx/${VICEFX_COMMIT}"
DEPS_DIR="${GPU_DEPS_DIR:-$PWD/.toolchain/gpu-deps}"
STAMP_FILE="${DEPS_DIR}/.stamp-${VICEFX_COMMIT}"

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

fetch_verified() {
    local rel_url="$1"
    local dst_path="$2"
    local want_sha="$3"

    mkdir -p "$(dirname "$dst_path")"
    if [ -f "$dst_path" ]; then
        local cur_sha
        cur_sha="$(sha256_file "$dst_path")"
        if [ "$cur_sha" = "$want_sha" ]; then
            return 0
        fi
        echo "[fetch_gpu_deps] Checksum mismatch on cached ${dst_path}; re-downloading..."
        rm -f "$dst_path"
    fi

    echo "[fetch_gpu_deps] Downloading ${rel_url}..."
    curl -fsSL --retry 4 --retry-delay 2 --connect-timeout 15 --max-time 180 \
        -o "${dst_path}.tmp" "${BASE_URL}/${rel_url}"
    local got_sha
    got_sha="$(sha256_file "${dst_path}.tmp")"
    if [ "$got_sha" != "$want_sha" ]; then
        rm -f "${dst_path}.tmp"
        echo "FAIL: SHA-256 mismatch for ${rel_url}: got ${got_sha}, expected ${want_sha}" >&2
        exit 1
    fi
    mv -f "${dst_path}.tmp" "$dst_path"
}

echo "[fetch_gpu_deps] Target=${DEPS_DIR} (ps5-vicefx@${VICEFX_COMMIT:0:12})"

# 1. GPL-3.0 libps5vk prebuilt PS5 archives (Copyright (C) 2026 Mihawk-99, Mesa-derived)
fetch_verified "driver/prebuilt/lib/libps5vk.ps5.a" \
    "${DEPS_DIR}/driver/lib/libps5vk.ps5.a" \
    "815ed4d8665aac9205b084dc5ea25b6cdb915c8a090214aa75068cd0f494cfd8"

fetch_verified "driver/prebuilt/lib/libvk_runtime.ps5.a" \
    "${DEPS_DIR}/driver/lib/libvk_runtime.ps5.a" \
    "68bd648801a4fbb60e1f5b640bf0c9be333a5c79314d3f48ba9161c19eddfb34"

fetch_verified "driver/prebuilt/lib/libpsbc_driver.ps5.a" \
    "${DEPS_DIR}/driver/lib/libpsbc_driver.ps5.a" \
    "1de6137bbcf49a477c759f047df5e699656252a07aa5b710d46c9b5012516b70"

fetch_verified "driver/prebuilt/lib/libpsbc_support.ps5.a" \
    "${DEPS_DIR}/driver/lib/libpsbc_support.ps5.a" \
    "d39392f4c3280945edfac4bf1ad68b8d10dfe9e97ca5458c9bbb838c470b8d11"

# 2. MIT Mesa utility objects
fetch_verified "driver/prebuilt/lib/mesa-util/u_thread.o" \
    "${DEPS_DIR}/driver/lib/mesa-util/u_thread.o" \
    "2da93a84ff112ca6f61ead69091f381311cd2ae7318976f1c7834d8f95f890ee"

fetch_verified "driver/prebuilt/lib/mesa-util/anon_file.o" \
    "${DEPS_DIR}/driver/lib/mesa-util/anon_file.o" \
    "6c2ed2fc70d01c0106a7aabfd39c2095c001ad50693ff01a6f212c676927977d"

fetch_verified "driver/prebuilt/lib/mesa-util/os_file.o" \
    "${DEPS_DIR}/driver/lib/mesa-util/os_file.o" \
    "52af726f87605c82663b1426372ec8378314e799008fd7d5a158dea4331c478d"

# 3. GPL-3.0 ps5-native-tool source (Copyright (C) 2026 BlackBearReloaded)
fetch_verified "native/tool/elf_object.cpp" \
    "${DEPS_DIR}/tool/elf_object.cpp" \
    "2fc0f25fb67e1dd1b1a7c91e78e7ae191a1d08f95b9ac4047c6a252606077ae9"

fetch_verified "native/tool/elf_object.hpp" \
    "${DEPS_DIR}/tool/elf_object.hpp" \
    "fc12dd8f98cfb282cad5b0a541338e49b8ccbb87006a89cc5fff05ea4fe3aacb"

fetch_verified "native/tool/hash.hpp" \
    "${DEPS_DIR}/tool/hash.hpp" \
    "f76621a0d649f0920debbe813cc562498aa478d5c503de73b66e7cf4db9d4e5d"

fetch_verified "native/tool/native_app_builder.cpp" \
    "${DEPS_DIR}/tool/native_app_builder.cpp" \
    "b975e8ad177f0f1e039f70ef4e055bf71040cb26a6469307af392be1693acb18"

fetch_verified "native/tool/sce_module_writer.cpp" \
    "${DEPS_DIR}/tool/sce_module_writer.cpp" \
    "dc140cf09badb7acfce1d88b9bbd1dba5bcc934e979344e3775d4508a161b864"

fetch_verified "native/tool/sce_module_writer.hpp" \
    "${DEPS_DIR}/tool/sce_module_writer.hpp" \
    "b80586c50b72b7ff4160c0944903390299f723ad7629b4ccb162275d1023761d"

fetch_verified "native/tool/self_container.cpp" \
    "${DEPS_DIR}/tool/self_container.cpp" \
    "a0f9fb36fac13dd07bea05044e5165c35de39cdc5ef4b386bcc6789a0a939e61"

fetch_verified "native/tool/self_container.hpp" \
    "${DEPS_DIR}/tool/self_container.hpp" \
    "c06a754fb6897b816154a598cdc7413dcbb2260baed54e00d8e854bbed9b7100"

# 4. Build ps5-native-tool host binary if missing
mkdir -p "${DEPS_DIR}/bin"
if [ ! -x "${DEPS_DIR}/bin/ps5-native-tool" ]; then
    HOST_CXX="${CXX:-}"
    if [ -z "${HOST_CXX}" ]; then
        for cand in clang++-18 clang++ g++; do
            if command -v "$cand" >/dev/null 2>&1; then
                HOST_CXX="$cand"
                break
            fi
        done
    fi
    if [ -z "${HOST_CXX}" ]; then
        echo "ERROR: C++20 compiler not found for building ps5-native-tool" >&2
        exit 1
    fi
    echo "[fetch_gpu_deps] Building ps5-native-tool with ${HOST_CXX}..."
    "${HOST_CXX}" -O2 -std=c++20 "${DEPS_DIR}"/tool/*.cpp -lz -o "${DEPS_DIR}/bin/ps5-native-tool"
fi

touch "${STAMP_FILE}"
echo "[fetch_gpu_deps] All GPU dependencies verified and ready in ${DEPS_DIR}"
