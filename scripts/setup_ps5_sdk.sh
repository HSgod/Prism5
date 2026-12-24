#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 HSgod & Prism5 Contributors
#
# Installs and prepares the PS5 payload cross-compilation toolchain in CI
# (GitHub Actions ubuntu-latest) without requiring local Mac compilation.
# Downloads the pinned ps5-payload-sdk release only after SHA-256
# verification, then rebuilds crt/ from the pinned SDK source revision
# (also SHA-256 verified) so the toolchain carries the SDK-confirmed FW 14.xx
# kernel offsets. The installed CRT revision is stamped in the SDK directory
# so cached/older installs are upgraded on the next run.
#
# Environment overrides:
#   PS5_SDK_VERSION      - ps5-payload-dev/sdk release tag (default: v0.50)
#   PS5_SDK_SHA256       - expected SHA-256 of ps5-payload-sdk.zip (default: v0.50)
#   PS5_SDK_CRT_REV      - pinned SDK commit rebuilt for crt/ (default: dfcd88c5...)
#   PS5_SDK_CRT_SHA256   - expected SHA-256 of the SDK source archive for crt/
#   PS5_PAYLOAD_SDK      - installation directory (default: $PWD/.toolchain/ps5-payload-sdk)
#   LLVM_CONFIG          - path/name of llvm-config (default: auto-detected llvm-config-18..22)

set -euo pipefail

PS5_SDK_VERSION="${PS5_SDK_VERSION:-v0.50}"
PS5_SDK_SHA256="${PS5_SDK_SHA256:-2993a69e52fea04a32bf1753318fc60b3f918ab635bdf946870e7d1849557bb2}"
PS5_SDK_CRT_REV="${PS5_SDK_CRT_REV:-dfcd88c5b30c6afd60a8ee771e46fef23e6a6aa0}"
PS5_SDK_CRT_SHA256="${PS5_SDK_CRT_SHA256:-f7c0c8f221c4634355576b4e12d83bda072df0f0614e77147828bc43c6cb1955}"
SDK_DIR="${PS5_PAYLOAD_SDK:-$PWD/.toolchain/ps5-payload-sdk}"
SDK_URL="https://github.com/ps5-payload-dev/sdk/releases/download/${PS5_SDK_VERSION}/ps5-payload-sdk.zip"
SDK_CRT_URL="https://github.com/ps5-payload-dev/sdk/archive/${PS5_SDK_CRT_REV}.tar.gz"
CRT_STAMP_FILE="${SDK_DIR}/.prism5-crt-rev"
CRT_ARTIFACTS=(crt1.o crti.o crtn.o crtbegin.o crtend.o crtbeginS.o crtendS.o)

if [ -n "${LLVM_CONFIG:-}" ]; then
    RESOLVED_LLVM_CONFIG="$(command -v "${LLVM_CONFIG}" 2>/dev/null || true)"
    if [ -n "${RESOLVED_LLVM_CONFIG}" ] && [ -x "${RESOLVED_LLVM_CONFIG}" ]; then
        export LLVM_CONFIG="${RESOLVED_LLVM_CONFIG}"
    else
        echo "[setup_ps5_sdk] Requested LLVM_CONFIG=${LLVM_CONFIG} not found; auto-detecting..."
        unset LLVM_CONFIG
    fi
fi

if [ -z "${LLVM_CONFIG:-}" ]; then
    for cand in \
        /usr/lib/llvm-18/bin/llvm-config llvm-config-18 \
        /usr/lib/llvm-19/bin/llvm-config llvm-config-19 \
        /usr/lib/llvm-20/bin/llvm-config llvm-config-20 \
        /usr/lib/llvm-21/bin/llvm-config llvm-config-21 \
        /usr/lib/llvm-22/bin/llvm-config llvm-config-22 \
        llvm-config; do
        RESOLVED_CAND="$(command -v "$cand" 2>/dev/null || true)"
        if [ -n "${RESOLVED_CAND}" ] && [ -x "${RESOLVED_CAND}" ]; then
            export LLVM_CONFIG="${RESOLVED_CAND}"
            break
        fi
    done
fi

if [ -z "${LLVM_CONFIG:-}" ]; then
    echo "ERROR: llvm-config not found on PATH (install llvm-18 clang-18 lld-18)." >&2
    exit 1
fi

LLVM_BINDIR="$("$LLVM_CONFIG" --bindir)"
export PATH="${LLVM_BINDIR}:${PATH}"

echo "[setup_ps5_sdk] Using LLVM_CONFIG=${LLVM_CONFIG} (bindir=${LLVM_BINDIR})"
echo "[setup_ps5_sdk] Target SDK_DIR=${SDK_DIR} (version=${PS5_SDK_VERSION}, crt=${PS5_SDK_CRT_REV})"

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        echo "ERROR: sha256sum or shasum is required for archive verification." >&2
        exit 1
    fi
}

verify_archive() {
    local path="$1"
    local want="$2"
    local label="$3"
    local got

    got="$(sha256_file "$path" | tr 'A-F' 'a-f')"
    want="$(printf '%s' "$want" | tr 'A-F' 'a-f')"
    if [ "$got" != "$want" ]; then
        echo "ERROR: SHA-256 mismatch for ${label}: got ${got}, expected ${want}" >&2
        exit 1
    fi
    echo "[setup_ps5_sdk] Verified SHA-256 for ${label}"
}

crt_cache_ok() {
    local f
    if [ ! -f "${CRT_STAMP_FILE}" ]; then
        return 1
    fi
    if [ "$(tr -d '\r\n' < "${CRT_STAMP_FILE}")" != "${PS5_SDK_CRT_REV}" ]; then
        return 1
    fi
    for f in "${CRT_ARTIFACTS[@]}"; do
        if [ ! -f "${SDK_DIR}/target/lib/${f}" ]; then
            return 1
        fi
    done
    return 0
}

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if [ ! -f "${SDK_DIR}/bin/prospero-clang" ]; then
    mkdir -p "$(dirname "${SDK_DIR}")"

    echo "[setup_ps5_sdk] Downloading ${SDK_URL}..."
    curl -fsSL --retry 3 --retry-delay 2 \
        -o "${TMP_DIR}/ps5-payload-sdk.zip" "${SDK_URL}"
    verify_archive "${TMP_DIR}/ps5-payload-sdk.zip" "${PS5_SDK_SHA256}" \
        "ps5-payload-sdk.zip (${PS5_SDK_VERSION})"

    echo "[setup_ps5_sdk] Extracting SDK..."
    unzip -q "${TMP_DIR}/ps5-payload-sdk.zip" -d "${TMP_DIR}/unpacked"

    FOUND_CLANG="$(find "${TMP_DIR}/unpacked" -maxdepth 4 -type f -name 'prospero-clang' | head -n 1 || true)"
    if [ -n "${FOUND_CLANG}" ]; then
        FOUND_ROOT="$(dirname "$(dirname "${FOUND_CLANG}")")"
        rm -rf "${SDK_DIR}"
        mv "${FOUND_ROOT}" "${SDK_DIR}"
    else
        echo "ERROR: prospero-clang not found in ps5-payload-sdk.zip:" >&2
        find "${TMP_DIR}/unpacked" -maxdepth 3 >&2
        exit 1
    fi
else
    echo "[setup_ps5_sdk] Found cached ps5-payload-sdk at ${SDK_DIR}"
fi

chmod +x "${SDK_DIR}"/bin/* 2>/dev/null || true

if crt_cache_ok; then
    echo "[setup_ps5_sdk] Found cached CRT ${PS5_SDK_CRT_REV} in ${SDK_DIR}"
else
    echo "[setup_ps5_sdk] Rebuilding CRT from pinned SDK revision ${PS5_SDK_CRT_REV}..."
    echo "[setup_ps5_sdk] Downloading ${SDK_CRT_URL}..."
    curl -fsSL --retry 3 --retry-delay 2 \
        -o "${TMP_DIR}/sdk-crt.tar.gz" "${SDK_CRT_URL}"
    verify_archive "${TMP_DIR}/sdk-crt.tar.gz" "${PS5_SDK_CRT_SHA256}" \
        "sdk-crt.tar.gz (${PS5_SDK_CRT_REV})"

    mkdir -p "${TMP_DIR}/crt-src"
    tar -xzf "${TMP_DIR}/sdk-crt.tar.gz" -C "${TMP_DIR}/crt-src" \
        "sdk-${PS5_SDK_CRT_REV}/Makefile.inc" \
        "sdk-${PS5_SDK_CRT_REV}/crt"
    CRT_DIR="${TMP_DIR}/crt-src/sdk-${PS5_SDK_CRT_REV}/crt"
    if [ ! -f "${CRT_DIR}/Makefile" ]; then
        echo "ERROR: pinned CRT Makefile missing after extraction (${CRT_DIR})." >&2
        exit 1
    fi

    make -C "${CRT_DIR}" LLVM_CONFIG="${LLVM_CONFIG}"
    make -C "${CRT_DIR}" install DESTDIR="${SDK_DIR}" LLVM_CONFIG="${LLVM_CONFIG}"

    for f in "${CRT_ARTIFACTS[@]}"; do
        if [ ! -f "${SDK_DIR}/target/lib/${f}" ]; then
            echo "ERROR: CRT install did not produce ${SDK_DIR}/target/lib/${f}" >&2
            exit 1
        fi
    done
    printf '%s\n' "${PS5_SDK_CRT_REV}" > "${CRT_STAMP_FILE}.tmp"
    mv -f "${CRT_STAMP_FILE}.tmp" "${CRT_STAMP_FILE}"
    echo "[setup_ps5_sdk] Installed CRT ${PS5_SDK_CRT_REV} into ${SDK_DIR}/target/lib"
fi

# Generate minimal link stubs for libSceAgc and libSceAgcDriver if not present
# in the SDK (matches ps5-vicefx/toolchain/setup.sh; link-time symbol stubs only).
generate_stub() {
    local libname="$1"
    shift
    local out_so="${SDK_DIR}/target/lib/${libname}.so"
    if [ -f "$out_so" ]; then
        return 0
    fi
    local tmp_stub
    tmp_stub="$(mktemp -d)"
    local src="${tmp_stub}/${libname}.c"
    local obj="${tmp_stub}/${libname}.o"
    : > "$src"
    for sym in "$@"; do
        printf '__attribute__((visibility("default"))) void %s(void) {}\n' "$sym" >> "$src"
    done
    "${LLVM_BINDIR}/clang" --target=x86_64-sie-ps5 -fPIC -fvisibility=default \
        -fno-visibility-from-dllstorageclass -c -o "$obj" "$src"
    "${LLVM_BINDIR}/ld.lld" -m elf_x86_64 --shared -soname="${libname}.sprx" \
        --hash-style=both -o "$out_so" "$obj"
    rm -rf "$tmp_stub"
    echo "[setup_ps5_sdk] Generated link stub ${out_so}"
}

if [ -d "${SDK_DIR}/target/lib" ]; then
    generate_stub libSceAgc \
        sceAgcCbNop sceAgcCbReleaseMem sceAgcCbSetShRegisterRangeDirect \
        sceAgcCreateShader sceAgcDcbDrawIndex sceAgcDcbDrawIndexAuto \
        sceAgcDcbSetCxRegistersIndirect sceAgcDcbSetFlip \
        sceAgcDcbSetIndexBuffer sceAgcDcbSetIndexCount sceAgcDcbSetIndexSize \
        sceAgcDcbSetNumInstances sceAgcDcbSetShRegistersIndirect \
        sceAgcDcbSetUcRegistersIndirect sceAgcGetRegisterDefaults \
        sceAgcInit sceAgcLinkShaders sceAgcSuspendPoint

    generate_stub libSceAgcDriver \
        sceAgcDriverGetWaitRenderingPacketSizeInDwords \
        sceAgcDriverSubmitDcb \
        sceAgcDriverWaitUntilSafeForRendering
fi

echo "[setup_ps5_sdk] Verifying prospero-clang..."
"${SDK_DIR}/bin/prospero-clang" --version | head -n 2
echo "[setup_ps5_sdk] Ready: PS5_PAYLOAD_SDK=${SDK_DIR} (version=${PS5_SDK_VERSION}, crt=${PS5_SDK_CRT_REV})"
