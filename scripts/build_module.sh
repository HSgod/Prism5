#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 HSgod & Prism5 Contributors
#
# Cross-compiles the real in-process PS5 GPU module (build/prism5_module.elf)
# linked against GPL-3.0 libps5vk.ps5.a + Mesa util + ps5-payload-sdk C/C++
# runtime, converts it to a PS5 SCE dynamic module via ps5-native-tool, and
# generates build/prism5_module_blob.S so prism5.elf ships as a single
# standalone binary.
#
# Intended to run in GitHub Actions (ubuntu-latest with clang-18, lld-18,
# llvm-18, libvulkan-dev, ps5-payload-sdk, and scripts/fetch_gpu_deps.sh).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SDK="${PS5_PAYLOAD_SDK:-$ROOT/.toolchain/ps5-payload-sdk}"
DEPS="${GPU_DEPS_DIR:-$ROOT/.toolchain/gpu-deps}"
OUT_DIR="${ROOT}/build/module"
OUT_ELF="${ROOT}/build/prism5_module.elf"
OUT_P5MZ="${ROOT}/build/prism5_module.p5mz"
OUT_BLOB_S="${ROOT}/build/prism5_module_blob.S"

if [ ! -d "$SDK/target/lib" ]; then
    echo "ERROR: ps5-payload-sdk not found at $SDK (run scripts/setup_ps5_sdk.sh)" >&2
    exit 1
fi
if [ ! -f "$DEPS/driver/lib/libps5vk.ps5.a" ] || [ ! -x "$DEPS/bin/ps5-native-tool" ]; then
    echo "ERROR: GPU deps not found at $DEPS (run scripts/fetch_gpu_deps.sh)" >&2
    exit 1
fi

if [ -n "${LLVM_CONFIG:-}" ]; then
    LLVM_BINDIR="$("$LLVM_CONFIG" --bindir)"
elif command -v llvm-config-18 >/dev/null 2>&1; then
    LLVM_BINDIR="$(llvm-config-18 --bindir)"
else
    LLVM_BINDIR="$(dirname "$(command -v clang-18 || command -v clang)")"
fi

CLANG="${LLVM_BINDIR}/clang"
LLD="${LLVM_BINDIR}/ld.lld"
AR="${LLVM_BINDIR}/llvm-ar"
OBJCOPY="${LLVM_BINDIR}/llvm-objcopy"
NM="${LLVM_BINDIR}/llvm-nm"
READELF="${LLVM_BINDIR}/llvm-readelf"
TOOL="${DEPS}/bin/ps5-native-tool"

VULKAN_INC="${VULKAN_INC:-/usr/include}"
if [ ! -f "${VULKAN_INC}/vulkan/vulkan.h" ]; then
    echo "ERROR: Khronos vulkan/vulkan.h not found under ${VULKAN_INC} (install libvulkan-dev)" >&2
    exit 1
fi

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR/obj" "$OUT_DIR/driver" "$OUT_DIR/stubs"

# 1. Stage SDK stubs + ensure complete libSceAgc / libSceAgcDriver link stubs
cp "$SDK"/target/lib/*.so "$OUT_DIR/stubs/"
ensure_stub_symbols() {
    local libname="$1"
    shift
    local so="${OUT_DIR}/stubs/${libname}.so"
    local missing=0
    if [ ! -f "$so" ]; then
        missing=1
    else
        local exports_file="${OUT_DIR}/stubs/${libname}.exports.txt"
        ("$NM" -D --defined-only "$so" 2>/dev/null || true) | awk 'NF >= 3 {print $3}' | sort -u > "$exports_file"
        for sym in "$@"; do
            if ! grep -qxF "$sym" "$exports_file"; then
                missing=1
                break
            fi
        done
        rm -f "$exports_file"
    fi
    if [ "$missing" = 1 ]; then
        echo "[build_module] Generating complete ${libname}.so link stub..."
        local src="$OUT_DIR/stubs/${libname}_stub.c"
        local obj="$OUT_DIR/stubs/${libname}_stub.o"
        local soname="${libname}.sprx"
        if [ -f "$so" ] && [ -x "$READELF" ]; then
            local orig_so
            orig_so="$("$READELF" -d "$so" 2>/dev/null | sed -n 's/.*Library soname: \[\([^]]*\)\].*/\1/p' | head -n 1 || true)"
            if [ -n "$orig_so" ]; then
                soname="$orig_so"
            fi
        fi
        : > "$src"
        # Preserve any existing SDK exports plus all required libps5vk/Stage-3 imports
        if [ -f "$so" ]; then
            "$NM" -D --defined-only "$so" 2>/dev/null | awk 'NF>=3 && $3 ~ /^[A-Za-z_][A-Za-z0-9_]*$/ {print $3}' \
                | sort -u | while IFS= read -r existing; do
                    printf '__attribute__((visibility("default"))) void %s(void) {}\n' "$existing" >> "$src"
                done
        fi
        for sym in "$@"; do
            if ! grep -qF "void ${sym}(void)" "$src"; then
                printf '__attribute__((visibility("default"))) void %s(void) {}\n' "$sym" >> "$src"
            fi
        done
        "$CLANG" --target=x86_64-sie-ps5 -fPIC -fvisibility=default \
            -fno-visibility-from-dllstorageclass -c -o "$obj" "$src"
        "$LLD" -m elf_x86_64 --shared -soname="$soname" \
            --hash-style=both -o "$so" "$obj"
        rm -f "$src" "$obj"
    fi
}

ensure_stub_symbols libSceAgc \
    sceAgcCbNop sceAgcCbReleaseMem sceAgcCbSetShRegisterRangeDirect \
    sceAgcCreateShader sceAgcDcbDrawIndex sceAgcDcbDrawIndexAuto \
    sceAgcDcbSetCxRegistersIndirect sceAgcDcbSetFlip \
    sceAgcDcbSetIndexBuffer sceAgcDcbSetIndexCount sceAgcDcbSetIndexSize \
    sceAgcDcbSetNumInstances sceAgcDcbSetShRegistersIndirect \
    sceAgcDcbSetUcRegistersIndirect sceAgcGetRegisterDefaults \
    sceAgcInit sceAgcLinkShaders sceAgcSuspendPoint

ensure_stub_symbols libSceAgcDriver \
    sceAgcDriverGetWaitRenderingPacketSizeInDwords \
    sceAgcDriverSubmitDcb \
    sceAgcDriverWaitUntilSafeForRendering

ensure_stub_symbols libSceVideoOut \
    sceVideoOutSubmitFlip \
    sceVideoOutGetFlipStatus \
    sceVideoOutWaitVblank \
    sceVideoOutSetFlipRate \
    sceVideoOutSetBufferAttribute2 \
    sceVideoOutRegisterBuffers2 \
    sceVideoOutUnregisterBuffers \
    sceVideoOutIsFlipPending \
    sceVideoOutGetResolutionStatus

ensure_stub_symbols libkernel \
    sceKernelGetTscFrequency

ensure_stub_symbols libSceLibcInternal \
    malloc free calloc realloc posix_memalign

# 2. Collect module C sources (src/module/, src/gpu/, src/core/, src/adapters/, vendored graph runner)
MOD_SRCS=()
for dir in src/module src/gpu src/core src/adapters third_party/ps5-fgng/gpu; do
    if [ -d "$dir" ]; then
        while IFS= read -r f; do
            [ -n "$f" ] && MOD_SRCS+=("$f")
        done < <(find "$dir" -maxdepth 1 -type f -name '*.c' | LC_ALL=C sort)
    fi
done

if [ "${#MOD_SRCS[@]}" -eq 0 ] || [ ! -f src/module/module_main.c ]; then
    echo "ERROR: src/module/module_main.c not found; cannot build in-process GPU module." >&2
    exit 1
fi

# 3. Compile module object files targeting x86_64-sie-ps5 PIE/PIC with emulated TLS
PREFIX_MAP="-ffile-prefix-map=${ROOT}=. -ffile-prefix-map=${HOME}=~"
MOD_DEFINES="-DOPTI_HAVE_PS5VK=1 -DOPTI_IN_MODULE=1 -D_POSIX_C_SOURCE=200809L"
if [ -f "${ROOT}/build/shaders_spv.h" ]; then
    MOD_DEFINES="${MOD_DEFINES} -DOPTI_HAVE_SHADERS_SPV=1"
fi

GIT_SHA="${GIT_SHA:-$(git rev-parse --short=7 HEAD 2>/dev/null || true)}"
if [ -z "$GIT_SHA" ] && [ -n "${GITHUB_SHA:-}" ]; then
    GIT_SHA="${GITHUB_SHA:0:7}"
fi
GIT_SHA="${GIT_SHA:-dev}"

MOD_CFLAGS=(
    --target=x86_64-sie-ps5
    --sysroot="$SDK"
    -isystem "$SDK/target/include"
    -isystem "$VULKAN_INC"
    -std=gnu11 -O2
    "-DOPTI_BUILD_GIT_SHA=\"${GIT_SHA}\""
    -march=znver2 -msse4.1 -mavx2 -mno-vzeroupper
    -fPIC -fvisibility=hidden -fno-stack-protector -fno-plt -femulated-tls
    -ffunction-sections -fdata-sections
    -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unreachable-code-generic-assoc
    -Iinclude -Isrc -Isrc/core -Isrc/gpu -Isrc/adapters -Isrc/module
    -Ithird_party -Ithird_party/ps5vk -Iprofiles -Ibuild
    -I"${DEPS}/include"
    $PREFIX_MAP
    $MOD_DEFINES
)

echo "[build_module] Compiling ${#MOD_SRCS[@]} C source(s) for PS5 in-process GPU module..."
MOD_OBJS=()
for src in "${MOD_SRCS[@]}"; do
    slug="$(echo "${src%.c}" | tr '/' '_')"
    obj="${OUT_DIR}/obj/${slug}.o"
    "$CLANG" "${MOD_CFLAGS[@]}" -c "$src" -o "$obj"
    MOD_OBJS+=("$obj")
done

# 4. Prepare working copies of libps5vk archives
cp "${DEPS}/driver/lib/libps5vk.ps5.a"       "${OUT_DIR}/driver/libps5vk.ps5.a"
cp "${DEPS}/driver/lib/libvk_runtime.ps5.a"  "${OUT_DIR}/driver/libvk_runtime.ps5.a"
cp "${DEPS}/driver/lib/libpsbc_driver.ps5.a" "${OUT_DIR}/driver/libpsbc_driver.ps5.a"
cp "${DEPS}/driver/lib/libpsbc_support.ps5.a" "${OUT_DIR}/driver/libpsbc_support.ps5.a"

# Strip unused 2.9 MiB Mesa format unit-test table (matches ps5-vicefx F6e)
"$AR" t "${OUT_DIR}/driver/libpsbc_driver.ps5.a" > "${OUT_DIR}/driver/libpsbc_driver.members.txt"
if grep -qxF 'u_format_tests.ps5.o' "${OUT_DIR}/driver/libpsbc_driver.members.txt"; then
    "$AR" d "${OUT_DIR}/driver/libpsbc_driver.ps5.a" u_format_tests.ps5.o
    echo "[build_module] Stripped u_format_tests.ps5.o from libpsbc_driver.ps5.a (-2.9 MiB)"
fi

# Apply PS5 RDNA2 compute wave-ID fix if prism5_code_flush is defined by our module
("$NM" --defined-only "${MOD_OBJS[@]}" 2>/dev/null || true) > "${OUT_DIR}/mod_defined_syms.txt"
if grep -qE ' [Tt] prism5_code_flush$' "${OUT_DIR}/mod_defined_syms.txt"; then
    mkdir -p "${OUT_DIR}/driver/wavefix"
    (
        cd "${OUT_DIR}/driver/wavefix"
        "$AR" x ../libps5vk.ps5.a ps5vk_compute.o
        "$OBJCOPY" --redefine-sym ps5vk_flush_cpu_cache=prism5_code_flush ps5vk_compute.o
        "$AR" r ../libps5vk.ps5.a ps5vk_compute.o
    )
    echo "[build_module] Applied PS5 compute wave-ID fix (ps5vk_compute.o -> prism5_code_flush)"
fi

# 5. Link LLVM PIE ELF against whole-archive libps5vk + mesa-util + SDK stubs + C++ runtime
# Put libSceLibcInternal.so first so --wrap __real_* strictly imports from libSceLibcInternal.sprx;
# LC_ALL=C ensures libkernel.so precedes libkernel_stub_weak.so / libkernel_web.so.
STUBS=("$OUT_DIR/stubs/libSceLibcInternal.so")
while IFS= read -r s; do
    [ -n "$s" ] && STUBS+=("$s")
done < <(find "$OUT_DIR/stubs" -maxdepth 1 -name '*.so' \
    ! -name 'libSceLibcInternal.so' \
    ! -name 'libScePosixForWebKit.so' \
    ! -name 'libSceGLSlimVSH.so' \
    | LC_ALL=C sort)

CXX_LIBS=()
for lib in libc++.a libc++abi.a libunwind.a libc.a; do
    if [ -f "$SDK/target/lib/$lib" ]; then
        CXX_LIBS+=("$SDK/target/lib/$lib")
    fi
done

LLD_EXTRA=()
LLD_MAJOR="$("$LLD" --version | sed -n 's/.*LLD \([0-9][0-9]*\)\..*/\1/p' | head -n 1 || echo 18)"
if [ "${LLD_MAJOR:-18}" -ge 19 ]; then
    LLD_EXTRA=(-z nodynamic-undefined-weak)
fi

echo "[build_module] Linking LLVM PIE module against libps5vk..."
"$LLD" -m elf_x86_64 -pie "${LLD_EXTRA[@]}" -z max-page-size=0x4000 \
    -mllvm -emulated-tls --hash-style=gnu --eh-frame-hdr --no-dynamic-linker \
    -T "${ROOT}/scripts/prism5_module.ld" \
    --version-script "${ROOT}/scripts/prism5_module.map" \
    --wrap=malloc --wrap=free --wrap=calloc --wrap=realloc --wrap=posix_memalign \
    --wrap=aligned_alloc --wrap=memalign \
    --wrap=sceAgcInit \
    -e module_start \
    -o "${OUT_DIR}/llvm-pie.elf" \
    "${MOD_OBJS[@]}" \
    "${DEPS}/driver/lib/mesa-util/u_thread.o" \
    "${DEPS}/driver/lib/mesa-util/anon_file.o" \
    "${DEPS}/driver/lib/mesa-util/os_file.o" \
    --whole-archive \
    "${OUT_DIR}/driver/libps5vk.ps5.a" \
    "${OUT_DIR}/driver/libvk_runtime.ps5.a" \
    "${OUT_DIR}/driver/libpsbc_driver.ps5.a" \
    "${OUT_DIR}/driver/libpsbc_support.ps5.a" \
    --no-whole-archive \
    --as-needed "${STUBS[@]}" \
    -L "$SDK/target/lib" \
    "${CXX_LIBS[@]}" \
    -lpthread

# 5b. Fail-closed verification of --wrap Direct-Memory allocator & sceAgcInit hooks
# Write sorted symbol tables to files under $OUT_DIR so `grep -qxF` never triggers
# SIGPIPE (exit 141) under `set -euo pipefail` when matching early in multi-MiB lists.
echo "[build_module] Verifying --wrap allocator & sceAgcInit dynamic imports & definitions..."
SYMS_DYN_UND="${OUT_DIR}/syms_dyn_und.txt"
SYMS_ALL_UND="${OUT_DIR}/syms_all_und.txt"
SYMS_ALL_DEF="${OUT_DIR}/syms_all_def.txt"
"$NM" -D -u "${OUT_DIR}/llvm-pie.elf" 2>/dev/null | awk 'NF > 0 {print $NF}' | sort -u > "$SYMS_DYN_UND"
"$NM" -u "${OUT_DIR}/llvm-pie.elf" 2>/dev/null | awk 'NF > 0 {print $NF}' | sort -u > "$SYMS_ALL_UND"
"$NM" --defined-only "${OUT_DIR}/llvm-pie.elf" 2>/dev/null | awk 'NF > 0 {print $NF}' | sort -u > "$SYMS_ALL_DEF"
for sym in malloc free calloc realloc posix_memalign sceAgcInit; do
    if ! grep -qxF "$sym" "$SYMS_DYN_UND"; then
        echo "FAIL: expected dynamic import '${sym}' missing in llvm-pie.elf" >&2
        exit 1
    fi
done
for wsym in __wrap_malloc __wrap_free __wrap_calloc __wrap_realloc __wrap_posix_memalign __wrap_aligned_alloc __wrap_memalign __wrap_sceAgcInit; do
    if ! grep -qxF "$wsym" "$SYMS_ALL_DEF"; then
        echo "FAIL: expected local wrapper '${wsym}' missing in llvm-pie.elf" >&2
        exit 1
    fi
done
for bad in __real_malloc __real_free __real_calloc __real_realloc __real_posix_memalign __real_aligned_alloc __real_memalign __real_sceAgcInit \
           __wrap_malloc __wrap_free __wrap_calloc __wrap_realloc __wrap_posix_memalign __wrap_aligned_alloc __wrap_memalign __wrap_sceAgcInit \
           aligned_alloc memalign; do
    if grep -qxF "$bad" "$SYMS_ALL_UND"; then
        echo "FAIL: unexpected undefined wrapped symbol '${bad}' in llvm-pie.elf" >&2
        exit 1
    fi
done
echo "[build_module] --wrap verification PASS (allocator + sceAgcInit)"

# 6. Convert LLVM PIE ELF to PS5 SCE dynamic module ELF
echo "[build_module] Running ps5-native-tool link -> ${OUT_ELF}..."
"$TOOL" link \
    --in "${OUT_DIR}/llvm-pie.elf" \
    --out "$OUT_ELF" \
    --stub-dir "$OUT_DIR/stubs" \
    --module-sdk 0x02000009 \
    --companion-sdk 0x08050001 \
    --file-name "prism5_mod.prx"

# 7. Verify PT_LOAD memory span, compress into P5MZ (raw RFC 1951 deflate-9), and emit .incbin wrapper
python3 - "$OUT_ELF" "$OUT_P5MZ" <<'PYEOF'
import hashlib
import struct
import sys
import zlib

path = sys.argv[1]
out_p5mz = sys.argv[2]
data = open(path, "rb").read()
phoff, = struct.unpack_from("<Q", data, 0x20)
phentsize, phnum = struct.unpack_from("<HH", data, 0x36)
lo, hi = None, 0
loads = 0
for i in range(phnum):
    p_type, _, _, p_vaddr, _, _, p_memsz, _ = struct.unpack_from("<IIQQQQQQ", data, phoff + i * phentsize)
    if p_type == 1:
        loads += 1
        lo = p_vaddr if lo is None else min(lo, p_vaddr)
        hi = max(hi, p_vaddr + p_memsz)
if loads == 0 or lo is None:
    sys.exit("FAIL: prism5_module.elf has zero PT_LOAD segments")
span = (hi - lo + 0x3fff) & ~0x3fff
sha = hashlib.sha256(data).hexdigest()[:16]
print(f"[build_module] OK: {path} ({len(data)} bytes, span=0x{span:x} = {span // 1024} KiB, PT_LOAD={loads}, sha256={sha})")
if span > 0x3000000:
    sys.exit(f"FAIL: prism5_module.elf memory span 0x{span:x} exceeds 48 MiB sanity cap")

# Compute exact opti_fnv1a64 matching src/loader/module_inject.c
fnv = 1469598103934665603
for b in data:
    fnv = ((fnv ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF

comp_obj = zlib.compressobj(level=9, method=zlib.DEFLATED, wbits=-15)
comp = comp_obj.compress(data) + comp_obj.flush()
# Verify bit-exact round-trip before writing P5MZ
if zlib.decompress(comp, -15) != data:
    sys.exit("FAIL: P5MZ deflate round-trip verification mismatch")

hdr = struct.pack("<8sIIQ", b"P5MZ\x01\x00\x00\x00", len(data), len(comp), fnv)
with open(out_p5mz, "wb") as f:
    f.write(hdr)
    f.write(comp)
ratio = 100.0 * (len(hdr) + len(comp)) / len(data)
print(f"[build_module] Compressed P5MZ: {len(data)} -> {len(hdr) + len(comp)} bytes ({ratio:.1f}%, fnv1a64=0x{fnv:016x})")
PYEOF

cat > "$OUT_BLOB_S" <<EOF
/* Auto-generated by scripts/build_module.sh - embeds compressed prism5_module.p5mz into prism5.elf */
    .section .rodata.prism5_module,"a",@progbits
    .p2align 4
    .globl g_prism5_module_blob_start
    .globl g_prism5_module_blob_end
g_prism5_module_blob_start:
    .incbin "${OUT_P5MZ}"
g_prism5_module_blob_end:
EOF

echo "[build_module] Generated ${OUT_BLOB_S}"
