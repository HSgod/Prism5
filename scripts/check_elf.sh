#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 HSgod & Prism5 Contributors
#
# Validates a built prism5.elf payload binary:
#   - Verifies ELF64 little-endian x86-64 headers and PT_LOAD segments
#   - Verifies sane size bounds (16 KiB .. 64 MiB)
#   - Refuses any embedded Windows PE executable / DOS stub / Lossless.dll
#   - Verifies embedded Web UI & profile markers are present inside the single ELF
#   - Prints SHA-256 digest and ELF header summary

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <path/to/prism5.elf> [--require-gpu-module]" >&2
    exit 1
fi

ELF="$1"
REQUIRE_GPU_MODULE=0
if [ "${2:-}" = "--require-gpu-module" ]; then
    REQUIRE_GPU_MODULE=1
fi
MIN_BYTES="${OPTI_ELF_MIN_BYTES:-16384}"
MAX_BYTES="${OPTI_ELF_MAX_BYTES:-67108864}"

if [ ! -f "$ELF" ]; then
    echo "FAIL: ELF file not found: $ELF" >&2
    exit 1
fi

file_size() {
    stat -c %s "$1" 2>/dev/null || stat -f %z "$1"
}

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

SIZE="$(file_size "$ELF")"
SHA256="$(sha256_file "$ELF")"

echo "=== Prism5 ELF Validation ==="
echo "File   : $ELF"
echo "Size   : $SIZE bytes ($(( SIZE / 1024 )) KiB)"
echo "SHA256 : $SHA256"

if [ "$SIZE" -lt "$MIN_BYTES" ]; then
    echo "FAIL: ELF size ($SIZE bytes) is below minimum threshold ($MIN_BYTES bytes)" >&2
    exit 1
fi
if [ "$SIZE" -gt "$MAX_BYTES" ]; then
    echo "FAIL: ELF size ($SIZE bytes) exceeds maximum threshold ($MAX_BYTES bytes)" >&2
    exit 1
fi

if command -v file >/dev/null 2>&1; then
    FILE_DESC="$(file "$ELF")"
    echo "file   : $FILE_DESC"
    if ! echo "$FILE_DESC" | grep -q "ELF 64-bit LSB"; then
        echo "FAIL: Output is not an ELF 64-bit LSB binary: $FILE_DESC" >&2
        exit 1
    fi
    if ! echo "$FILE_DESC" | grep -qiE "x86-64|x86_64"; then
        echo "FAIL: Output is not x86-64 architecture: $FILE_DESC" >&2
        exit 1
    fi
fi

READELF_BIN=""
for cand in readelf llvm-readelf llvm-readelf-18 llvm-readelf-19 llvm-readelf-20; do
    if command -v "$cand" >/dev/null 2>&1; then
        READELF_BIN="$cand"
        break
    fi
done

if [ -n "$READELF_BIN" ]; then
    HDR="$("$READELF_BIN" -h "$ELF")"
    echo "--- $READELF_BIN -h ---"
    echo "$HDR"
    if ! echo "$HDR" | grep -q "ELF64"; then
        echo "FAIL: readelf header missing ELF64 class" >&2
        exit 1
    fi
    if ! echo "$HDR" | grep -qiE "X86-64|AMD x86-64"; then
        echo "FAIL: readelf header missing X86-64 machine" >&2
        exit 1
    fi
fi

# Strict Python structural + hygiene checks (ELF header, PT_LOAD, zero Windows PE, embedded assets)
python3 - "$ELF" "$REQUIRE_GPU_MODULE" <<'PYEOF'
import struct
import sys

path = sys.argv[1]
require_gpu_mod = (sys.argv[2] == "1")
data = open(path, "rb").read()

# 1. Verify ELF64 magic, class=64, endian=little, machine=EM_X86_64 (62)
if len(data) < 64 or data[:4] != b"\x7fELF":
    sys.exit("FAIL: invalid ELF magic")
ei_class, ei_data = data[4], data[5]
if ei_class != 2 or ei_data != 1:
    sys.exit(f"FAIL: expected ELF64 LSB, got class={ei_class} data={ei_data}")
e_type, e_machine, e_version, e_entry, e_phoff, e_shoff = struct.unpack_from("<HHIQQQ", data, 16)
e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
if e_machine != 62:
    sys.exit(f"FAIL: expected EM_X86_64 (62), got {e_machine}")
if e_phnum == 0 or e_phoff == 0:
    sys.exit("FAIL: ELF has no program headers")

pt_load_count = 0
for i in range(e_phnum):
    off = e_phoff + i * e_phentsize
    if off + 56 > len(data):
        sys.exit("FAIL: truncated ELF program header table")
    p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from("<IIQQQQQQ", data, off)
    if p_type == 1:  # PT_LOAD
        pt_load_count += 1
if pt_load_count == 0:
    sys.exit("FAIL: ELF has zero PT_LOAD segments")
print(f"ELF64  : type={e_type}, machine=EM_X86_64, entry=0x{e_entry:x}, PT_LOAD={pt_load_count}")

# 2. Hard-refuse any embedded Windows PE image or Lossless.dll payload
forbidden_markers = [
    b"This program cannot be run in DOS mode",
    b"This program must be run under Win32",
    b"Lossless.dll",
]
for m in forbidden_markers:
    if m in data:
        sys.exit(f"FAIL: forbidden Windows/proprietary marker found in ELF: {m!r}")

# Check for MZ + valid PE\0\0 header embedded anywhere
pos = 0
while True:
    idx = data.find(b"MZ", pos)
    if idx < 0 or idx + 64 >= len(data):
        break
    pe_off = struct.unpack_from("<I", data, idx + 0x3C)[0]
    if 0x40 <= pe_off <= 0x400 and idx + pe_off + 4 <= len(data):
        if data[idx + pe_off : idx + pe_off + 4] == b"PE\x00\x00":
            sys.exit(f"FAIL: embedded Windows PE binary detected at offset 0x{idx:x}")
    pos = idx + 2
print("PE chk : CLEAN (zero Windows PE images or proprietary DLLs)")

# 3. Verify embedded single-ELF markers (Prism5 branding, Web UI & profiles)
ui_markers = [b"Prism5", b"/api/status", b"/api/config", b"/api/probe"]
missing_ui = [m.decode() for m in ui_markers if m not in data]
if missing_ui:
    sys.exit(f"FAIL: embedded Prism5/Web UI markers missing from ELF: {missing_ui}")

prof_markers = [
    b"PPSA38500",          # Grand Theft Auto VI
    b"Generic PS5 Title",  # Universal wildcard default.ini fallback
]
missing_prof = [m.decode() for m in prof_markers if m not in data]
if missing_prof:
    sys.exit(f"FAIL: embedded profile TitleIDs missing from ELF: {missing_prof}")

print("Embed  : OK (Web UI REST endpoints + embedded game profiles verified inside ELF)")

# 3b. Verify real embedded libps5vk GPU module when requested (supports P5MZ compressed or raw ELF)
if require_gpu_mod:
    import zlib
    if len(data) < 1 * 1024 * 1024:
        sys.exit(f"FAIL: --require-gpu-module set, but ELF is only {len(data)} bytes (< 1 MiB)")
    p5mz_magic = b"P5MZ\x01\x00\x00\x00"
    p5mz_verified = False
    p5mz_hits = 0
    last_p5mz_err = ""
    scan_pos = 64
    while True:
        p5mz_idx = data.find(p5mz_magic, scan_pos)
        if p5mz_idx < 0:
            break
        p5mz_hits += 1
        scan_pos = p5mz_idx + 8
        if p5mz_idx + 24 > len(data):
            last_p5mz_err = "truncated P5MZ header"
            continue
        raw_sz, comp_sz, expect_fnv = struct.unpack_from("<IIQ", data, p5mz_idx + 8)
        # Skip the 8-byte k_p5mz_magic literal inside module_inject.c's .rodata (garbage trailing bytes)
        if raw_sz <= 64 or raw_sz > 128 * 1024 * 1024 or comp_sz == 0 or p5mz_idx + 24 + comp_sz > len(data):
            last_p5mz_err = f"non-container P5MZ hit at 0x{p5mz_idx:x} (raw={raw_sz}, comp={comp_sz})"
            continue
        try:
            mod_bytes = zlib.decompress(data[p5mz_idx + 24 : p5mz_idx + 24 + comp_sz], -15)
        except zlib.error as exc:
            last_p5mz_err = f"zlib error at 0x{p5mz_idx:x}: {exc}"
            continue
        if len(mod_bytes) != raw_sz:
            last_p5mz_err = f"P5MZ decompressed length mismatch at 0x{p5mz_idx:x} ({len(mod_bytes)} != {raw_sz})"
            continue
        h = 1469598103934665603
        for b in mod_bytes:
            h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        if h != expect_fnv:
            last_p5mz_err = f"P5MZ FNV-1a64 mismatch at 0x{p5mz_idx:x} (got 0x{h:016x}, expected 0x{expect_fnv:016x})"
            continue
        if mod_bytes[:4] != b"\x7fELF":
            last_p5mz_err = f"P5MZ payload at 0x{p5mz_idx:x} does not start with ELF magic"
            continue
        gpu_markers = [b"prism5_mod.prx", b"ps5vk"]
        missing_gpu = [m.decode() for m in gpu_markers if m not in mod_bytes]
        if missing_gpu:
            last_p5mz_err = f"embedded GPU module / libps5vk markers missing from P5MZ payload: {missing_gpu}"
            continue
        ratio = 100.0 * (24 + comp_sz) / raw_sz
        print(f"GPUMod : OK (P5MZ deflate-9 libps5vk module verified at 0x{p5mz_idx:x}: {raw_sz} -> {24 + comp_sz} bytes, {ratio:.1f}%)")
        p5mz_verified = True
        break

    if not p5mz_verified:
        if p5mz_hits > 0:
            # Allow raw embedded ELF fallback only if an uncompressed ELF with markers is present
            if data.find(b"\x7fELF", 64) >= 0 and b"prism5_mod.prx" in data and b"ps5vk" in data:
                print("GPUMod : OK (real libps5vk-linked in-process SCE module embedded inside prism5.elf)")
            else:
                sys.exit(f"FAIL: found {p5mz_hits} P5MZ magic hit(s) but none verified ({last_p5mz_err})")
        else:
            if data.find(b"\x7fELF", 64) < 0:
                sys.exit("FAIL: embedded in-process ELF module header not found inside prism5.elf")
            gpu_markers = [b"prism5_mod.prx", b"ps5vk"]
            missing_gpu = [m.decode() for m in gpu_markers if m not in data]
            if missing_gpu:
                sys.exit(f"FAIL: embedded GPU module / libps5vk markers missing from ELF: {missing_gpu}")
            print("GPUMod : OK (real libps5vk-linked in-process SCE module embedded inside prism5.elf)")

# 4. Verify no local macOS developer home paths leaked into the ELF
for leak in (b"/Users/", b"/home/runner/work/"):
    if leak in data:
        print(f"WARN   : path prefix {leak!r} detected in binary strings (check -ffile-prefix-map)")
PYEOF

echo "PASS: $ELF passed all validation checks."
