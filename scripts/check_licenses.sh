#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 HSgod & Prism5 Contributors
#
# Repository hygiene, license compliance, and syntax checker for CI.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== License & Hygiene Checks ==="

# 1. Verify GPL-3.0 LICENSE and README.md Credits section exist
if [ ! -f LICENSE ] || ! grep -q "GNU GENERAL PUBLIC LICENSE" LICENSE || ! grep -q "Version 3" LICENSE; then
    echo "FAIL: LICENSE must be GNU General Public License v3" >&2
    exit 1
fi
if [ ! -f README.md ] || ! grep -q "^## Credits" README.md; then
    echo "FAIL: README.md must contain a '## Credits' section" >&2
    exit 1
fi
echo "OK: LICENSE (GPL-3.0) and README.md Credits present"

# 2. Verify zero proprietary/Windows binaries or model weight blobs tracked in git
BAD_FILES="$(git ls-files \
    '*.dll' '*.DLL' '*.exe' '*.EXE' '*.pdb' '*.PDB' \
    '*Lossless*' '*lossless*.dll' \
    '*nvngx*' '*NVNGX*' \
    '*.safetensors' '*.SAFETENSORS' \
    'weights.bin' '*/weights.bin' \
    'dlss_*.bin' '*/dlss_*.bin' \
    'initializers.bin' '*/initializers.bin' \
    'fsr4_*.bin' '*/fsr4_*.bin' \
    '*.hlsl' '*.hlsli' '*.HLSL' '*.HLSLI' \
    '*.onnx' '*.ONNX' '*.pt' '*.pth' '*.ckpt' \
    2>/dev/null || true)"
if [ -n "$BAD_FILES" ]; then
    echo "FAIL: forbidden Windows/proprietary/weight files tracked in git:" >&2
    echo "$BAD_FILES" >&2
    exit 1
fi
echo "OK: zero Windows PE, Lossless.dll, nvngx, safetensors, or weight blobs tracked"

# 3. Verify no accidental giant binary blobs (> 10 MiB) tracked in git
python3 - <<'PYEOF'
import os
import subprocess
import sys

out = subprocess.check_output(["git", "ls-files", "-z"]).split(b"\0")
oversized = []
for raw in out:
    if not raw:
        continue
    path = raw.decode("utf-8", errors="replace")
    if os.path.isfile(path):
        sz = os.path.getsize(path)
        if sz > 10 * 1024 * 1024:
            oversized.append((path, sz))
if oversized:
    for p, s in oversized:
        print(f"FAIL: tracked file exceeds 10 MiB limit: {p} ({s} bytes)", file=sys.stderr)
    sys.exit(1)
print("OK: all tracked files are within repository size limits (<= 10 MiB)")
PYEOF

# 4. Shell script syntax check
SH_COUNT=0
while IFS= read -r f; do
    [ -n "$f" ] || continue
    bash -n "$f"
    SH_COUNT=$((SH_COUNT + 1))
done < <(find scripts .github -type f -name '*.sh' 2>/dev/null | sort)
echo "OK: bash -n passed on ${SH_COUNT} shell script(s)"

# 5. Python syntax check
PY_COUNT=0
while IFS= read -r f; do
    [ -n "$f" ] || continue
    python3 -m py_compile "$f"
    PY_COUNT=$((PY_COUNT + 1))
done < <(find scripts web -type f -name '*.py' 2>/dev/null | sort)
echo "OK: python3 py_compile passed on ${PY_COUNT} Python script(s)"

echo "PASS: all hygiene and license checks passed."
