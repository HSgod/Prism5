#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 HSgod & Prism5 Contributors
#
# Offline tests for scripts/setup_ps5_sdk.sh: clean install with archive
# SHA-256 verification, cached rerun, upgrade of an existing/old SDK cache
# without a CRT stamp, stale CRT stamp rebuild, and fail-closed checksum
# mismatches for both archives. Network/toolchain commands are stubbed; the
# real SDK/CRT build runs in the build-ps5 CI job.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SCRIPT="${ROOT}/scripts/setup_ps5_sdk.sh"
if [ ! -f "${SCRIPT}" ]; then
    echo "ERROR: ${SCRIPT} not found" >&2
    exit 1
fi

PYTHON_BIN="${PYTHON:-}"
if [ -z "${PYTHON_BIN}" ]; then
    for cand in python3 python; do
        if command -v "${cand}" >/dev/null 2>&1; then
            PYTHON_BIN="$(command -v "${cand}")"
            break
        fi
    done
fi
if [ -z "${PYTHON_BIN}" ]; then
    echo "ERROR: python3 is required for the SDK setup test" >&2
    exit 1
fi
export PYTHON_BIN

fail() {
    echo "FAIL: $*" >&2
    exit 1
}

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
STUB_BIN="${TMP}/bin"
mkdir -p "${STUB_BIN}"

FAKE_SDK_ZIP="${TMP}/fake-sdk.zip"
FAKE_CRT_TGZ="${TMP}/fake-crt.tar.gz"
CRT_REV="testcrt0123456789abcdef0123456789abcdef"
FAKE_LOG="${TMP}/calls.log"
: > "${FAKE_LOG}"

# Build a minimal fake SDK zip and SDK source tar (the tar only needs the
# extracted Makefile.inc + crt/Makefile because make is stubbed).
"${PYTHON_BIN}" - "${FAKE_SDK_ZIP}" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1], "w") as z:
    z.writestr("ps5-payload-sdk/bin/prospero-clang",
               "#!/usr/bin/env bash\necho 'fake prospero-clang 1.0'\n")
    z.writestr("ps5-payload-sdk/target/lib/libSceAgc.so", "stub-agc")
    z.writestr("ps5-payload-sdk/target/lib/libSceAgcDriver.so", "stub-agc-driver")
PY
mkdir -p "${TMP}/crtpkg/sdk-${CRT_REV}/crt"
printf 'ROOT := test\n' > "${TMP}/crtpkg/sdk-${CRT_REV}/Makefile.inc"
printf 'all:\n\t@true\ninstall:\n\t@true\n' > "${TMP}/crtpkg/sdk-${CRT_REV}/crt/Makefile"
tar -czf "${FAKE_CRT_TGZ}" -C "${TMP}/crtpkg" "sdk-${CRT_REV}"
sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}
SDK_SHA="$(sha256_of "${FAKE_SDK_ZIP}")"
CRT_SHA="$(sha256_of "${FAKE_CRT_TGZ}")"

mkdir -p "${TMP}/llvm/bin"
LLVM_CFG="${TMP}/llvm/bin/llvm-config"
cat > "${LLVM_CFG}" <<EOF
#!/usr/bin/env bash
if [ "\${1:-}" = "--bindir" ]; then
    echo "${TMP}/llvm/bin"
    exit 0
fi
echo "fake llvm-config"
EOF

cat > "${STUB_BIN}/curl" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
out=""
url=""
while [ $# -gt 0 ]; do
    case "$1" in
        -o) out="${2:-}"; shift 2 ;;
        --retry|--retry-delay) shift 2 ;;
        -*) shift ;;
        *) url="$1"; shift ;;
    esac
done
[ -n "${out}" ] || exit 2
case "${url}" in
    *ps5-payload-sdk.zip) cp "${FAKE_SDK_ZIP}" "${out}" ;;
    *.tar.gz) cp "${FAKE_CRT_TGZ}" "${out}" ;;
    *) echo "unexpected curl URL: ${url}" >&2; exit 22 ;;
esac
printf 'curl %s\n' "${url}" >> "${FAKE_LOG}"
EOF

cat > "${STUB_BIN}/unzip" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
archive=""
dest=""
while [ $# -gt 0 ]; do
    case "$1" in
        -q) shift ;;
        -d) dest="${2:-}"; shift 2 ;;
        *) archive="$1"; shift ;;
    esac
done
[ -n "${archive}" ] && [ -n "${dest}" ] || exit 2
"${PYTHON_BIN}" -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' \
    "${archive}" "${dest}"
printf 'unzip %s\n' "${archive}" >> "${FAKE_LOG}"
EOF

cat > "${STUB_BIN}/make" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
dest=""
dir=""
installing=0
while [ $# -gt 0 ]; do
    case "$1" in
        -C) dir="${2:-}"; shift 2 ;;
        install) installing=1; shift ;;
        DESTDIR=*) dest="${1#DESTDIR=}"; shift ;;
        LLVM_CONFIG=*) shift ;;
        *) shift ;;
    esac
done
if [ "${installing}" = "1" ]; then
    [ -n "${dest}" ] || { echo "make stub: missing DESTDIR" >&2; exit 2; }
    mkdir -p "${dest}/target/lib"
    for f in crt1.o crti.o crtn.o crtbegin.o crtend.o crtbeginS.o crtendS.o; do
        printf 'rebuilt-crt %s\n' "${f}" > "${dest}/target/lib/${f}"
    done
    printf 'make install %s\n' "${dir}" >> "${FAKE_LOG}"
else
    [ -f "${dir}/Makefile" ] || { echo "make stub: missing ${dir}/Makefile" >&2; exit 2; }
    printf 'make all %s\n' "${dir}" >> "${FAKE_LOG}"
fi
EOF
chmod +x "${STUB_BIN}/curl" "${STUB_BIN}/unzip" "${STUB_BIN}/make" "${LLVM_CFG}"

run_setup() {
    local sdk_dir="$1"
    local log="$2"
    shift 2
    env PATH="${STUB_BIN}:${PATH}" \
        PYTHON_BIN="${PYTHON_BIN}" \
        FAKE_SDK_ZIP="${FAKE_SDK_ZIP}" \
        FAKE_CRT_TGZ="${FAKE_CRT_TGZ}" \
        FAKE_LOG="${FAKE_LOG}" \
        LLVM_CONFIG="${LLVM_CFG}" \
        PS5_PAYLOAD_SDK="${sdk_dir}" \
        PS5_SDK_VERSION="vtest" \
        PS5_SDK_SHA256="${SDK_SHA}" \
        PS5_SDK_CRT_REV="${CRT_REV}" \
        PS5_SDK_CRT_SHA256="${CRT_SHA}" \
        "$@" \
        bash "${SCRIPT}" > "${log}" 2>&1
}

SDK_DIR="${TMP}/sdk"

# 1. Clean install: both archives verified, CRT built+installed, stamp written.
: > "${FAKE_LOG}"
run_setup "${SDK_DIR}" "${TMP}/clean.log"
grep -q "Verified SHA-256 for ps5-payload-sdk.zip" "${TMP}/clean.log" ||
    fail "clean install did not verify SDK zip"
grep -q "Verified SHA-256 for sdk-crt.tar.gz" "${TMP}/clean.log" ||
    fail "clean install did not verify CRT archive"
[ -f "${SDK_DIR}/bin/prospero-clang" ] || fail "SDK not installed"
[ "$(tr -d '\r\n' < "${SDK_DIR}/.prism5-crt-rev")" = "${CRT_REV}" ] ||
    fail "CRT stamp missing or wrong"
[ -f "${SDK_DIR}/target/lib/crt1.o" ] || fail "CRT artifacts not installed"
[ "$(grep -c '^curl ' "${FAKE_LOG}")" = "2" ] || fail "expected two archive downloads"
[ "$(grep -c '^make ' "${FAKE_LOG}")" = "2" ] || fail "expected make all + install"
[ "$(grep -c '^unzip ' "${FAKE_LOG}")" = "1" ] || fail "expected one SDK unzip"
echo "[PASS] clean install verifies archives and rebuilds CRT"

# 2. Cached install: stamp + artifacts match -> no downloads, no CRT rebuild.
: > "${FAKE_LOG}"
run_setup "${SDK_DIR}" "${TMP}/cached.log"
grep -q "Found cached CRT ${CRT_REV}" "${TMP}/cached.log" ||
    fail "cached CRT was not detected"
[ ! -s "${FAKE_LOG}" ] || fail "cached run unexpectedly invoked curl/unzip/make"
echo "[PASS] cached SDK/CRT install is reused"

# 3. Existing/old cache without CRT stamp: SDK is kept, only CRT is fetched
#    (verified), rebuilt, installed and stamped.
rm -f "${SDK_DIR}/.prism5-crt-rev"
printf 'old-crt\n' > "${SDK_DIR}/target/lib/crt1.o"
: > "${FAKE_LOG}"
run_setup "${SDK_DIR}" "${TMP}/oldcache.log"
grep -q "Found cached ps5-payload-sdk" "${TMP}/oldcache.log" ||
    fail "old cache did not reuse existing SDK"
grep -q "Rebuilding CRT" "${TMP}/oldcache.log" ||
    fail "old cache did not rebuild CRT"
grep -q "ps5-payload-sdk.zip" "${FAKE_LOG}" && fail "SDK zip re-downloaded for old cache"
[ "$(grep -c '^curl ' "${FAKE_LOG}")" = "1" ] || fail "expected only CRT archive download"
grep -q 'rebuilt-crt crt1.o' "${SDK_DIR}/target/lib/crt1.o" ||
    fail "old CRT artifact was not replaced"
[ "$(tr -d '\r\n' < "${SDK_DIR}/.prism5-crt-rev")" = "${CRT_REV}" ] ||
    fail "CRT stamp not written after old-cache rebuild"
echo "[PASS] existing/old cache without CRT stamp upgrades CRT"

# 4. Stale CRT stamp (different revision) triggers a rebuild too.
printf 'some-older-rev\n' > "${SDK_DIR}/.prism5-crt-rev"
: > "${FAKE_LOG}"
run_setup "${SDK_DIR}" "${TMP}/stale.log"
grep -q "Rebuilding CRT" "${TMP}/stale.log" || fail "stale CRT stamp was not rebuilt"
[ "$(tr -d '\r\n' < "${SDK_DIR}/.prism5-crt-rev")" = "${CRT_REV}" ] ||
    fail "stale CRT stamp was not refreshed"
echo "[PASS] stale CRT revision stamp triggers rebuild"

# 5. Wrong SDK archive SHA-256: fail before extraction/installation.
BAD_DIR="${TMP}/sdk-bad"
: > "${FAKE_LOG}"
if run_setup "${BAD_DIR}" "${TMP}/bad_sdk.log" \
        PS5_SDK_SHA256="0000000000000000000000000000000000000000000000000000000000000000"; then
    fail "clean install accepted a wrong SDK archive hash"
fi
grep -q "SHA-256 mismatch" "${TMP}/bad_sdk.log" || fail "missing SDK hash mismatch error"
[ ! -e "${BAD_DIR}/bin/prospero-clang" ] || fail "SDK extracted after failed hash check"
[ ! -e "${BAD_DIR}/.prism5-crt-rev" ] || fail "CRT installed after failed SDK hash check"
grep -q '^unzip ' "${FAKE_LOG}" && fail "archive was extracted despite failed hash check"
echo "[PASS] wrong SDK archive hash fails closed before use"

# 6. Wrong CRT archive SHA-256: fail before CRT build/stamp, keep old SDK.
rm -f "${SDK_DIR}/.prism5-crt-rev"
: > "${FAKE_LOG}"
if run_setup "${SDK_DIR}" "${TMP}/bad_crt.log" \
        PS5_SDK_CRT_SHA256="0000000000000000000000000000000000000000000000000000000000000000"; then
    fail "CRT rebuild accepted a wrong archive hash"
fi
grep -q "SHA-256 mismatch" "${TMP}/bad_crt.log" || fail "missing CRT hash mismatch error"
[ ! -e "${SDK_DIR}/.prism5-crt-rev" ] || fail "CRT stamp written after failed hash check"
grep -q '^make ' "${FAKE_LOG}" && fail "CRT build ran despite failed hash check"
echo "[PASS] wrong CRT archive hash fails closed before build"

echo "ALL PS5 SDK/CRT SETUP CACHE TESTS PASSED!"
