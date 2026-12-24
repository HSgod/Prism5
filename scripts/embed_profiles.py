#!/usr/bin/env python3
"""
SPDX-License-Identifier: GPL-3.0-or-later
Copyright (C) 2026 HSgod & Prism5 Contributors

Packs profiles/*.ini into profiles/profiles_embedded.h using ISO C11-safe
char byte arrays (avoiding the 4095-byte string literal pedantic limit) so all
built-in game profiles ship inside the single standalone prism5.elf.

Usage:
    python3 scripts/embed_profiles.py [--profiles-dir profiles] [--out profiles/profiles_embedded.h] [--check]
"""

import argparse
import re
import sys
from pathlib import Path


def sanitize_ident(stem: str) -> str:
    ident = re.sub(r"[^A-Za-z0-9_]", "_", stem)
    if not ident or ident[0].isdigit():
        ident = "_" + ident
    return ident


def extract_title_hint(stem: str, text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith(";"):
            continue
        if stripped.startswith("title_ids") and "=" in stripped:
            rhs = stripped.split("=", 1)[1].strip()
            first = rhs.split(",", 1)[0].strip()
            if first:
                return first
    if stem.lower() == "default":
        return "*"
    return stem


def generate_header(profiles_dir: Path) -> str:
    ini_files = sorted(
        (p for p in profiles_dir.iterdir() if p.is_file() and p.suffix.lower() == ".ini"),
        key=lambda p: p.name,
    )
    if not ini_files:
        raise RuntimeError(f"No .ini profile files found in {profiles_dir}")

    lines = [
        "/*",
        " * SPDX-License-Identifier: GPL-3.0-or-later",
        " * Auto-generated from profiles/ INI files — do not edit manually.",
        " * Regenerate with scripts/embed_profiles.py.",
        " */",
        "#ifndef OPTI_PROFILES_EMBEDDED_H",
        "#define OPTI_PROFILES_EMBEDDED_H",
        "",
        "#include <stddef.h>",
        "",
        "typedef struct OptiEmbeddedProfile {",
        "    const char *filename;",
        "    const char *title_hint;",
        "    const char *ini_text;",
        "    size_t      ini_len;",
        "} OptiEmbeddedProfile;",
        "",
    ]

    entries = []
    for path in ini_files:
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        text = raw.decode("utf-8")
        ident = sanitize_ident(path.stem)
        sym = f"k_opti_embedded_prof_{ident}"
        hint = extract_title_hint(path.stem, text)

        payload = raw + b"\x00"
        lines.append(f"static const char {sym}[] = {{")
        for i in range(0, len(payload), 16):
            chunk = payload[i : i + 16]
            formatted = ", ".join(f"(char)0x{b:02x}u" for b in chunk)
            lines.append(f"    {formatted},")
        lines.append("};")
        lines.append("")
        entries.append((path.name, hint, sym, len(raw)))

    lines.append("static const OptiEmbeddedProfile k_opti_embedded_profiles[] = {")
    for fname, hint, sym, length in entries:
        lines.append(f'    {{"{fname}", "{hint}", {sym}, {length}u}},')
    lines.append("};")
    lines.append("")
    lines.append(f"#define OPTI_EMBEDDED_PROFILE_COUNT ((size_t){len(entries)}u)")
    lines.append("")
    lines.append("#endif /* OPTI_PROFILES_EMBEDDED_H */")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Embed profiles/*.ini into a C11 header.")
    parser.add_argument(
        "--profiles-dir",
        type=Path,
        default=repo_root / "profiles",
        help="Directory containing *.ini profile files",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=repo_root / "profiles" / "profiles_embedded.h",
        help="Output C header path",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that the existing output header is up to date without modifying it",
    )
    args = parser.parse_args()

    rendered = generate_header(args.profiles_dir)

    if args.check:
        if not args.out.is_file():
            print(f"FAIL: missing generated header: {args.out}", file=sys.stderr)
            return 1
        existing = args.out.read_text(encoding="utf-8")
        if existing != rendered:
            print(
                f"FAIL: {args.out} is stale; regenerate with python3 scripts/embed_profiles.py",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {args.out} is up to date")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    print(f"Generated {args.out} ({len(rendered)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
