#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 HSgod & Prism5 Contributors
#
# Clean-room Bring-Your-Own (BYO) offline packer for AMD FidelityFX SDK FSR 4
# INT8 (fsr4_model_v07_i8) models into Prism5's compact 131,936-byte FSR4P501
# pack format for PS5 RDNA2 Vulkan 1.1 Wave32 FP16-PkFMA execution.
#
# ZERO AMD weights, initializers.bin, or raw HLSL blobs are bundled in this
# script or repository. Users supply their own locally downloaded FidelityFX
# SDK FSR 4 INT8 model files via --fsr4-dir.
#
# Usage:
#   # Pack a locally obtained AMD FSR 4 INT8 preset folder:
#   python3 scripts/pack_fsr4_byo.py --fsr4-dir /path/to/fsr4_v07_i8_quality --out ./fsr4_full
#
#   # Validate a packed FSR4P501 weights.bin:
#   python3 scripts/pack_fsr4_byo.py --inspect ./fsr4_full/weights.bin
#
#   # Zero-AMD-data synthetic self-test (used by CI):
#   python3 scripts/pack_fsr4_byo.py --synth --dry-run

import argparse
import math
import os
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MAGIC = b"FSR4P501"
VERSION = 1
PASS_COUNT = 14

PACK_HDR_BYTES = 64
PASS_META_BYTES = 128
PASS_TABLE_OFF = 64
PASS_TABLE_BYTES = PASS_COUNT * PASS_META_BYTES  # 1792
P0_FP16_OFF = 1856
P0_FP16_BYTES = 1024
I8_WEIGHTS_OFF = 2880
I8_WEIGHTS_BYTES = 122880
BIASES_F32_OFF = 125760
BIASES_F32_BYTES = 6176
PACK_TOTAL_BYTES = 131936

HDR_FMT = "<8s14I"
PASS_FMT = "<2I4H4I4I4I4H4f6ff3I"

OP_PRE = 0
OP_CNB = 1
OP_CONV2S2 = 2
OP_FNB = 3
OP_FNB_CT2D = 4
OP_POST = 5

OP_NAMES = {
    OP_PRE: "PRE",
    OP_CNB: "CNB",
    OP_CONV2S2: "CONV2S2",
    OP_FNB: "FNB",
    OP_FNB_CT2D: "FNB_CT2D",
    OP_POST: "POST",
}

PF_DUAL_IN = 1 << 0
PF_DUAL_OUT = 1 << 1
PF_SKIP_ADD = 1 << 2

HDR_FLAG_SYNTH = 1 << 0

PRESET_IDS = {
    "quality": 0,
    "balanced": 1,
    "performance": 2,
    "native": 3,
    "drs": 4,
    "ultra_perf": 5,
    "ultraperformance": 5,
    "ultra_performance": 5,
    "synth": 0xFF,
}

PRESET_NAMES = {
    0: "quality",
    1: "balanced",
    2: "performance",
    3: "native",
    4: "drs",
    5: "ultra_perf",
    0xFF: "synth",
}

# Canonical 14-pass topology (must match src/gpu/fsr4i8_engine.c k_pass_specs byte-for-byte)
# (op_kind, c_in, c_out, groups, flags, w_bytes[4], b_count[4], w_scale_n, act_scale_n, has_skip)
PASS_SPECS = [
    (OP_PRE,      7,  16, 1, 0,
     (1024, 0, 0, 0),          (16, 0, 0, 0),    0, 1, False),
    (OP_CNB,      16, 16, 1, 0,
     (2304, 512, 512, 0),      (16, 32, 16, 0),  3, 4, False),
    (OP_CNB,      16, 16, 1, 0,
     (2304, 512, 512, 0),      (16, 32, 16, 0),  3, 4, False),
    (OP_CONV2S2,  16, 32, 1, PF_DUAL_OUT,
     (2048, 0, 0, 0),          (32, 0, 0, 0),    1, 3, False),
    (OP_FNB,      32, 32, 1, PF_DUAL_IN | PF_DUAL_OUT,
     (2304, 2048, 2048, 0),    (16, 64, 32, 0),  3, 5, False),
    (OP_FNB,      32, 32, 1, PF_DUAL_IN,
     (2304, 2048, 2048, 0),    (16, 64, 32, 0),  3, 5, False),
    (OP_CONV2S2,  32, 64, 1, PF_DUAL_OUT,
     (8192, 0, 0, 0),          (64, 0, 0, 0),    1, 3, False),
    (OP_FNB,      64, 64, 2, PF_DUAL_IN | PF_DUAL_OUT,
     (4608, 8192, 8192, 0),    (32, 128, 64, 0), 3, 5, False),
    (OP_FNB,      64, 64, 2, PF_DUAL_IN | PF_DUAL_OUT,
     (4608, 8192, 8192, 0),    (32, 128, 64, 0), 3, 5, False),
    (OP_FNB_CT2D, 64, 32, 2, PF_DUAL_IN | PF_DUAL_OUT | PF_SKIP_ADD,
     (4608, 8192, 8192, 8192), (32, 128, 64, 32), 4, 6, True),
    (OP_FNB,      32, 32, 1, PF_DUAL_IN | PF_DUAL_OUT,
     (2304, 2048, 2048, 0),    (16, 64, 32, 0),  3, 5, False),
    (OP_FNB_CT2D, 32, 16, 1, PF_DUAL_IN | PF_SKIP_ADD,
     (2304, 2048, 2048, 2048), (16, 64, 32, 16), 4, 6, True),
    (OP_CNB,      16, 16, 1, 0,
     (2304, 512, 512, 0),      (16, 32, 16, 0),  3, 4, False),
    (OP_POST,     16, 8,  1, 0,
     (2304, 512, 512, 512),    (16, 32, 16, 8),  4, 4, False),
]

assert struct.calcsize(HDR_FMT) == PACK_HDR_BYTES
assert struct.calcsize(PASS_FMT) == PASS_META_BYTES


def fnv1a32(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def is_valid_pos_scale(s: float) -> bool:
    return math.isfinite(s) and 1e-8 < s < 1e6


def is_finite_f32(f: float) -> bool:
    return math.isfinite(f) and -1e20 < f < 1e20


def unpack_fp16_dwords_to_f32(dwords: List[int]) -> List[float]:
    raw = struct.pack(f"<{len(dwords)}I", *dwords)
    vals = list(struct.unpack(f"<{len(dwords) * 2}e", raw))
    for v in vals:
        if not is_finite_f32(v):
            raise ValueError(f"Non-finite FP16 bias value encountered: {v}")
    return vals


def pack_fsr4p501(
    preset_id: int,
    flags: int,
    pass_metas: List[dict],
    p0_fp16: bytes,
    i8_weights: bytes,
    biases_f32: bytes,
) -> bytes:
    if len(pass_metas) != PASS_COUNT:
        raise ValueError(f"Expected {PASS_COUNT} passes, got {len(pass_metas)}")
    if len(p0_fp16) != P0_FP16_BYTES:
        raise ValueError(f"P0 FP16 weights must be {P0_FP16_BYTES} B, got {len(p0_fp16)} B")
    if len(i8_weights) != I8_WEIGHTS_BYTES:
        raise ValueError(f"INT8 weights must be {I8_WEIGHTS_BYTES} B, got {len(i8_weights)} B")
    if len(biases_f32) != BIASES_F32_BYTES:
        raise ValueError(f"FP32 biases must be {BIASES_F32_BYTES} B, got {len(biases_f32)} B")

    table_chunks: List[bytes] = []
    for p, pm in enumerate(pass_metas):
        w_off = pm["w_off"]
        w_bytes = pm["w_bytes"]
        b_off = pm["b_off"]
        b_count = pm["b_count"]
        w_scale = pm["w_scale"]
        act_scale = pm["act_scale"]
        skip_scale = pm["skip_scale"]
        entry = struct.pack(
            PASS_FMT,
            p,
            pm["op_kind"],
            pm["c_in"],
            pm["c_out"],
            pm["groups"],
            pm["flags"],
            w_off[0], w_off[1], w_off[2], w_off[3],
            w_bytes[0], w_bytes[1], w_bytes[2], w_bytes[3],
            b_off[0], b_off[1], b_off[2], b_off[3],
            b_count[0], b_count[1], b_count[2], b_count[3],
            w_scale[0], w_scale[1], w_scale[2], w_scale[3],
            act_scale[0], act_scale[1], act_scale[2],
            act_scale[3], act_scale[4], act_scale[5],
            skip_scale,
            0, 0, 0,
        )
        table_chunks.append(entry)

    payload = b"".join(table_chunks) + p0_fp16 + i8_weights + biases_f32
    assert len(payload) == PACK_TOTAL_BYTES - PACK_HDR_BYTES
    checksum = fnv1a32(payload)

    hdr = struct.pack(
        HDR_FMT,
        MAGIC,
        VERSION,
        PASS_COUNT,
        preset_id,
        flags,
        PACK_TOTAL_BYTES,
        PASS_TABLE_OFF,
        PASS_TABLE_BYTES,
        P0_FP16_OFF,
        P0_FP16_BYTES,
        I8_WEIGHTS_OFF,
        I8_WEIGHTS_BYTES,
        BIASES_F32_OFF,
        BIASES_F32_BYTES,
        checksum,
    )
    blob = hdr + payload
    assert len(blob) == PACK_TOTAL_BYTES
    return blob


def validate_fsr4p501(blob: bytes) -> dict:
    if len(blob) != PACK_TOTAL_BYTES:
        raise ValueError(f"Expected {PACK_TOTAL_BYTES} B FSR4P501 pack, got {len(blob)} B")

    hdr = struct.unpack_from(HDR_FMT, blob, 0)
    (
        magic, version, pass_count, preset_id, flags, total_bytes,
        pt_off, pt_bytes, p0_off, p0_bytes, i8_off, i8_bytes,
        b_off, b_bytes, fnv_hdr,
    ) = hdr

    if magic != MAGIC:
        raise ValueError(f"Bad magic: {magic!r} (expected {MAGIC!r})")
    if version != VERSION or pass_count != PASS_COUNT or total_bytes != PACK_TOTAL_BYTES:
        raise ValueError(f"Unsupported header version/pass_count/size: v={version} p={pass_count} sz={total_bytes}")
    if preset_id not in PRESET_NAMES:
        raise ValueError(f"Invalid preset_id: {preset_id}")
    if (flags & ~HDR_FLAG_SYNTH) != 0:
        raise ValueError(f"Unknown header flags: 0x{flags:x}")
    if (
        pt_off != PASS_TABLE_OFF or pt_bytes != PASS_TABLE_BYTES
        or p0_off != P0_FP16_OFF or p0_bytes != P0_FP16_BYTES
        or i8_off != I8_WEIGHTS_OFF or i8_bytes != I8_WEIGHTS_BYTES
        or b_off != BIASES_F32_OFF or b_bytes != BIASES_F32_BYTES
    ):
        raise ValueError("Section offset/size table mismatch")

    fnv_calc = fnv1a32(blob[PACK_HDR_BYTES:])
    if fnv_calc != fnv_hdr:
        raise ValueError(f"FNV-1a checksum mismatch: header=0x{fnv_hdr:08x} actual=0x{fnv_calc:08x}")

    passes = []
    for p in range(PASS_COUNT):
        sp = PASS_SPECS[p]
        vals = struct.unpack_from(PASS_FMT, blob, PASS_TABLE_OFF + p * PASS_META_BYTES)
        p_idx, op_kind, c_in, c_out, groups, pflags = vals[0:6]
        w_off = vals[6:10]
        w_bytes = vals[10:14]
        boff = vals[14:18]
        b_count = vals[18:22]
        w_scale = vals[22:26]
        act_scale = vals[26:32]
        skip_scale = vals[32]

        if p_idx != p or op_kind != sp[0] or c_in != sp[1] or c_out != sp[2] or groups != sp[3] or pflags != sp[4]:
            raise ValueError(f"Pass {p} topology mismatch")
        if tuple(w_bytes) != sp[5] or tuple(b_count) != sp[6]:
            raise ValueError(f"Pass {p} weight/bias sizes mismatch")

        w_sec = P0_FP16_BYTES if p == 0 else I8_WEIGHTS_BYTES
        for k in range(4):
            if w_bytes[k] > 0:
                if (w_off[k] & 3) != 0 or w_off[k] > w_sec or w_bytes[k] > w_sec - w_off[k]:
                    raise ValueError(f"Pass {p} w_off[{k}] out of bounds")
            if b_count[k] > 0:
                bb = b_count[k] * 4
                if (boff[k] & 3) != 0 or boff[k] > BIASES_F32_BYTES or bb > BIASES_F32_BYTES - boff[k]:
                    raise ValueError(f"Pass {p} b_off[{k}] out of bounds")
        for k in range(sp[7]):
            if not is_valid_pos_scale(w_scale[k]):
                raise ValueError(f"Pass {p} invalid w_scale[{k}]={w_scale[k]}")
        for k in range(sp[8]):
            if not is_valid_pos_scale(act_scale[k]):
                raise ValueError(f"Pass {p} invalid act_scale[{k}]={act_scale[k]}")
        if sp[9] and not is_valid_pos_scale(skip_scale):
            raise ValueError(f"Pass {p} invalid skip_scale={skip_scale}")

        passes.append({
            "pass_idx": p_idx,
            "op_kind": op_kind,
            "c_in": c_in,
            "c_out": c_out,
            "groups": groups,
            "flags": pflags,
            "w_scale": w_scale[:sp[7]],
            "act_scale": act_scale[:sp[8]],
            "skip_scale": skip_scale if sp[9] else 0.0,
        })

    biases = struct.unpack_from(f"<{BIASES_F32_BYTES // 4}f", blob, BIASES_F32_OFF)
    for idx, bf in enumerate(biases):
        if not is_finite_f32(bf):
            raise ValueError(f"Non-finite FP32 bias at index {idx}: {bf}")

    return {
        "version": version,
        "pass_count": pass_count,
        "preset_id": preset_id,
        "preset_name": PRESET_NAMES[preset_id],
        "flags": flags,
        "total_bytes": total_bytes,
        "payload_fnv1a": fnv_hdr,
        "passes": passes,
    }


def build_synth_pack() -> bytes:
    """Generates a deterministic, zero-AMD-data synthetic FSR4P501 pack for CI/tests."""
    p0_fp16 = bytearray(P0_FP16_BYTES)
    for i in range(P0_FP16_BYTES // 2):
        # Small deterministic binary16 weights (+1/128, -1/128, 0)
        h = 0x2000 if (i % 7) == 0 else (0xA000 if (i % 11) == 0 else 0x0000)
        struct.pack_into("<H", p0_fp16, i * 2, h)

    i8_weights = bytearray(I8_WEIGHTS_BYTES)
    for i in range(I8_WEIGHTS_BYTES):
        v = ((i * 29 + 13) % 17) - 8
        i8_weights[i] = v & 0xFF

    biases_f32 = bytearray(BIASES_F32_BYTES)
    for i in range(BIASES_F32_BYTES // 4):
        v = float((i % 9) - 4) * 0.0025
        struct.pack_into("<f", biases_f32, i * 4, v)

    pass_metas = []
    i8_cursor = 0
    b_cursor = 0
    for p, sp in enumerate(PASS_SPECS):
        op_kind, c_in, c_out, groups, pflags, wb, bc, wsn, asn, has_skip = sp
        w_off = [0, 0, 0, 0]
        b_off = [0, 0, 0, 0]
        w_scale = [0.0, 0.0, 0.0, 0.0]
        act_scale = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        for k in range(4):
            if wb[k] > 0:
                if p == 0:
                    w_off[k] = 0
                else:
                    w_off[k] = i8_cursor
                    i8_cursor += wb[k]
            if bc[k] > 0:
                b_off[k] = b_cursor
                b_cursor += bc[k] * 4
        for k in range(wsn):
            w_scale[k] = 0.004 + 0.0005 * float(k)
        for k in range(asn):
            act_scale[k] = 0.015 + 0.002 * float(k)
        skip_scale = 0.020 if has_skip else 0.0

        pass_metas.append({
            "op_kind": op_kind,
            "c_in": c_in,
            "c_out": c_out,
            "groups": groups,
            "flags": pflags,
            "w_off": w_off,
            "w_bytes": list(wb),
            "b_off": b_off,
            "b_count": list(bc),
            "w_scale": w_scale,
            "act_scale": act_scale,
            "skip_scale": skip_scale,
        })

    assert i8_cursor == I8_WEIGHTS_BYTES
    assert b_cursor == BIASES_F32_BYTES
    return pack_fsr4p501(
        preset_id=0xFF,
        flags=HDR_FLAG_SYNTH,
        pass_metas=pass_metas,
        p0_fp16=bytes(p0_fp16),
        i8_weights=bytes(i8_weights),
        biases_f32=bytes(biases_f32),
    )


def detect_preset_id(hlsl_text: str, hlsl_path: Path, fsr4_dir: Path, override: Optional[str]) -> int:
    if override:
        key = override.strip().lower().replace("-", "_")
        if key not in PRESET_IDS:
            raise ValueError(f"Unknown --preset '{override}' (valid: quality, balanced, performance, native, drs, ultra_perf)")
        return PRESET_IDS[key]

    candidates = [hlsl_text[:512], hlsl_path.name, fsr4_dir.name]
    joined = " ".join(candidates).lower()
    if "ultraperf" in joined or "ultra_perf" in joined or "ultra-perf" in joined:
        return PRESET_IDS["ultra_perf"]
    if "balanced" in joined:
        return PRESET_IDS["balanced"]
    if "performance" in joined or "perf" in joined:
        return PRESET_IDS["performance"]
    if "native" in joined:
        return PRESET_IDS["native"]
    if "drs" in joined:
        return PRESET_IDS["drs"]
    return PRESET_IDS["quality"]


def find_hlsl_and_initializers(
    fsr4_dir: Path,
    hlsl_override: Optional[Path],
    init_override: Optional[Path],
) -> Tuple[Path, Path]:
    hlsl_path: Optional[Path] = hlsl_override
    if hlsl_path is None:
        preferred = [
            "passes_1080.hlsl",
            "passes_2160.hlsl",
            "quality_passes_1080.hlsl",
            "quality_passes_2160.hlsl",
            "balanced_passes_1080.hlsl",
            "performance_passes_1080.hlsl",
            "drs_passes_1080.hlsl",
            "native_passes_1080.hlsl",
            "fsr4_model_v07_i8.hlsl",
        ]
        for name in preferred:
            cand = fsr4_dir / name
            if cand.is_file():
                txt = cand.read_text(encoding="utf-8", errors="ignore")
                if "#ifdef MLSR_PASS_0" in txt and "#ifdef MLSR_PASS_13" in txt:
                    hlsl_path = cand
                    break
        if hlsl_path is None:
            for cand in sorted(fsr4_dir.rglob("*.hlsl")):
                txt = cand.read_text(encoding="utf-8", errors="ignore")
                if "#ifdef MLSR_PASS_0" in txt and "#ifdef MLSR_PASS_13" in txt:
                    hlsl_path = cand
                    break
    if hlsl_path is None or not hlsl_path.is_file():
        raise FileNotFoundError(
            f"No AMD FSR 4 INT8 passes HLSL (containing MLSR_PASS_0..13) found in {fsr4_dir}"
        )

    init_path: Optional[Path] = init_override
    if init_path is None:
        for cand in (
            hlsl_path.parent / "initializers.bin",
            fsr4_dir / "initializers.bin",
        ):
            if cand.is_file():
                init_path = cand
                break
        if init_path is None:
            hits = sorted(fsr4_dir.rglob("initializers.bin"))
            if hits:
                init_path = hits[0]
    if init_path is None or not init_path.is_file():
        raise FileNotFoundError(
            f"initializers.bin (89,216 B) not found in {fsr4_dir}. Pass --initializers <path> if stored elsewhere."
        )
    return hlsl_path, init_path


def _parse_embedded_arrays(block: str) -> Dict[str, List[int]]:
    arrays: Dict[str, List[int]] = {}
    pat = re.compile(r"static\s+const\s+uint\s+(\w+)\s*\[\s*(\d+)\s*\]\s*=\s*\{(.*?)\};", re.S)
    for m in pat.finditer(block):
        name = m.group(1)
        count = int(m.group(2))
        body = re.sub(r"//[^\n]*", "", m.group(3))
        vals = [int(tok, 0) & 0xFFFFFFFF for tok in re.findall(r"0x[0-9a-fA-F]+|\d+", body)]
        if len(vals) != count:
            raise ValueError(f"Array {name} declared [{count}] dwords but parsed {len(vals)}")
        arrays[name] = vals
    return arrays


def _parse_pass_block(p: int, block: str, init_bytes: bytes) -> dict:
    sp = PASS_SPECS[p]
    op_kind, c_in, c_out, groups, pflags, exp_wb, exp_bc, exp_wsn, exp_asn, has_skip = sp

    arrays = _parse_embedded_arrays(block)

    # Map storage var -> embedded array name or InitializerBuffer
    const_storage: Dict[str, str] = {}
    for m in re.finditer(r"ConstantBufferStorage<\s*\d+\s*>\s+(\w+)\s*=\s*\{\s*(\w+)\s*\}\s*;", block):
        const_storage[m.group(1)] = m.group(2)

    init_storage = set(
        re.findall(r"BufferStorage\s+(\w+)\s*=\s*\{\s*InitializerBuffer\s*\}\s*;", block)
    )

    # Scalar quantizationScale_slice_* declarations
    named_scales: Dict[str, float] = {}
    for m in re.finditer(r"const\s+float\s+(quantizationScale_\w+)\s*=\s*([0-9eE.+-]+)\s*;", block):
        named_scales[m.group(1)] = float(m.group(2))

    # QuantizedTensor3i8_NHWC variables -> quantizationScale
    tensor3_scales: Dict[str, float] = {}
    t3_pat = re.compile(r"QuantizedTensor3i8_NHWC<[^>]+>\s+(\w+)\s*=\s*\{(.*?)\}\s*;", re.S)
    for m in t3_pat.finditer(block):
        tname = m.group(1)
        tbody = m.group(2)
        m_ref = re.search(r"(quantizationScale_\w+)", tbody)
        if m_ref and m_ref.group(1) in named_scales:
            tensor3_scales[tname] = named_scales[m_ref.group(1)]
            continue
        # Multi-line format: float right before storage_<name>
        m_lit = re.search(r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*,\s*storage_", tbody)
        if m_lit:
            tensor3_scales[tname] = float(m_lit.group(1))

    # Tensor4h_NHWC (P0 FP16 weight)
    p0_weight_bytes: Optional[bytes] = None
    if p == 0:
        m4h = re.search(r"Tensor4h_NHWC<.+?>\s+(\w+)\s*=\s*\{(.*?)\}\s*;", block, re.S)
        if not m4h:
            raise ValueError("Pass 0: missing Tensor4h_NHWC weight declaration")
        m_st = re.search(r"(storage_\w+)\s*$", m4h.group(2).strip())
        if not m_st or m_st.group(1) not in const_storage:
            raise ValueError("Pass 0: missing ConstantBufferStorage for P0 weight")
        arr_name = const_storage[m_st.group(1)]
        dwords = arrays[arr_name]
        if len(dwords) * 4 != P0_FP16_BYTES:
            raise ValueError(f"Pass 0: weight size {len(dwords)*4} != {P0_FP16_BYTES}")
        p0_weight_bytes = struct.pack(f"<{len(dwords)}I", *dwords)

    # QuantizedTensor4i8_(NHWC|HWCN) weight tensors (in declaration order = w0..w3)
    w_tensors: List[Tuple[str, bytes, float]] = []
    t4_pat = re.compile(r"QuantizedTensor4i8_(NHWC|HWCN)<.+?>\s+(\w+)\s*=\s*\{(.*?)\}\s*;", re.S)
    for m in t4_pat.finditer(block):
        tname = m.group(2)
        tbody = m.group(3)
        m_sz = re.search(r"uint4\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*//\s*storageSize", tbody)
        m_off = re.search(r"(\d+)\s*,\s*//\s*threadGroupStorageByteOffset", tbody)
        m_sc = re.search(r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*,\s*(storage_\w+)", tbody)
        if not (m_sz and m_off and m_sc):
            raise ValueError(f"Pass {p}: failed parsing QuantizedTensor4i8 {tname}")
        sz = int(m_sz.group(1)) * int(m_sz.group(2)) * int(m_sz.group(3)) * int(m_sz.group(4))
        byte_off = int(m_off.group(1))
        w_scale = float(m_sc.group(1))
        st_name = m_sc.group(2)
        if st_name in const_storage:
            dwords = arrays[const_storage[st_name]]
            raw = struct.pack(f"<{len(dwords)}I", *dwords)
            if len(raw) != sz:
                raise ValueError(f"Pass {p}: embedded weight {tname} size {len(raw)} != {sz}")
        elif st_name in init_storage:
            if byte_off + sz > len(init_bytes):
                raise ValueError(
                    f"Pass {p}: InitializerBuffer slice [{byte_off}..{byte_off+sz}) exceeds initializers.bin ({len(init_bytes)} B)"
                )
            raw = init_bytes[byte_off : byte_off + sz]
        else:
            raise ValueError(f"Pass {p}: unknown storage {st_name} for {tname}")
        w_tensors.append((tname, raw, w_scale))

    # Tensor1h bias tensors (in declaration order = b0..b3)
    b_tensors: List[Tuple[str, List[float]]] = []
    t1_pat = re.compile(r"Tensor1h<.+?>\s+(\w+)\s*=\s*\{(.*?)\}\s*;", re.S)
    for m in t1_pat.finditer(block):
        tname = m.group(1)
        tbody = m.group(2)
        m_st = re.search(r"(storage_\w+)\s*$", tbody.strip())
        if not m_st or m_st.group(1) not in const_storage:
            raise ValueError(f"Pass {p}: unknown bias storage for {tname}")
        dwords = arrays[const_storage[m_st.group(1)]]
        b_tensors.append((tname, unpack_fp16_dwords_to_f32(dwords)))

    # Validate weight & bias tensor counts and byte sizes against canonical spec
    exp_w_n = sum(1 for x in exp_wb if x > 0) if p > 0 else 0
    exp_b_n = sum(1 for x in exp_bc if x > 0)
    if len(w_tensors) != exp_w_n:
        raise ValueError(f"Pass {p}: expected {exp_w_n} INT8 weight tensors, parsed {len(w_tensors)}")
    if len(b_tensors) != exp_b_n:
        raise ValueError(f"Pass {p}: expected {exp_b_n} bias tensors, parsed {len(b_tensors)}")
    for k, (tn, raw, _) in enumerate(w_tensors):
        if len(raw) != exp_wb[k]:
            raise ValueError(f"Pass {p}: weight[{k}] ({tn}) size {len(raw)} != expected {exp_wb[k]}")
    for k, (tn, bvals) in enumerate(b_tensors):
        if len(bvals) != exp_bc[k]:
            raise ValueError(f"Pass {p}: bias[{k}] ({tn}) count {len(bvals)} != expected {exp_bc[k]}")

    # Parse operator call for activation scales and tensor references
    call_pat = re.compile(
        r"^\s*(Conv2D_k2s2b|ConvNextBlock|FusedConv2D_k2s2b_QuantizedOutput|FasterNetBlock|FNB_CT2D_ADD|CNB_CT2D)"
        r"(?:\s*<[^>]+>)?\s*\(([^;]+)\)\s*;",
        re.M,
    )
    mc = call_pat.search(block)
    if not mc:
        raise ValueError(f"Pass {p}: operator invocation not found")
    op_call_name = mc.group(1)
    args = [a.strip() for a in mc.group(2).split(",")]

    float_args: List[float] = []
    ident_args: List[str] = []
    for a in args:
        if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[fF]?", a):
            float_args.append(float(a.rstrip("fF")))
        else:
            ident_args.append(a)

    act_scale = [0.0] * 6
    skip_scale = 0.0

    if op_kind == OP_PRE:
        if op_call_name != "Conv2D_k2s2b":
            raise ValueError(f"Pass {p}: expected Conv2D_k2s2b, got {op_call_name}")
        out_t = ident_args[3]
        act_scale[0] = tensor3_scales[out_t]

    elif op_kind == OP_CNB:
        if op_call_name != "ConvNextBlock" or len(float_args) != 4:
            raise ValueError(f"Pass {p}: expected ConvNextBlock(4 floats, ...), got {op_call_name}({len(float_args)} floats)")
        rcpr0, s1_in, rcpr1, s2_in = float_args
        if abs(rcpr0 * s1_in - 1.0) > 1e-3 or abs(rcpr1 * s2_in - 1.0) > 1e-3:
            raise ValueError(f"Pass {p}: CNB reciprocal scale consistency failed")
        in_t = ident_args[0]
        out_t = ident_args[7]
        act_scale[0] = tensor3_scales[in_t]
        act_scale[1] = s1_in
        act_scale[2] = s2_in
        act_scale[3] = tensor3_scales[out_t]

    elif op_kind == OP_CONV2S2:
        if op_call_name != "FusedConv2D_k2s2b_QuantizedOutput" or len(float_args) != 2:
            raise ValueError(f"Pass {p}: expected FusedConv2D_k2s2b_QuantizedOutput(2 floats, ...)")
        in_t = ident_args[0]
        act_scale[0] = tensor3_scales[in_t]
        act_scale[1] = float_args[0]
        act_scale[2] = float_args[1]

    elif op_kind == OP_FNB:
        if op_call_name != "FasterNetBlock":
            raise ValueError(f"Pass {p}: expected FasterNetBlock, got {op_call_name}")
        if len(float_args) == 5:
            act_scale[0:5] = float_args[0:5]
        elif len(float_args) == 3:
            out_t = ident_args[7]
            out_s = tensor3_scales[out_t]
            act_scale[0:3] = float_args[0:3]
            act_scale[3] = out_s
            act_scale[4] = out_s
        else:
            raise ValueError(f"Pass {p}: unexpected FasterNetBlock float arg count {len(float_args)}")

    elif op_kind == OP_FNB_CT2D:
        if op_call_name != "FNB_CT2D_ADD":
            raise ValueError(f"Pass {p}: expected FNB_CT2D_ADD, got {op_call_name}")
        skip_t = ident_args[1]
        skip_scale = tensor3_scales[skip_t]
        if len(float_args) == 6:
            act_scale[0:6] = float_args[0:6]
        elif len(float_args) == 4:
            out_t = ident_args[10]
            out_s = tensor3_scales[out_t]
            act_scale[0:4] = float_args[0:4]
            act_scale[4] = out_s
            act_scale[5] = out_s
        else:
            raise ValueError(f"Pass {p}: unexpected FNB_CT2D_ADD float arg count {len(float_args)}")

    elif op_kind == OP_POST:
        if op_call_name != "CNB_CT2D" or len(float_args) != 5:
            raise ValueError(f"Pass {p}: expected CNB_CT2D(5 floats, ...), got {op_call_name}({len(float_args)} floats)")
        rcpr0, s1_in, rcpr1, s2_in, cnb_out_s = float_args
        if abs(rcpr0 * s1_in - 1.0) > 1e-3 or abs(rcpr1 * s2_in - 1.0) > 1e-3:
            raise ValueError(f"Pass {p}: POST reciprocal scale consistency failed")
        in_t = ident_args[0]
        act_scale[0] = tensor3_scales[in_t]
        act_scale[1] = s1_in
        act_scale[2] = s2_in
        act_scale[3] = cnb_out_s

    w_scale = [0.0] * 4
    for k, (_, _, ws) in enumerate(w_tensors):
        w_scale[k] = ws

    return {
        "p0_weight": p0_weight_bytes,
        "w_raw": [raw for _, raw, _ in w_tensors],
        "b_vals": [bv for _, bv in b_tensors],
        "w_scale": w_scale,
        "act_scale": act_scale,
        "skip_scale": skip_scale,
    }


def pack_from_fsr4_dir(
    fsr4_dir: Path,
    hlsl_override: Optional[Path] = None,
    init_override: Optional[Path] = None,
    preset_override: Optional[str] = None,
) -> Tuple[bytes, int, Path, Path]:
    hlsl_path, init_path = find_hlsl_and_initializers(fsr4_dir, hlsl_override, init_override)
    hlsl_text = hlsl_path.read_text(encoding="utf-8", errors="ignore")
    init_bytes = init_path.read_bytes()
    preset_id = detect_preset_id(hlsl_text, hlsl_path, fsr4_dir, preset_override)

    p0_fp16 = b""
    i8_chunks: List[bytes] = []
    bias_chunks: List[bytes] = []
    pass_metas: List[dict] = []
    i8_cursor = 0
    b_cursor = 0

    for p in range(PASS_COUNT):
        m = re.search(rf"#ifdef\s+MLSR_PASS_{p}\b(.*?)#endif\s*//\s*#ifdef\s+MLSR_PASS_{p}\b", hlsl_text, re.S)
        if not m:
            raise ValueError(f"Missing #ifdef MLSR_PASS_{p} section in {hlsl_path}")
        parsed = _parse_pass_block(p, m.group(1), init_bytes)
        sp = PASS_SPECS[p]
        op_kind, c_in, c_out, groups, pflags, wb, bc, _, _, _ = sp

        w_off = [0, 0, 0, 0]
        b_off = [0, 0, 0, 0]

        if p == 0:
            assert parsed["p0_weight"] is not None
            p0_fp16 = parsed["p0_weight"]
            w_off[0] = 0
        else:
            for k, raw in enumerate(parsed["w_raw"]):
                w_off[k] = i8_cursor
                i8_chunks.append(raw)
                i8_cursor += len(raw)

        for k, bvals in enumerate(parsed["b_vals"]):
            b_off[k] = b_cursor
            bias_chunks.append(struct.pack(f"<{len(bvals)}f", *bvals))
            b_cursor += len(bvals) * 4

        pass_metas.append({
            "op_kind": op_kind,
            "c_in": c_in,
            "c_out": c_out,
            "groups": groups,
            "flags": pflags,
            "w_off": w_off,
            "w_bytes": list(wb),
            "b_off": b_off,
            "b_count": list(bc),
            "w_scale": parsed["w_scale"],
            "act_scale": parsed["act_scale"],
            "skip_scale": parsed["skip_scale"],
        })

    blob = pack_fsr4p501(
        preset_id=preset_id,
        flags=0,
        pass_metas=pass_metas,
        p0_fp16=p0_fp16,
        i8_weights=b"".join(i8_chunks),
        biases_f32=b"".join(bias_chunks),
    )
    validate_fsr4p501(blob)
    return blob, preset_id, hlsl_path, init_path


def write_pack_dir(out_dir: Path, blob: bytes, preset_id: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pname = PRESET_NAMES.get(preset_id, "custom")
    (out_dir / "weights.bin").write_bytes(blob)
    manifest = (
        "# Prism5 Clean-Room BYO AMD FSR 4 INT8 Pack (FSR4P501)\n"
        "manifest_version = 2\n"
        "arch_tag = fsr4_i8\n"
        f"name = FSR 4 INT8 ({pname})\n"
        "require_fp16 = 0\n"
        "weight0 = weights.bin\n"
    )
    (out_dir / "manifest.ini").write_text(manifest, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Pack user-supplied AMD FSR 4 INT8 (fsr4_model_v07_i8) files into Prism5 FSR4P501 format."
    )
    ap.add_argument("--fsr4-dir", type=Path, help="Path to locally obtained AMD FSR 4 INT8 model directory")
    ap.add_argument("--hlsl", type=Path, help="Optional explicit path to passes_1080.hlsl / passes_2160.hlsl")
    ap.add_argument("--initializers", type=Path, help="Optional explicit path to initializers.bin (89,216 B)")
    ap.add_argument("--preset", type=str, help="Override preset tag (quality/balanced/performance/native/drs/ultra_perf)")
    ap.add_argument("--out", type=Path, help="Output pack directory (writes weights.bin + manifest.ini)")
    ap.add_argument("--synth", action="store_true", help="Build a deterministic zero-AMD-data synthetic pack (for CI/tests)")
    ap.add_argument("--dry-run", action="store_true", help="Validate & roundtrip in a temporary directory without leaving files")
    ap.add_argument("--inspect", type=Path, help="Inspect and validate an existing FSR4P501 weights.bin")
    args = ap.parse_args()

    if args.inspect:
        blob = args.inspect.read_bytes()
        info = validate_fsr4p501(blob)
        print(
            f"[OK] {args.inspect}: FSR4P501 v{info['version']} preset={info['preset_name']} "
            f"passes={info['pass_count']} size={info['total_bytes']} B "
            f"fnv1a=0x{info['payload_fnv1a']:08x} synth={bool(info['flags'] & HDR_FLAG_SYNTH)}"
        )
        for pm in info["passes"]:
            opn = OP_NAMES[pm["op_kind"]]
            print(
                f"  P{pm['pass_idx']:02d} {opn:8s} {pm['c_in']:2d}->{pm['c_out']:2d} G={pm['groups']} "
                f"act_s0={pm['act_scale'][0]:.6f}"
                + (f" skip_s={pm['skip_scale']:.6f}" if pm["skip_scale"] > 0.0 else "")
            )
        return 0

    if args.synth:
        blob = build_synth_pack()
        info = validate_fsr4p501(blob)
        preset_id = info["preset_id"]
        src_desc = "synthetic (zero AMD data)"
    elif args.fsr4_dir:
        blob, preset_id, hlsl_path, init_path = pack_from_fsr4_dir(
            args.fsr4_dir, args.hlsl, args.initializers, args.preset
        )
        info = validate_fsr4p501(blob)
        src_desc = f"{hlsl_path.name} + {init_path.name}"
    else:
        ap.error("Specify one of --fsr4-dir <dir>, --synth, or --inspect <weights.bin>")

    if args.dry_run:
        with tempfile.TemporaryDirectory(prefix="prism5_fsr4_dry_") as td:
            out_dir = Path(td)
            write_pack_dir(out_dir, blob, preset_id)
            re_info = validate_fsr4p501((out_dir / "weights.bin").read_bytes())
            assert re_info["payload_fnv1a"] == info["payload_fnv1a"]
        print(
            f"[DRY-RUN PASS] FSR4P501 ({src_desc}) preset={info['preset_name']} "
            f"size={info['total_bytes']} B fnv1a=0x{info['payload_fnv1a']:08x}"
        )
        return 0

    if not args.out:
        ap.error("Specify --out <dir> (or pass --dry-run)")

    write_pack_dir(args.out, blob, preset_id)
    print(
        f"[OK] Wrote {args.out / 'weights.bin'} ({len(blob)} B) + manifest.ini "
        f"[preset={info['preset_name']}, fnv1a=0x{info['payload_fnv1a']:08x}, src={src_desc}]"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
