#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 countervolts and the d4r contributors
# Copyright (C) 2026 HSgod & Prism5 Contributors
#
# Clean-room offline PC BYO weight & manifest packer for Prism5 Custom ML v2.
# Supports both Wave32 SW-MMA compute graphs (Preset E / Swin K) and the
# countervolts/d4r Preset K RDNA2 Vulkan 1.1 engine (D4RK0002 -> D4RKP501).
# Contains ZERO proprietary NVIDIA code, headers, weights, or LUT tables.
#
# Users run this locally on their own PC against their own legally obtained
# model weights (exported .safetensors, .npy directory, raw FP16 dump, or
# local PE/DLL weight inspection) to build a ready-to-copy folder:
#   /data/prism5/backends/<dlss_e|dlss_k>/
#     ├── manifest.ini   (manifest_version = 2)
#     └── weights.bin    (packed little-endian IEEE-754 FP16 SSBO)
#
# Use --dry-run (with --preset e or --preset k) to validate the generated
# manifest and packed FP16 binary layout without any external model file.

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Contract constants (must match include/opti_backend.h Custom ML v2 ABI)
# ---------------------------------------------------------------------------
OPTI_ML_MANIFEST_V1 = 1
OPTI_ML_MANIFEST_V2 = 2
OPTI_ML_MAX_KERNELS = 16
OPTI_ML_MAX_STEPS = 128
OPTI_ML_MAX_WEIGHTS = 8
OPTI_ML_MAX_WEIGHT_BYTES = 32 << 20   # 32 MiB
OPTI_ML_MAX_SPV_BYTES = 4 << 20       # 4 MiB
OPTI_ML_MAX_MANIFEST_BYTES = 256 << 10 # 256 KiB
OPTI_ML_MAX_SCRATCH_BYTES = 128 << 20 # 128 MiB
OPTI_ML_OFFSET_NONE = 0xFFFFFFFF
SPIRV_MAGIC = 0x07230203

KNOWN_BUILTIN_KERNELS = {
    "opti_ml_conv1x1": "conv1x1",
    "opti_ml_conv3x3": "conv3x3",
    "opti_ml_swin_attn": "swin",
    "opti_ml_dfn_reconstruct": "dfn",
    "opti_d4rk_input": "d4rk",
    "opti_d4rk_pre_post": "d4rk",
    "opti_d4rk_attn": "d4rk",
    "opti_d4rk_proj_mlp": "d4rk",
    "opti_d4rk_reconstruct": "d4rk",
    "opti_d4rk_finalize": "d4rk",
    "opti_d4rk_tokfeat": "d4rk",
    "opti_fsr31_upscale": "external",
    "opti_rcas": "external",
    "opti_exp": "external",
}

# countervolts/d4r Preset K container & layer constants (must match src/gpu/d4rk_engine.h)
D4RK_MAGIC = b"D4RK0002"
D4RK_PACK_MAGIC = b"D4RKP501"
D4RK_LAYERS = 11
D4RK_OFFSETS_PER_LAYER = 108
D4RK_OFFSETS_FILE_BYTES = 16 + D4RK_LAYERS * D4RK_OFFSETS_PER_LAYER * 4  # 4768 bytes
D4RK_LUT_1TBL_BYTES = 32768
D4RK_LUT_16TBL_BYTES = 524288
D4RK_PACK_HDR_BYTES = 32
D4RK_CHANNELS = (32, 64, 64, 96, 128, 160, 128, 96, 64, 64, 32)
D4RK_HEADS = (2, 2, 2, 4, 4, 8, 4, 4, 2, 2, 2)
D4RK_MERGED = (64, 64, 96, 128, 160)
D4RK_KERNELS = (
    "builtin:opti_d4rk_input",
    "builtin:opti_d4rk_pre_post",
    "builtin:opti_d4rk_attn",
    "builtin:opti_d4rk_proj_mlp",
    "builtin:opti_d4rk_reconstruct",
    "builtin:opti_d4rk_finalize",
    "builtin:opti_d4rk_tokfeat",
)

# OptiMlStepFlags bitmask (must match include/opti_backend.h)
FLAG_NONE = 0
FLAG_ACT_RELU = 1 << 0
FLAG_ACT_SILU = 1 << 1
FLAG_ACT_GELU = 1 << 2
FLAG_HAS_SKIP = 1 << 3
FLAG_STRIDE2 = 1 << 4
FLAG_UPSAMPLE2X = 1 << 5
FLAG_SRC_IMAGE = 1 << 6
FLAG_DST_OUTPUT = 1 << 7
FLAG_SWAP_SCRATCH = 1 << 8
FLAG_HEADS_4 = 1 << 9
FLAG_HEADS_8 = 1 << 10
FLAG_SHIFT_WIN = 1 << 11

# Built-in GPL-3.0 Wave32 SW-MMA SPIR-V kernels embedded in prism5.elf
KERNEL_CONV1X1 = "builtin:opti_ml_conv1x1"
KERNEL_CONV3X3 = "builtin:opti_ml_conv3x3"
KERNEL_SWIN_ATTN = "builtin:opti_ml_swin_attn"
KERNEL_DFN_RECON = "builtin:opti_ml_dfn_reconstruct"


@dataclass
class StepSpec:
    name: str
    kernel_idx: int
    kernel_kind: str  # "conv1x1", "conv3x3", "swin", "dfn"
    basis: str        # "render", "output", "fixed"
    div_x: int
    div_y: int
    tile_x: int
    tile_y: int
    gz: int
    c_in: int
    c_out: int
    src_off: int
    dst_off: int
    skip_off: int
    flags: int
    w_off: int = 0
    b_off: int = OPTI_ML_OFFSET_NONE
    w_elems: int = 0
    b_elems: int = 0


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def align_up(v: int, align: int) -> int:
    return ((v + align - 1) // align) * align


def float_to_f16_bits(val: float) -> int:
    """Convert a Python float to IEEE-754 binary16 uint16 using stdlib struct."""
    if math.isnan(val):
        return 0x0000
    if val > 65504.0:
        val = 65504.0
    elif val < -65504.0:
        val = -65504.0
    return struct.unpack("<H", struct.pack("<e", val))[0]


def bf16_bytes_to_f16_bytes(raw: bytes) -> bytes:
    """Convert raw little-endian bfloat16 bytes to IEEE-754 binary16 bytes."""
    count = len(raw) // 2
    out = bytearray(count * 2)
    for i in range(count):
        bf16 = struct.unpack_from("<H", raw, i * 2)[0]
        f32 = struct.unpack("<f", struct.pack("<I", bf16 << 16))[0]
        struct.pack_into("<H", out, i * 2, float_to_f16_bits(f32))
    return bytes(out)


def f32_bytes_to_f16_bytes(raw: bytes, big_endian: bool = False) -> bytes:
    """Convert raw float32 bytes to IEEE-754 binary16 little-endian bytes."""
    count = len(raw) // 4
    fmt = ">f" if big_endian else "<f"
    out = bytearray(count * 2)
    for i in range(count):
        f32 = struct.unpack_from(fmt, raw, i * 4)[0]
        struct.pack_into("<H", out, i * 2, float_to_f16_bits(f32))
    return bytes(out)


def load_safetensors_fp16(path: Path) -> Dict[str, bytes]:
    """Pure-stdlib SafeTensors reader returning each tensor as little-endian FP16 bytes."""
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"{path}: truncated safetensors file")
    hdr_len = struct.unpack_from("<Q", data, 0)[0]
    if hdr_len == 0 or 8 + hdr_len > len(data):
        raise ValueError(f"{path}: invalid safetensors header length {hdr_len}")
    header = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
    base = 8 + hdr_len
    tensors: Dict[str, bytes] = {}
    for name, meta in header.items():
        if name == "__metadata__" or not isinstance(meta, dict):
            continue
        dtype = str(meta.get("dtype", "")).upper()
        offs = meta.get("data_offsets")
        if not isinstance(offs, list) or len(offs) != 2:
            continue
        start, end = int(offs[0]), int(offs[1])
        if start < 0 or end < start or base + end > len(data):
            raise ValueError(f"{path}: out-of-bounds tensor '{name}'")
        blob = data[base + start : base + end]
        if dtype == "F16":
            tensors[name] = blob
        elif dtype == "F32":
            tensors[name] = f32_bytes_to_f16_bytes(blob, big_endian=False)
        elif dtype == "BF16":
            tensors[name] = bf16_bytes_to_f16_bytes(blob)
    return tensors


def load_npy_fp16(path: Path) -> bytes:
    """Pure-stdlib NumPy .npy v1/v2 reader converting f16/f32 arrays to FP16 bytes."""
    data = path.read_bytes()
    if len(data) < 10 or data[:6] != b"\x93NUMPY":
        raise ValueError(f"{path}: invalid .npy magic")
    major, _minor = data[6], data[7]
    if major == 1:
        hdr_len = struct.unpack_from("<H", data, 8)[0]
        hdr_start = 10
    elif major in (2, 3):
        hdr_len = struct.unpack_from("<I", data, 8)[0]
        hdr_start = 12
    else:
        raise ValueError(f"{path}: unsupported .npy version {major}")
    hdr_str = data[hdr_start : hdr_start + hdr_len].decode("latin1")
    payload = data[hdr_start + hdr_len :]
    if "'<f2'" in hdr_str or '"<f2"' in hdr_str:
        return payload
    if "'<f4'" in hdr_str or '"<f4"' in hdr_str:
        return f32_bytes_to_f16_bytes(payload, big_endian=False)
    if "'>f4'" in hdr_str or '">f4"' in hdr_str:
        return f32_bytes_to_f16_bytes(payload, big_endian=True)
    raise ValueError(f"{path}: unsupported .npy dtype in header: {hdr_str.strip()}")


def load_npy_dir_fp16(directory: Path) -> Dict[str, bytes]:
    tensors: Dict[str, bytes] = {}
    for p in sorted(directory.glob("*.npy")):
        tensors[p.stem] = load_npy_fp16(p)
    return tensors


def inspect_local_pe_dll(path: Path) -> Tuple[Optional[bytes], str]:
    """
    Inspect a user-supplied local Windows PE/DLL (e.g., legally obtained
    nvngx_dlss.dll) for any uncompressed SafeTensors or raw FP16 weight payload.
    Never attempts DRM circumvention or uses proprietary vendor keys.
    """
    data = path.read_bytes()
    if len(data) < 0x100 or data[:2] != b"MZ":
        raise ValueError(f"{path}: not a valid Windows PE/DLL (missing MZ header)")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if pe_off + 24 > len(data) or data[pe_off : pe_off + 4] != b"PE\x00\x00":
        raise ValueError(f"{path}: invalid PE signature")
    num_sections = struct.unpack_from("<H", data, pe_off + 6)[0]
    opt_hdr_size = struct.unpack_from("<H", data, pe_off + 20)[0]
    sec_off = pe_off + 24 + opt_hdr_size
    sec_names: List[str] = []
    largest_rdata: Tuple[int, int] = (0, 0)
    for i in range(num_sections):
        off = sec_off + i * 40
        if off + 40 > len(data):
            break
        raw_name = data[off : off + 8].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        raw_size = struct.unpack_from("<I", data, off + 16)[0]
        raw_ptr = struct.unpack_from("<I", data, off + 20)[0]
        sec_names.append(f"{raw_name}({raw_size >> 10}KiB)")
        if raw_name in (".rdata", ".data", ".rsrc") and raw_size > largest_rdata[1]:
            if raw_ptr + raw_size <= len(data):
                largest_rdata = (raw_ptr, raw_size)

    # Check for any uncompressed embedded raw FP16 section marker (custom/open exports)
    marker = b"PRISM5_FP16_BLOB"
    pos = data.find(marker)
    if pos != -1 and pos + len(marker) + 8 <= len(data):
        blob_len = struct.unpack_from("<Q", data, pos + len(marker))[0]
        start = pos + len(marker) + 8
        if start + blob_len <= len(data):
            return data[start : start + blob_len], f"extracted embedded FP16 blob ({blob_len} B)"

    summary = ", ".join(sec_names[:8])
    return None, (
        f"Valid PE/DLL ({len(data) >> 10} KiB; sections: {summary}). "
        "Retail vendor DLL weights are stored in a vendor-specific compressed container "
        "which this clean-room GPL-3.0 tool does not decrypt. Export your model weights "
        "to .safetensors, .npy, or raw FP16 and pass --safetensors / --npy-dir / --raw-fp16, "
        "or use --dry-run to verify the graph layout."
    )


def step_weight_bias_elems(step: StepSpec) -> Tuple[int, int]:
    """Return (weight_fp16_elems, bias_fp16_elems) for a graph step."""
    if step.kernel_kind == "conv1x1":
        return step.c_out * step.c_in, step.c_out
    if step.kernel_kind == "conv3x3":
        return step.c_out * step.c_in * 9, step.c_out
    if step.kernel_kind == "swin":
        c = step.c_in
        # QKV (3*C*C) + OutProj (C*C) weights; LayerNorm(2*C) + QKV/Out bias(4*C)
        return 4 * c * c, 6 * c
    if step.kernel_kind == "dfn":
        return step.c_in * step.c_out, step.c_out
    raise ValueError(f"unknown kernel kind: {step.kernel_kind}")


def tensor_words(w: int, h: int, channels: int) -> int:
    """Size of a packed FP16x2 tensor in uint32 (4-byte) words."""
    return w * h * ceil_div(channels, 2)


def build_preset_e_graph(max_render_w: int, max_render_h: int) -> Tuple[str, List[str], List[StepSpec], int]:
    """
    Preset E (arch_tag = cnn_e): 4-level U-Net CNN + 10-param anisotropic DFN
    reconstruction. Targets ~4-9 ms on PS5 Base RDNA2 via Wave32 SW-MMA.
    """
    kernels = [KERNEL_CONV1X1, KERNEL_CONV3X3, KERNEL_DFN_RECON]
    w1, h1 = max_render_w, max_render_h
    w2, h2 = ceil_div(w1, 2), ceil_div(h1, 2)
    w4, h4 = ceil_div(w1, 4), ceil_div(h1, 4)
    w8, h8 = ceil_div(w1, 8), ceil_div(h1, 8)

    # Liveness-packed scratch layout in uint32 (packed FP16x2) words:
    #   scratch_a holds live skips without overlapping active outputs:
    #     [0 .. s0_end)        : S0 (/1, 16ch) live until dec0_refine
    #     [s0_end .. s1_end)   : S1 (/2, 32ch) live until dec1_pw; reused by dec0 (/1) once dead
    #     [s1_end .. s2_end)   : S2 (/4, 48ch) live until dec2_pw; reused by dec1 (/2) once dead
    #     [s2_end .. bot_end)  : bottleneck (/8) + dec2 (/4) workspace
    s0_off = 0
    s0_words = align_up(tensor_words(w1, h1, 16), 64)
    s1_off = s0_off + s0_words
    s1_words = align_up(tensor_words(w2, h2, 32), 64)
    s2_off = s1_off + s1_words
    s2_words = align_up(tensor_words(w4, h4, 48), 64)
    bot_off = s2_off + s2_words
    bot_words = align_up(max(tensor_words(w8, h8, 64), tensor_words(w4, h4, 48)), 64)
    dec1_work_off = s2_off
    dec0_work_off = s1_off
    scratch_words = max(
        bot_off + bot_words,
        dec1_work_off + s1_words,
        dec0_work_off + s0_words,
    )
    scratch_bytes = align_up(scratch_words * 4, 4096)

    # Shorthand:
    #   SWAP_SCRATCH=0 -> reads scratch_a, writes scratch_b
    #   SWAP_SCRATCH=1 -> reads scratch_b, writes scratch_a
    steps: List[StepSpec] = [
        # Stem (/1): read Color+Depth+MV+Hist -> scratch_b[0] -> scratch_a[S0]
        StepSpec("stem_conv3x3", 1, "conv3x3", "render", 1, 1, 8, 8, 1,
                 12, 16, 0, 0, OPTI_ML_OFFSET_NONE,
                 FLAG_SRC_IMAGE | FLAG_ACT_SILU),
        StepSpec("stem_pw", 0, "conv1x1", "render", 1, 1, 8, 8, 1,
                 16, 16, 0, s0_off, OPTI_ML_OFFSET_NONE,
                 FLAG_SWAP_SCRATCH | FLAG_ACT_SILU),

        # Encoder Stage 1 (/2): scratch_a[S0] -> scratch_b[0] -> scratch_a[S1]
        StepSpec("enc1_down", 1, "conv3x3", "render", 2, 2, 8, 8, 1,
                 16, 32, s0_off, 0, OPTI_ML_OFFSET_NONE,
                 FLAG_STRIDE2 | FLAG_ACT_SILU),
        StepSpec("enc1_conv3x3", 1, "conv3x3", "render", 2, 2, 8, 8, 1,
                 32, 32, 0, s1_off, OPTI_ML_OFFSET_NONE,
                 FLAG_SWAP_SCRATCH | FLAG_ACT_SILU),
        StepSpec("enc1_pw_res", 0, "conv1x1", "render", 2, 2, 8, 8, 1,
                 32, 32, s1_off, 0, OPTI_ML_OFFSET_NONE,
                 FLAG_ACT_SILU),
        StepSpec("enc1_save_s1", 0, "conv1x1", "render", 2, 2, 8, 8, 1,
                 32, 32, 0, s1_off, OPTI_ML_OFFSET_NONE,
                 FLAG_SWAP_SCRATCH | FLAG_ACT_SILU),

        # Encoder Stage 2 (/4): scratch_a[S1] -> scratch_b[0] -> scratch_a[S2]
        StepSpec("enc2_down", 1, "conv3x3", "render", 4, 4, 8, 8, 1,
                 32, 48, s1_off, 0, OPTI_ML_OFFSET_NONE,
                 FLAG_STRIDE2 | FLAG_ACT_SILU),
        StepSpec("enc2_conv3x3", 1, "conv3x3", "render", 4, 4, 8, 8, 1,
                 48, 48, 0, s2_off, OPTI_ML_OFFSET_NONE,
                 FLAG_SWAP_SCRATCH | FLAG_ACT_SILU),
        StepSpec("enc2_pw", 0, "conv1x1", "render", 4, 4, 8, 8, 1,
                 48, 48, s2_off, 0, OPTI_ML_OFFSET_NONE,
                 FLAG_ACT_SILU),
        StepSpec("enc2_save_s2", 0, "conv1x1", "render", 4, 4, 8, 8, 1,
                 48, 48, 0, s2_off, OPTI_ML_OFFSET_NONE,
                 FLAG_SWAP_SCRATCH | FLAG_ACT_SILU),

        # Bottleneck (/8): 64 ch x 2 residual conv blocks
        StepSpec("bot_down", 1, "conv3x3", "render", 8, 8, 8, 8, 1,
                 48, 64, s2_off, 0, OPTI_ML_OFFSET_NONE,
                 FLAG_STRIDE2 | FLAG_ACT_SILU),
        StepSpec("bot_b0_c3", 1, "conv3x3", "render", 8, 8, 8, 8, 1,
                 64, 64, 0, bot_off, OPTI_ML_OFFSET_NONE,
                 FLAG_SWAP_SCRATCH | FLAG_ACT_SILU),
        StepSpec("bot_b0_pw", 0, "conv1x1", "render", 8, 8, 8, 8, 1,
                 64, 64, bot_off, 0, bot_off,
                 FLAG_HAS_SKIP | FLAG_ACT_SILU),
        StepSpec("bot_b1_c3", 1, "conv3x3", "render", 8, 8, 8, 8, 1,
                 64, 64, 0, bot_off, OPTI_ML_OFFSET_NONE,
                 FLAG_SWAP_SCRATCH | FLAG_ACT_SILU),
        StepSpec("bot_b1_pw", 0, "conv1x1", "render", 8, 8, 8, 8, 1,
                 64, 64, bot_off, 0, bot_off,
                 FLAG_HAS_SKIP | FLAG_ACT_SILU),

        # Decoder Stage 2 (/4): upsample 2x + skip S2 (S2 freed after dec2_pw)
        StepSpec("dec2_up", 1, "conv3x3", "render", 4, 4, 8, 8, 1,
                 64, 48, 0, bot_off, s2_off,
                 FLAG_SWAP_SCRATCH | FLAG_UPSAMPLE2X | FLAG_HAS_SKIP | FLAG_ACT_SILU),
        StepSpec("dec2_pw", 0, "conv1x1", "render", 4, 4, 8, 8, 1,
                 48, 48, bot_off, 0, s2_off,
                 FLAG_HAS_SKIP | FLAG_ACT_SILU),

        # Decoder Stage 1 (/2): upsample 2x + skip S1 (reuses dead S2 region; S1 freed after dec1_pw)
        StepSpec("dec1_up", 1, "conv3x3", "render", 2, 2, 8, 8, 1,
                 48, 32, 0, dec1_work_off, s1_off,
                 FLAG_SWAP_SCRATCH | FLAG_UPSAMPLE2X | FLAG_HAS_SKIP | FLAG_ACT_SILU),
        StepSpec("dec1_pw", 0, "conv1x1", "render", 2, 2, 8, 8, 1,
                 32, 32, dec1_work_off, 0, s1_off,
                 FLAG_HAS_SKIP | FLAG_ACT_SILU),

        # Decoder Stage 0 (/1): upsample 2x + skip S0 (reuses dead S1+S2 region; S0 freed after dec0_refine)
        StepSpec("dec0_up", 1, "conv3x3", "render", 1, 1, 8, 8, 1,
                 32, 16, 0, dec0_work_off, s0_off,
                 FLAG_SWAP_SCRATCH | FLAG_UPSAMPLE2X | FLAG_HAS_SKIP | FLAG_ACT_SILU),
        StepSpec("dec0_refine", 1, "conv3x3", "render", 1, 1, 8, 8, 1,
                 16, 16, dec0_work_off, 0, s0_off,
                 FLAG_HAS_SKIP | FLAG_ACT_SILU),
        StepSpec("dec0_pw", 0, "conv1x1", "render", 1, 1, 8, 8, 1,
                 16, 16, 0, 0, OPTI_ML_OFFSET_NONE,
                 FLAG_SWAP_SCRATCH | FLAG_ACT_SILU),

        # DFN Parameter Head (/1): 16 -> 16 linear (10 anisotropic kernel params + blend + mod)
        StepSpec("dfn_head", 0, "conv1x1", "render", 1, 1, 8, 8, 1,
                 16, 16, 0, 0, OPTI_ML_OFFSET_NONE,
                 FLAG_NONE),

        # Dynamic Filter Network Reconstruction (output /1 -> Output + Hist_Cur)
        StepSpec("dfn_reconstruct", 2, "dfn", "output", 1, 1, 8, 8, 1,
                 16, 4, 0, 0, OPTI_ML_OFFSET_NONE,
                 FLAG_SWAP_SCRATCH | FLAG_DST_OUTPUT),
    ]
    return "cnn_e", kernels, steps, scratch_bytes


def build_preset_k_graph(max_render_w: int, max_render_h: int) -> Tuple[str, List[str], List[StepSpec], int]:
    """
    Preset K (arch_tag = swin_k): Experimental hierarchical 8x8 local-window
    Swin-Transformer + FFN + 10-param anisotropic DFN reconstruction.
    Note: Heavy on PS5 Base (~14-22 ms without WMMA); best suited to PS5 Pro
    or experimental evaluation.
    """
    kernels = [KERNEL_CONV1X1, KERNEL_CONV3X3, KERNEL_SWIN_ATTN, KERNEL_DFN_RECON]
    w1, h1 = max_render_w, max_render_h
    w2, h2 = ceil_div(w1, 2), ceil_div(h1, 2)
    w4, h4 = ceil_div(w1, 4), ceil_div(h1, 4)
    w8, h8 = ceil_div(w1, 8), ceil_div(h1, 8)

    s0_off = 0
    s0_words = align_up(tensor_words(w1, h1, 16), 64)
    s1_off = s0_off + s0_words
    s1_words = align_up(tensor_words(w2, h2, 32), 64)
    s2_off = s1_off + s1_words
    s2_words = align_up(tensor_words(w4, h4, 48), 64)
    bot_off = s2_off + s2_words
    bot_words = align_up(max(tensor_words(w8, h8, 64), tensor_words(w4, h4, 48)), 64)
    ffn_b_words = align_up(
        max(
            tensor_words(w1, h1, 16),
            tensor_words(w2, h2, 64),
            tensor_words(w4, h4, 96),
            tensor_words(w8, h8, 128),
        ),
        64,
    )
    dec1_work_off = s2_off
    dec0_work_off = s1_off
    scratch_words = max(
        bot_off + bot_words,
        dec1_work_off + s1_words,
        dec0_work_off + s0_words,
        ffn_b_words,
    )
    scratch_bytes = align_up(scratch_words * 4, 4096)

    steps: List[StepSpec] = [
        # Patch stem (/1): 12 -> 16 ch -> scratch_a[S0]
        StepSpec("stem_conv3x3", 1, "conv3x3", "render", 1, 1, 8, 8, 1,
                 12, 16, 0, 0, OPTI_ML_OFFSET_NONE,
                 FLAG_SRC_IMAGE | FLAG_ACT_GELU),
        StepSpec("stem_pw", 0, "conv1x1", "render", 1, 1, 8, 8, 1,
                 16, 16, 0, s0_off, OPTI_ML_OFFSET_NONE,
                 FLAG_SWAP_SCRATCH | FLAG_ACT_GELU),

        # Stage 1 (/2): downsample + 2 Swin blocks (W-MSA + SW-MSA)
        StepSpec("s1_down", 1, "conv3x3", "render", 2, 2, 8, 8, 1,
                 16, 32, s0_off, 0, OPTI_ML_OFFSET_NONE,
                 FLAG_STRIDE2 | FLAG_ACT_GELU),
    ]

    def add_swin_block(tag: str, div: int, ch: int, work_a: int, head_flag: int, shifted: bool) -> None:
        shift_flag = FLAG_SHIFT_WIN if shifted else FLAG_NONE
        # Input resides in scratch_b[0]; output returns to scratch_b[0]
        steps.append(
            StepSpec(f"{tag}_attn", 2, "swin", "render", div, div, 8, 8, 1,
                     ch, ch, 0, work_a, 0,
                     FLAG_SWAP_SCRATCH | FLAG_HAS_SKIP | head_flag | shift_flag)
        )
        steps.append(
            StepSpec(f"{tag}_ffn1", 0, "conv1x1", "render", div, div, 8, 8, 1,
                     ch, ch * 2, work_a, 0, OPTI_ML_OFFSET_NONE,
                     FLAG_ACT_GELU)
        )
        steps.append(
            StepSpec(f"{tag}_ffn2", 0, "conv1x1", "render", div, div, 8, 8, 1,
                     ch * 2, ch, 0, work_a, work_a,
                     FLAG_SWAP_SCRATCH | FLAG_HAS_SKIP)
        )
        steps.append(
            StepSpec(f"{tag}_norm", 0, "conv1x1", "render", div, div, 8, 8, 1,
                     ch, ch, work_a, 0, OPTI_ML_OFFSET_NONE,
                     FLAG_NONE)
        )

    add_swin_block("s1_b0", 2, 32, s1_off, FLAG_NONE, shifted=False)
    add_swin_block("s1_b1", 2, 32, s1_off, FLAG_NONE, shifted=True)
    steps.append(
        StepSpec("s1_save", 0, "conv1x1", "render", 2, 2, 8, 8, 1,
                 32, 32, 0, s1_off, OPTI_ML_OFFSET_NONE,
                 FLAG_SWAP_SCRATCH | FLAG_ACT_GELU)
    )

    # Stage 2 (/4): downsample + 3 Swin blocks (4 heads)
    steps.append(
        StepSpec("s2_down", 1, "conv3x3", "render", 4, 4, 8, 8, 1,
                 32, 48, s1_off, 0, OPTI_ML_OFFSET_NONE,
                 FLAG_STRIDE2 | FLAG_ACT_GELU)
    )
    add_swin_block("s2_b0", 4, 48, s2_off, FLAG_HEADS_4, shifted=False)
    add_swin_block("s2_b1", 4, 48, s2_off, FLAG_HEADS_4, shifted=True)
    add_swin_block("s2_b2", 4, 48, s2_off, FLAG_HEADS_4, shifted=False)
    steps.append(
        StepSpec("s2_save", 0, "conv1x1", "render", 4, 4, 8, 8, 1,
                 48, 48, 0, s2_off, OPTI_ML_OFFSET_NONE,
                 FLAG_SWAP_SCRATCH | FLAG_ACT_GELU)
    )

    # Bottleneck (/8): downsample + 3 Swin blocks (8 heads)
    steps.append(
        StepSpec("s3_down", 1, "conv3x3", "render", 8, 8, 8, 8, 1,
                 48, 64, s2_off, 0, OPTI_ML_OFFSET_NONE,
                 FLAG_STRIDE2 | FLAG_ACT_GELU)
    )
    add_swin_block("s3_b0", 8, 64, bot_off, FLAG_HEADS_8, shifted=False)
    add_swin_block("s3_b1", 8, 64, bot_off, FLAG_HEADS_8, shifted=True)
    add_swin_block("s3_b2", 8, 64, bot_off, FLAG_HEADS_8, shifted=False)

    # Decoder (/4 -> /2 -> /1) + Swin refinement + DFN head + reconstruct
    steps.extend([
        StepSpec("dec2_up", 1, "conv3x3", "render", 4, 4, 8, 8, 1,
                 64, 48, 0, bot_off, s2_off,
                 FLAG_SWAP_SCRATCH | FLAG_UPSAMPLE2X | FLAG_HAS_SKIP | FLAG_ACT_GELU),
        StepSpec("dec2_pw", 0, "conv1x1", "render", 4, 4, 8, 8, 1,
                 48, 48, bot_off, 0, s2_off,
                 FLAG_HAS_SKIP | FLAG_ACT_GELU),
        StepSpec("dec1_up", 1, "conv3x3", "render", 2, 2, 8, 8, 1,
                 48, 32, 0, dec1_work_off, s1_off,
                 FLAG_SWAP_SCRATCH | FLAG_UPSAMPLE2X | FLAG_HAS_SKIP | FLAG_ACT_GELU),
        StepSpec("dec1_pw", 0, "conv1x1", "render", 2, 2, 8, 8, 1,
                 32, 32, dec1_work_off, 0, s1_off,
                 FLAG_HAS_SKIP | FLAG_ACT_GELU),
        StepSpec("dec0_up", 1, "conv3x3", "render", 1, 1, 8, 8, 1,
                 32, 16, 0, dec0_work_off, s0_off,
                 FLAG_SWAP_SCRATCH | FLAG_UPSAMPLE2X | FLAG_HAS_SKIP | FLAG_ACT_GELU),
        StepSpec("dec0_refine", 1, "conv3x3", "render", 1, 1, 8, 8, 1,
                 16, 16, dec0_work_off, 0, s0_off,
                 FLAG_HAS_SKIP | FLAG_ACT_GELU),
        StepSpec("dec0_pw", 0, "conv1x1", "render", 1, 1, 8, 8, 1,
                 16, 16, 0, 0, OPTI_ML_OFFSET_NONE,
                 FLAG_SWAP_SCRATCH | FLAG_ACT_GELU),
        StepSpec("dfn_head", 0, "conv1x1", "render", 1, 1, 8, 8, 1,
                 16, 16, 0, 0, OPTI_ML_OFFSET_NONE,
                 FLAG_NONE),
        StepSpec("dfn_reconstruct", 3, "dfn", "output", 1, 1, 8, 8, 1,
                 16, 4, 0, 0, OPTI_ML_OFFSET_NONE,
                 FLAG_SWAP_SCRATCH | FLAG_DST_OUTPUT),
    ])
    return "swin_k", kernels, steps, scratch_bytes


def synthesize_f16_tensor(seed_tag: str, n_elems: int, is_bias: bool) -> bytes:
    """Fast deterministic small-scale FP16 tensor for --dry-run self-validation."""
    padded = align_up(n_elems, 2)
    if is_bias:
        return b"\x00\x00" * padded
    # Small deterministic Xavier-like half-precision pattern (repeats cleanly, zero NaN/Inf)
    digest = hashlib.sha256(seed_tag.encode("utf-8")).digest()
    scale = 1.0 / math.sqrt(max(float(n_elems), 16.0))
    tile = bytearray(32)
    for i in range(16):
        signed = (digest[i] - 128) / 128.0
        struct.pack_into("<H", tile, i * 2, float_to_f16_bits(signed * scale))
    repeats = ceil_div(padded, 16)
    return (bytes(tile) * repeats)[: padded * 2]


def slice_or_pad_fp16(raw: bytes, n_elems: int) -> bytes:
    padded_bytes = align_up(n_elems, 2) * 2
    if len(raw) >= padded_bytes:
        return raw[:padded_bytes]
    return raw + (b"\x00" * (padded_bytes - len(raw)))


def pack_weights_and_layout(
    steps: Sequence[StepSpec],
    named_tensors: Optional[Dict[str, bytes]],
    raw_stream: Optional[bytes],
    dry_run: bool,
) -> bytes:
    """Assign exact uint32 word offsets for every step and pack unified weights.bin."""
    buf = bytearray()
    stream_cursor = 0

    for idx, st in enumerate(steps):
        w_elems, b_elems = step_weight_bias_elems(st)
        st.w_elems = w_elems
        st.b_elems = b_elems

        st.w_off = len(buf) // 4
        w_bytes_need = align_up(w_elems, 2) * 2
        if named_tensors is not None:
            w_key = f"{st.name}.weight"
            w_blob = named_tensors.get(w_key) or named_tensors.get(st.name)
            if w_blob is not None:
                w_chunk = slice_or_pad_fp16(w_blob, w_elems)
            else:
                w_chunk = synthesize_f16_tensor(f"{idx}:{w_key}", w_elems, False)
        elif raw_stream is not None:
            w_chunk = slice_or_pad_fp16(raw_stream[stream_cursor : stream_cursor + w_bytes_need], w_elems)
            stream_cursor += w_bytes_need
        elif dry_run:
            w_chunk = synthesize_f16_tensor(f"{idx}:{st.name}.weight", w_elems, False)
        else:
            raise ValueError("No weight source provided (pass --safetensors, --npy-dir, --raw-fp16, --dll, or --dry-run)")
        buf.extend(w_chunk)

        if b_elems > 0:
            st.b_off = len(buf) // 4
            b_bytes_need = align_up(b_elems, 2) * 2
            if named_tensors is not None:
                b_key = f"{st.name}.bias"
                b_blob = named_tensors.get(b_key)
                b_chunk = slice_or_pad_fp16(b_blob, b_elems) if b_blob is not None else synthesize_f16_tensor(f"{idx}:{b_key}", b_elems, True)
            elif raw_stream is not None:
                b_chunk = slice_or_pad_fp16(raw_stream[stream_cursor : stream_cursor + b_bytes_need], b_elems)
                stream_cursor += b_bytes_need
            else:
                b_chunk = synthesize_f16_tensor(f"{idx}:{st.name}.bias", b_elems, True)
            buf.extend(b_chunk)
        else:
            st.b_off = OPTI_ML_OFFSET_NONE

    return bytes(buf)


def validate_pack(
    arch_tag: str,
    kernels: Sequence[str],
    steps: Sequence[StepSpec],
    scratch_bytes: int,
    weights_blob: bytes,
) -> None:
    if len(kernels) == 0 or len(kernels) > OPTI_ML_MAX_KERNELS:
        raise ValueError(f"kernel_count {len(kernels)} out of range 1..{OPTI_ML_MAX_KERNELS}")
    if len(steps) == 0 or len(steps) > OPTI_ML_MAX_STEPS:
        raise ValueError(f"step_count {len(steps)} out of range 1..{OPTI_ML_MAX_STEPS}")
    if scratch_bytes <= 0 or scratch_bytes > OPTI_ML_MAX_SCRATCH_BYTES:
        raise ValueError(f"scratch_bytes {scratch_bytes} exceeds cap {OPTI_ML_MAX_SCRATCH_BYTES}")
    if len(weights_blob) == 0 or len(weights_blob) > OPTI_ML_MAX_WEIGHT_BYTES:
        raise ValueError(f"weights.bin size {len(weights_blob)} exceeds cap {OPTI_ML_MAX_WEIGHT_BYTES}")
    if (len(weights_blob) % 4) != 0:
        raise ValueError("weights.bin length must be 4-byte aligned (packed FP16x2 uint32 words)")

    total_weight_words = len(weights_blob) // 4
    total_scratch_words = scratch_bytes // 4

    for i, st in enumerate(steps):
        if st.kernel_idx < 0 or st.kernel_idx >= len(kernels):
            raise ValueError(f"step{i}: invalid kernel_idx {st.kernel_idx}")
        if st.basis not in ("render", "output", "fixed"):
            raise ValueError(f"step{i}: invalid grid basis {st.basis}")
        w_words = ceil_div(st.w_elems, 2)
        if st.w_off + w_words > total_weight_words:
            raise ValueError(f"step{i} ({st.name}): w_off+len exceeds weights.bin")
        if st.b_off != OPTI_ML_OFFSET_NONE:
            b_words = ceil_div(st.b_elems, 2)
            if st.b_off + b_words > total_weight_words:
                raise ValueError(f"step{i} ({st.name}): b_off+len exceeds weights.bin")
        if st.src_off >= total_scratch_words and (st.flags & FLAG_SRC_IMAGE) == 0:
            raise ValueError(f"step{i} ({st.name}): src_off {st.src_off} >= scratch_words {total_scratch_words}")
        if st.dst_off >= total_scratch_words and (st.flags & FLAG_DST_OUTPUT) == 0:
            raise ValueError(f"step{i} ({st.name}): dst_off {st.dst_off} >= scratch_words {total_scratch_words}")
        if st.skip_off != OPTI_ML_OFFSET_NONE and st.skip_off >= total_scratch_words:
            raise ValueError(f"step{i} ({st.name}): skip_off {st.skip_off} >= scratch_words {total_scratch_words}")
    if not arch_tag or len(arch_tag) >= 24:
        raise ValueError(f"invalid arch_tag: {arch_tag!r}")


def format_manifest(
    preset: str,
    arch_tag: str,
    require_fp16: int,
    scratch_bytes: int,
    extra_history_count: int,
    kernels: Sequence[str],
    steps: Sequence[StepSpec],
) -> str:
    lines: List[str] = [
        f"# Prism5 Custom ML v2 BYO Pack (preset={preset}, arch={arch_tag})",
        "# Generated locally by scripts/pack_dlss_byo.py (GPL-3.0-or-later).",
        f"# Copy this folder to /data/prism5/backends/dlss_{preset}/ on your PS5.",
        f"manifest_version = {OPTI_ML_MANIFEST_V2}",
        f"arch_tag = {arch_tag}",
        f"require_fp16 = {1 if require_fp16 else 0}",
        f"scratch_bytes = {scratch_bytes}",
        f"extra_history_count = {extra_history_count}",
        "weight0 = weights.bin",
    ]
    for i, k in enumerate(kernels):
        lines.append(f"kernel{i} = {k}")
    for i, st in enumerate(steps):
        # Exact 15-field Custom ML v2 step tuple:
        # kernel_idx,basis,div_x,div_y,tile_x,tile_y,gz,w_off,b_off,src_off,dst_off,skip_off,c_in,c_out,flags
        row = ",".join(
            str(x)
            for x in (
                st.kernel_idx,
                st.basis,
                st.div_x,
                st.div_y,
                st.tile_x,
                st.tile_y,
                st.gz,
                st.w_off,
                st.b_off,
                st.src_off,
                st.dst_off,
                st.skip_off,
                st.c_in,
                st.c_out,
                st.flags,
            )
        )
        lines.append(f"step{i} = {row}")
    return "\n".join(lines) + "\n"


def format_d4rk_manifest(preset: str, scratch_bytes: int = 104 << 20) -> str:
    """Emit a strict Custom ML v2 manifest.ini for a D4RKP501 Preset K pack."""
    lines: List[str] = [
        f"# Prism5 Custom ML v2 BYO Pack (preset={preset}, arch=d4r_k)",
        "# Generated locally by scripts/pack_dlss_byo.py (GPL-3.0-or-later).",
        f"# Copy this folder to /data/prism5/backends/dlss_{preset}/ on your PS5,",
        "# or upload manifest.ini + weights.bin in the browser Pack Manager.",
        f"manifest_version = {OPTI_ML_MANIFEST_V2}",
        "arch_tag = d4r_k",
        "require_fp16 = 0",
        f"scratch_bytes = {scratch_bytes}",
        "extra_history_count = 2",
        "weight0 = weights.bin",
    ]
    for i, k in enumerate(D4RK_KERNELS):
        lines.append(f"kernel{i} = {k}")
    lines.append("step0 = 0,output,1,1,8,8,1,0,-1,0,0,-1,16,32,64")
    return "\n".join(lines) + "\n"


def validate_d4rk_buffers(
    offsets_raw: bytes, weights_raw: bytes, lut_raw: bytes
) -> Tuple[bool, List[str]]:
    """Validate raw D4RK0002 offsets.bin + weights.bin + lut.bin matching d4rk_engine.c."""
    errs: List[str] = []
    if len(offsets_raw) != D4RK_OFFSETS_FILE_BYTES or offsets_raw[:8] != D4RK_MAGIC:
        errs.append(f"offsets.bin must be {D4RK_OFFSETS_FILE_BYTES} B starting with D4RK0002")
        return False, errs
    count, declared_wbytes = struct.unpack_from("<II", offsets_raw, 8)
    if count != D4RK_LAYERS:
        errs.append(f"offsets.bin layer count {count} != {D4RK_LAYERS}")
        return False, errs
    if (
        declared_wbytes == 0
        or (declared_wbytes & 1) != 0
        or declared_wbytes > OPTI_ML_MAX_WEIGHT_BYTES
        or len(weights_raw) != declared_wbytes
    ):
        errs.append(
            f"weights.bin size {len(weights_raw)} B does not match declared {declared_wbytes} B"
        )
        return False, errs
    if len(lut_raw) not in (D4RK_LUT_1TBL_BYTES, D4RK_LUT_16TBL_BYTES):
        errs.append(
            f"lut.bin size {len(lut_raw)} B must be {D4RK_LUT_1TBL_BYTES} or {D4RK_LUT_16TBL_BYTES} B"
        )
        return False, errs

    total_f16 = len(weights_raw) // 2

    def check_span(layer_idx: int, label: str, off: int, elems: int) -> None:
        if (off & 15) != 0:
            errs.append(f"layer {layer_idx} {label}: offset {off} is not 16-f16 aligned")
        elif elems > total_f16 or off > total_f16 - elems:
            errs.append(f"layer {layer_idx} {label}: span [{off}..{off + elems}] exceeds {total_f16} f16")

    for i in range(D4RK_LAYERS):
        base = 16 + i * D4RK_OFFSETS_PER_LAYER * 4
        ly = struct.unpack_from(f"<{D4RK_OFFSETS_PER_LAYER}I", offsets_raw, base)
        c = D4RK_CHANNELS[i]
        nh = D4RK_HEADS[i]
        for j in range(4):
            check_span(i, f"slot{j}", ly[j], 16 * c)
        for h in range(nh):
            for j in range(3):
                check_span(i, f"h{h}_qkv{j}", ly[4 + 5 * h + j], c * 32)
            check_span(i, f"h{h}_table", ly[7 + 5 * h], 4096)
            check_span(i, f"h{h}_wo", ly[8 + 5 * h], 32 * c)
        for ch in range(c // 8):
            check_span(i, f"mlp{ch}_w1", ly[44 + 3 * ch], c * 32)
            check_span(i, f"mlp{ch}_b1", ly[45 + 3 * ch], 512)
            check_span(i, f"mlp{ch}_w2", ly[46 + 3 * ch], 32 * c)
        if i < 5:
            mn = align_up(D4RK_MERGED[i], 16)
            check_span(i, "merge_w", ly[104], 4 * c * mn)
            check_span(i, "merge_b", ly[105], 16 * mn)
        if i >= 6:
            cl = D4RK_CHANNELS[i - 1]
            check_span(i, "expand_w", ly[104], cl * 4 * c)
            check_span(i, "expand_b", ly[105], 16 * 4 * c)
        if i == 0:
            check_span(i, "embed_w", ly[106], 16 * c)
            check_span(i, "embed_b", ly[107], 16 * c)
        if i == 10:
            check_span(i, "head_w", ly[106], c * 48)
            check_span(i, "head_b", ly[107], 16 * 48)
        if len(errs) >= 16:
            break

    return len(errs) == 0, errs


def pack_d4rk_container(offsets_raw: bytes, weights_raw: bytes, lut_raw: bytes) -> bytes:
    """Pack validated D4RK0002 offsets + weights + lut into a single D4RKP501 weights.bin."""
    ob = len(offsets_raw)
    wb = len(weights_raw)
    lb = len(lut_raw)
    w_off = align_up(D4RK_PACK_HDR_BYTES + ob, 256)
    l_off = align_up(w_off + wb, 256)
    out = bytearray(l_off + lb)
    struct.pack_into("<8s6I", out, 0, D4RK_PACK_MAGIC, ob, wb, lb, 0, 0, 0)
    out[D4RK_PACK_HDR_BYTES : D4RK_PACK_HDR_BYTES + ob] = offsets_raw
    out[w_off : w_off + wb] = weights_raw
    out[l_off : l_off + lb] = lut_raw
    return bytes(out)


def unpack_d4rk_container(packed: bytes) -> Tuple[Optional[Tuple[bytes, bytes, bytes]], List[str]]:
    """Unpack and validate a D4RKP501 single-file weights.bin container."""
    if len(packed) < D4RK_PACK_HDR_BYTES or packed[:8] != D4RK_PACK_MAGIC:
        return None, ["missing D4RKP501 magic"]
    ob, wb, lb, _flags, _r0, _r1 = struct.unpack_from("<6I", packed, 8)
    w_off = align_up(D4RK_PACK_HDR_BYTES + ob, 256)
    l_off = align_up(w_off + wb, 256)
    if (
        ob != D4RK_OFFSETS_FILE_BYTES
        or wb == 0
        or (wb & 1) != 0
        or wb > OPTI_ML_MAX_WEIGHT_BYTES
        or lb not in (D4RK_LUT_1TBL_BYTES, D4RK_LUT_16TBL_BYTES)
        or w_off + wb > len(packed)
        or l_off + lb > len(packed)
    ):
        return None, ["corrupt D4RKP501 container bounds"]
    off_raw = packed[D4RK_PACK_HDR_BYTES : D4RK_PACK_HDR_BYTES + ob]
    w_raw = packed[w_off : w_off + wb]
    lut_raw = packed[l_off : l_off + lb]
    ok, errs = validate_d4rk_buffers(off_raw, w_raw, lut_raw)
    if not ok:
        return None, errs
    return (off_raw, w_raw, lut_raw), []


def synthesize_d4rk_buffers(full_lut: bool = True) -> Tuple[bytes, bytes, bytes]:
    """
    Generate a clean-room deterministic synthetic D4RK0002 model (zero NVIDIA data)
    for host/PS5 pipeline self-tests. Pure Python 3 stdlib (no numpy).
    """
    offsets_table: List[List[int]] = [[0] * D4RK_OFFSETS_PER_LAYER for _ in range(D4RK_LAYERS)]
    weights = bytearray()
    one_f16 = struct.pack("<H", float_to_f16_bits(1.0))

    def alloc_tensor(tag: str, n_elems: int, kind: str) -> int:
        # 16-f16 (32-byte) alignment required by D4RK0002
        cur_f16 = len(weights) // 2
        pad_f16 = align_up(cur_f16, 16) - cur_f16
        if pad_f16:
            weights.extend(b"\x00\x00" * pad_f16)
        off = len(weights) // 2
        aligned_elems = align_up(n_elems, 16)
        if kind == "zero":
            weights.extend(b"\x00\x00" * aligned_elems)
        elif kind == "one":
            weights.extend(one_f16 * aligned_elems)
        else:
            chunk = synthesize_f16_tensor(tag, aligned_elems, False)
            weights.extend(chunk[: aligned_elems * 2])
        return off

    for i in range(D4RK_LAYERS):
        ly = offsets_table[i]
        c = D4RK_CHANNELS[i]
        nh = D4RK_HEADS[i]
        # Gains (1.0) and biases (0.0)
        ly[0] = alloc_tensor(f"l{i}.g1", 16 * c, "one")
        ly[1] = alloc_tensor(f"l{i}.bo", 16 * c, "zero")
        ly[2] = alloc_tensor(f"l{i}.g2", 16 * c, "one")
        ly[3] = alloc_tensor(f"l{i}.b2", 16 * c, "zero")
        for h in range(nh):
            ly[4 + 5 * h] = alloc_tensor(f"l{i}.h{h}.q", c * 32, "mat")
            ly[5 + 5 * h] = alloc_tensor(f"l{i}.h{h}.k", c * 32, "mat")
            ly[6 + 5 * h] = alloc_tensor(f"l{i}.h{h}.v", c * 32, "mat")
            ly[7 + 5 * h] = alloc_tensor(f"l{i}.h{h}.tbl", 4096, "zero")
            ly[8 + 5 * h] = alloc_tensor(f"l{i}.h{h}.wo", 32 * c, "mat")
        for ch in range(c // 8):
            ly[44 + 3 * ch] = alloc_tensor(f"l{i}.m{ch}.w1", c * 32, "mat")
            ly[45 + 3 * ch] = alloc_tensor(f"l{i}.m{ch}.b1", 512, "zero")
            ly[46 + 3 * ch] = alloc_tensor(f"l{i}.m{ch}.w2", 32 * c, "mat")
        if i < 5:
            mn = align_up(D4RK_MERGED[i], 16)
            ly[104] = alloc_tensor(f"l{i}.merge_w", 4 * c * mn, "mat")
            ly[105] = alloc_tensor(f"l{i}.merge_b", 16 * mn, "zero")
        if i >= 6:
            cl = D4RK_CHANNELS[i - 1]
            ly[104] = alloc_tensor(f"l{i}.expand_w", cl * 4 * c, "mat")
            ly[105] = alloc_tensor(f"l{i}.expand_b", 16 * 4 * c, "zero")
        if i == 0:
            ly[106] = alloc_tensor("l0.embed_w", 16 * c, "mat")
            ly[107] = alloc_tensor("l0.embed_b", 16 * c, "zero")
        if i == 10:
            ly[106] = alloc_tensor("l10.head_w", c * 48, "mat")
            ly[107] = alloc_tensor("l10.head_b", 16 * 48, "zero")

    offsets_buf = bytearray(D4RK_OFFSETS_FILE_BYTES)
    struct.pack_into("<8sII", offsets_buf, 0, D4RK_MAGIC, D4RK_LAYERS, len(weights))
    pos = 16
    for i in range(D4RK_LAYERS):
        struct.pack_into(f"<{D4RK_OFFSETS_PER_LAYER}I", offsets_buf, pos, *offsets_table[i])
        pos += D4RK_OFFSETS_PER_LAYER * 4

    # Smooth analytic Gaussian reconstruction LUT (zero proprietary tables)
    tbl = bytearray(D4RK_LUT_1TBL_BYTES)
    for idx in range(D4RK_LUT_1TBL_BYTES // 2):
        r = (idx % 128) / 127.0
        w = math.exp(-2.0 * r * r)
        struct.pack_into("<H", tbl, idx * 2, float_to_f16_bits(w))
    lut_buf = bytes(tbl) * (16 if full_lut else 1)
    return bytes(offsets_buf), bytes(weights), lut_buf


def load_d4rk_model_dir(model_dir: Path) -> Tuple[bytes, bytes, bytes]:
    """Load and strictly validate a user-supplied d4r k-model directory."""
    if not model_dir.is_dir():
        raise ValueError(f"d4r model directory not found: {model_dir}")
    p_off = model_dir / "offsets.bin"
    p_w = model_dir / "weights.bin"
    p_lut = model_dir / "lut.bin"
    for p in (p_off, p_w, p_lut):
        if not p.is_file() or p.is_symlink():
            raise ValueError(f"missing or invalid required d4r file: {p}")
    off_raw = p_off.read_bytes()
    w_raw = p_w.read_bytes()
    lut_raw = p_lut.read_bytes()

    # Optional model.json SHA-256 verification when present
    p_meta = model_dir / "model.json"
    if p_meta.is_file() and not p_meta.is_symlink():
        try:
            meta = json.loads(p_meta.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"corrupt model.json: {exc}") from exc
        if isinstance(meta, dict):
            file_blobs = {"offsets.bin": off_raw, "weights.bin": w_raw, "lut.bin": lut_raw}
            files_map = meta.get("files") if isinstance(meta.get("files"), dict) else {}
            for fname, blob in file_blobs.items():
                expected = None
                stem_key = f"{fname.split('.')[0]}_sha256"
                if isinstance(meta.get(stem_key), str):
                    expected = meta[stem_key].strip().lower()
                elif isinstance(files_map.get(fname), dict) and isinstance(files_map[fname].get("sha256"), str):
                    expected = files_map[fname]["sha256"].strip().lower()
                if expected and len(expected) == 64:
                    actual = hashlib.sha256(blob).hexdigest()
                    if actual != expected:
                        raise ValueError(f"SHA-256 mismatch for {fname}: expected {expected[:12]}, got {actual[:12]}")

    ok, errs = validate_d4rk_buffers(off_raw, w_raw, lut_raw)
    if not ok:
        raise ValueError("; ".join(errs))
    return off_raw, w_raw, lut_raw


def _is_safe_token(tok: str, allow_dot: bool = False) -> bool:
    if not tok or len(tok) >= 64 or ".." in tok or "/" in tok or "\\" in tok:
        return False
    if tok.startswith("."):
        return False
    for ch in tok:
        if ch.isalnum() or ch in ("_", "-") or (allow_dot and ch == "."):
            continue
        return False
    return True


def _parse_int(val: str) -> int:
    return int(val.strip(), 0)


def _parse_offset(val: str) -> int:
    s = val.strip()
    if s.lower() == "none" or s == "-1":
        return OPTI_ML_OFFSET_NONE
    return int(s, 0)


def inspect_pack_dir(pack_dir: Path) -> Tuple[bool, Dict[str, object], List[str]]:
    """
    Validate an on-disk Custom ML v1/v2 pack directory (manifest.ini, weights,
    builtin:/external .spv kernels, and per-step weight/bias/scratch bounds).
    Returns (ok, report_dict, errors).
    """
    errors: List[str] = []
    report: Dict[str, object] = {
        "pack_dir": str(pack_dir),
        "valid": False,
        "manifest_version": 0,
        "arch_tag": "",
        "require_fp16": 0,
        "kernel_count": 0,
        "step_count": 0,
        "weight_count": 0,
        "weight_bytes": 0,
        "spv_bytes": 0,
        "scratch_bytes": 0,
        "extra_history_count": 0,
        "est_base_ps5_vram_mib": 0.0,
    }

    if not pack_dir.exists() or not pack_dir.is_dir() or pack_dir.is_symlink():
        errors.append(f"pack path is missing, not a directory, or a symlink: {pack_dir}")
        return False, report, errors

    manifest_path = pack_dir / "manifest.ini"
    weights_path = pack_dir / "weights.bin"
    offsets_path = pack_dir / "offsets.bin"
    lut_path = pack_dir / "lut.bin"

    # Support packed D4RKP501 weights.bin (with or without manifest.ini) and raw D4RK0002 k-model dirs
    if weights_path.exists() and weights_path.is_file() and not weights_path.is_symlink():
        w_head = weights_path.read_bytes()[:8]
        if w_head == D4RK_PACK_MAGIC:
            packed_bytes = weights_path.read_bytes()
            unpacked, derrs = unpack_d4rk_container(packed_bytes)
            ok = unpacked is not None
            errors.extend(derrs)
            lut_tables = (len(unpacked[2]) // D4RK_LUT_1TBL_BYTES) if unpacked else 0
            report.update(
                {
                    "valid": ok,
                    "manifest_version": OPTI_ML_MANIFEST_V2,
                    "arch_tag": "d4r_k",
                    "require_fp16": 0,
                    "kernel_count": len(D4RK_KERNELS),
                    "step_count": 50,
                    "weight_count": 1,
                    "weight_bytes": len(packed_bytes),
                    "spv_bytes": 0,
                    "scratch_bytes": 104 << 20,
                    "extra_history_count": 2,
                    "d4rk_format": "D4RKP501",
                    "d4rk_lut_tables": lut_tables,
                    "est_base_ps5_vram_mib": 223.0,
                    "errors": errors,
                }
            )
            return ok, report, errors

    if (
        not manifest_path.exists()
        and offsets_path.exists()
        and offsets_path.is_file()
        and not offsets_path.is_symlink()
        and weights_path.exists()
        and weights_path.is_file()
        and not weights_path.is_symlink()
        and lut_path.exists()
        and lut_path.is_file()
        and not lut_path.is_symlink()
    ):
        off_raw = offsets_path.read_bytes()
        w_raw = weights_path.read_bytes()
        lut_raw = lut_path.read_bytes()
        ok, derrs = validate_d4rk_buffers(off_raw, w_raw, lut_raw)
        errors.extend(derrs)
        lut_tables = (len(lut_raw) // D4RK_LUT_1TBL_BYTES) if ok else 0
        report.update(
            {
                "valid": ok,
                "manifest_version": OPTI_ML_MANIFEST_V2,
                "arch_tag": "d4r_k",
                "require_fp16": 0,
                "kernel_count": len(D4RK_KERNELS),
                "step_count": 50,
                "weight_count": 3,
                "weight_bytes": len(off_raw) + len(w_raw) + len(lut_raw),
                "spv_bytes": 0,
                "scratch_bytes": 104 << 20,
                "extra_history_count": 2,
                "d4rk_format": "D4RK0002",
                "d4rk_lut_tables": lut_tables,
                "est_base_ps5_vram_mib": 223.0,
                "errors": errors,
            }
        )
        return ok, report, errors

    if not manifest_path.exists() or not manifest_path.is_file() or manifest_path.is_symlink():
        errors.append(f"missing or invalid manifest.ini in {pack_dir}")
        return False, report, errors

    raw_manifest = manifest_path.read_bytes()
    if len(raw_manifest) == 0 or len(raw_manifest) > OPTI_ML_MAX_MANIFEST_BYTES:
        errors.append(f"manifest.ini size {len(raw_manifest)} B out of bounds (1..{OPTI_ML_MAX_MANIFEST_BYTES} B)")
        return False, report, errors
    if b"\x00" in raw_manifest:
        errors.append("manifest.ini contains NUL byte")
        return False, report, errors
    try:
        text = raw_manifest.decode("utf-8")
    except UnicodeDecodeError as exc:
        errors.append(f"manifest.ini invalid UTF-8: {exc}")
        return False, report, errors

    manifest_version = OPTI_ML_MANIFEST_V1
    arch_tag = "custom"
    require_fp16 = 0
    scratch_bytes = 0
    extra_history = 0
    kernels: Dict[int, str] = {}
    passes: Dict[int, str] = {}
    weights: Dict[int, str] = {}
    steps: Dict[int, str] = {}

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";") or line.startswith("["):
            continue
        if "=" not in line:
            errors.append(f"manifest.ini:{lineno}: expected key = value")
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        # Strip inline comments only outside values
        for cm in ("#", ";"):
            if cm in v:
                v = v.split(cm, 1)[0]
        v = v.strip()

        try:
            if k == "manifest_version":
                manifest_version = _parse_int(v)
                if manifest_version not in (OPTI_ML_MANIFEST_V1, OPTI_ML_MANIFEST_V2):
                    errors.append(f"manifest.ini:{lineno}: unsupported manifest_version={manifest_version}")
            elif k == "arch_tag":
                if not v or len(v) >= 24 or not _is_safe_token(v, allow_dot=False):
                    errors.append(f"manifest.ini:{lineno}: invalid arch_tag={v!r}")
                else:
                    arch_tag = v
            elif k == "require_fp16":
                require_fp16 = _parse_int(v)
                if require_fp16 not in (0, 1):
                    errors.append(f"manifest.ini:{lineno}: require_fp16 must be 0 or 1")
            elif k == "scratch_bytes":
                scratch_bytes = _parse_int(v)
                if scratch_bytes < 0 or scratch_bytes > OPTI_ML_MAX_SCRATCH_BYTES:
                    errors.append(f"manifest.ini:{lineno}: scratch_bytes={scratch_bytes} exceeds cap")
            elif k == "extra_history_count":
                extra_history = _parse_int(v)
                if extra_history < 0 or extra_history > 8:
                    errors.append(f"manifest.ini:{lineno}: extra_history_count={extra_history} out of range 0..8")
            elif k.startswith("kernel") and k[6:].isdigit():
                idx = int(k[6:])
                if idx < 0 or idx >= OPTI_ML_MAX_KERNELS:
                    errors.append(f"manifest.ini:{lineno}: kernel index {idx} out of range 0..{OPTI_ML_MAX_KERNELS - 1}")
                elif idx in kernels:
                    errors.append(f"manifest.ini:{lineno}: duplicate {k}")
                else:
                    kernels[idx] = v
            elif k.startswith("pass") and k[4:].isdigit():
                idx = int(k[4:])
                if idx < 0 or idx >= OPTI_ML_MAX_KERNELS:
                    errors.append(f"manifest.ini:{lineno}: pass index {idx} out of range")
                elif idx in passes:
                    errors.append(f"manifest.ini:{lineno}: duplicate {k}")
                else:
                    passes[idx] = v
            elif k.startswith("weight") and k[6:].isdigit():
                idx = int(k[6:])
                if idx < 0 or idx >= OPTI_ML_MAX_WEIGHTS:
                    errors.append(f"manifest.ini:{lineno}: weight index {idx} out of range 0..{OPTI_ML_MAX_WEIGHTS - 1}")
                elif idx in weights:
                    errors.append(f"manifest.ini:{lineno}: duplicate {k}")
                else:
                    weights[idx] = v
            elif k.startswith("step") and k[4:].isdigit():
                idx = int(k[4:])
                if idx < 0 or idx >= OPTI_ML_MAX_STEPS:
                    errors.append(f"manifest.ini:{lineno}: step index {idx} out of range 0..{OPTI_ML_MAX_STEPS - 1}")
                elif idx in steps:
                    errors.append(f"manifest.ini:{lineno}: duplicate {k}")
                else:
                    steps[idx] = v
        except ValueError as exc:
            errors.append(f"manifest.ini:{lineno}: invalid numeric value for '{k}': {exc}")

    # Validate contiguous indices & weight files
    weight_sizes: List[int] = []
    total_weight_bytes = 0
    for idx in range(len(weights)):
        if idx not in weights:
            errors.append(f"sparse weight indices: missing weight{idx}")
            continue
        wname = weights[idx]
        if not _is_safe_token(wname, allow_dot=True):
            errors.append(f"weight{idx}: unsafe filename {wname!r}")
            continue
        wpath = pack_dir / wname
        if not wpath.exists() or not wpath.is_file() or wpath.is_symlink():
            errors.append(f"weight{idx}: missing or symlinked file {wname!r}")
            continue
        wsz = wpath.stat().st_size
        if wsz <= 0 or wsz > OPTI_ML_MAX_WEIGHT_BYTES:
            errors.append(f"weight{idx} ({wname}): size {wsz} B out of range 1..{OPTI_ML_MAX_WEIGHT_BYTES}")
            continue
        if manifest_version == OPTI_ML_MANIFEST_V2 and (wsz % 4) != 0:
            errors.append(f"weight{idx} ({wname}): size {wsz} B is not 4-byte aligned (FP16x2 words)")
        weight_sizes.append(wsz)
        total_weight_bytes += wsz

    # Helper to validate kernel/pass entry (builtin:<name> or external .spv)
    total_spv_bytes = 0
    kernel_kinds: List[str] = []

    def check_kernel_entry(label: str, ref: str) -> str:
        nonlocal total_spv_bytes
        if ref.startswith("builtin:"):
            bname = ref[8:]
            if not _is_safe_token(bname, allow_dot=False):
                errors.append(f"{label}: invalid builtin kernel token {ref!r}")
                return "unknown"
            if bname not in KNOWN_BUILTIN_KERNELS:
                errors.append(f"{label}: unknown builtin kernel {ref!r}")
                return "unknown"
            return KNOWN_BUILTIN_KERNELS[bname]
        if not _is_safe_token(ref, allow_dot=True) or not ref.endswith(".spv"):
            errors.append(f"{label}: external kernel must be a safe .spv filename, got {ref!r}")
            return "unknown"
        spath = pack_dir / ref
        if not spath.exists() or not spath.is_file() or spath.is_symlink():
            errors.append(f"{label}: missing or symlinked SPIR-V file {ref!r}")
            return "unknown"
        sraw = spath.read_bytes()
        if len(sraw) < 20 or len(sraw) > OPTI_ML_MAX_SPV_BYTES or (len(sraw) % 4) != 0:
            errors.append(f"{label} ({ref}): invalid SPIR-V byte length {len(sraw)}")
            return "unknown"
        magic = struct.unpack_from("<I", sraw, 0)[0]
        if magic != SPIRV_MAGIC:
            errors.append(f"{label} ({ref}): bad SPIR-V magic 0x{magic:08x} (expected 0x{SPIRV_MAGIC:08x})")
            return "unknown"
        total_spv_bytes += len(sraw)
        return "external"

    if manifest_version == OPTI_ML_MANIFEST_V1:
        if len(passes) == 0:
            errors.append("v1 manifest requires at least pass0")
        for idx in range(len(passes)):
            if idx not in passes:
                errors.append(f"sparse pass indices: missing pass{idx}")
                continue
            kernel_kinds.append(check_kernel_entry(f"pass{idx}", passes[idx]))
        eff_scratch = scratch_bytes if scratch_bytes > 0 else (4 << 20)
        step_count = len(passes)
        kernel_count = len(passes)
    else:
        if len(kernels) == 0:
            errors.append("v2 manifest requires at least kernel0")
        for idx in range(len(kernels)):
            if idx not in kernels:
                errors.append(f"sparse kernel indices: missing kernel{idx}")
                kernel_kinds.append("unknown")
                continue
            kernel_kinds.append(check_kernel_entry(f"kernel{idx}", kernels[idx]))
        if len(steps) == 0:
            errors.append("v2 manifest requires at least step0")
        eff_scratch = scratch_bytes if scratch_bytes > 0 else (4 << 20)
        scratch_words = eff_scratch // 4
        w0_words = (weight_sizes[0] // 4) if weight_sizes else 0
        for idx in range(len(steps)):
            if idx not in steps:
                errors.append(f"sparse step indices: missing step{idx}")
                continue
            parts = [p.strip() for p in steps[idx].split(",")]
            if len(parts) < 15 or len(parts) > 19:
                errors.append(f"step{idx}: expected 15..19 comma-separated fields, got {len(parts)}")
                continue
            try:
                kidx = _parse_int(parts[0])
                basis = parts[1].lower()
                div_x = _parse_int(parts[2])
                div_y = _parse_int(parts[3])
                tile_x = _parse_int(parts[4])
                tile_y = _parse_int(parts[5])
                gz = _parse_int(parts[6])
                w_off = _parse_offset(parts[7])
                b_off = _parse_offset(parts[8])
                src_off = _parse_offset(parts[9])
                dst_off = _parse_offset(parts[10])
                skip_off = _parse_offset(parts[11])
                c_in = _parse_int(parts[12])
                c_out = _parse_int(parts[13])
                flags = _parse_int(parts[14])
                extra_params = [_parse_int(p) for p in parts[15:]]
            except ValueError as exc:
                errors.append(f"step{idx}: invalid numeric field: {exc}")
                continue

            for p_idx, p_val in enumerate(extra_params):
                if p_val < 0 or p_val > 0xFFFFFFFF:
                    errors.append(f"step{idx}: param{p_idx}={p_val} out of uint32 range")
            if kidx < 0 or kidx >= len(kernels):
                errors.append(f"step{idx}: kernel_idx={kidx} out of range 0..{max(len(kernels) - 1, 0)}")
            if basis not in ("render", "output", "fixed", "0", "1", "2"):
                errors.append(f"step{idx}: invalid grid basis {parts[1]!r}")
            if div_x < 1 or div_y < 1 or tile_x < 1 or tile_y < 1 or gz < 1:
                errors.append(f"step{idx}: div/tile/gz must be >= 1")
            if c_in < 1 or c_out < 1 or c_in > 2048 or c_out > 2048:
                errors.append(f"step{idx}: channel counts c_in={c_in}, c_out={c_out} out of range")
            if flags < 0 or flags > 0xFFFFFFFF:
                errors.append(f"step{idx}: flags={flags} out of uint32 range")
            if skip_off < 0 or skip_off > 0xFFFFFFFF:
                errors.append(f"step{idx}: skip_off={skip_off} out of uint32 range")
            if (flags >= 0) and (flags & FLAG_SRC_IMAGE) == 0 and (
                src_off != OPTI_ML_OFFSET_NONE and (src_off < 0 or src_off >= scratch_words)
            ):
                errors.append(f"step{idx}: src_off={src_off} >= scratch_words={scratch_words}")
            if (flags >= 0) and (flags & FLAG_DST_OUTPUT) == 0 and (
                dst_off != OPTI_ML_OFFSET_NONE and (dst_off < 0 or dst_off >= scratch_words)
            ):
                errors.append(f"step{idx}: dst_off={dst_off} >= scratch_words={scratch_words}")
            if skip_off >= 0 and skip_off != OPTI_ML_OFFSET_NONE and skip_off >= scratch_words:
                errors.append(f"step{idx}: skip_off={skip_off} >= scratch_words={scratch_words}")

            kind = kernel_kinds[kidx] if 0 <= kidx < len(kernel_kinds) else "external"
            if kind in ("conv1x1", "conv3x3", "swin", "dfn"):
                dummy = StepSpec(f"step{idx}", kidx, kind, basis, div_x, div_y, tile_x, tile_y, gz,
                                 c_in, c_out, src_off, dst_off, skip_off, flags)
                w_elems, b_elems = step_weight_bias_elems(dummy)
                w_words = ceil_div(w_elems, 2)
                b_words = ceil_div(b_elems, 2)
                need_w = (w_words > 0) and not (kind == "dfn" and w_off == OPTI_ML_OFFSET_NONE)
                need_b = (b_off != OPTI_ML_OFFSET_NONE) and (b_words > 0)
                if (need_w or need_b) and w0_words == 0:
                    errors.append(f"step{idx}: requires weights SSBO (weight0 missing)")
                elif w0_words > 0:
                    if need_w and (w_off == OPTI_ML_OFFSET_NONE or w_off < 0 or w_off + w_words > w0_words):
                        errors.append(f"step{idx}: w_off={w_off}+{w_words} exceeds weight0 ({w0_words} words)")
                    if need_b and (b_off < 0 or b_off + b_words > w0_words):
                        errors.append(f"step{idx}: b_off={b_off}+{b_words} exceeds weight0 ({w0_words} words)")
            elif w0_words > 0:
                if w_off != OPTI_ML_OFFSET_NONE and (w_off < 0 or w_off >= w0_words):
                    errors.append(f"step{idx}: w_off={w_off} >= weight0 ({w0_words} words)")
                if b_off != OPTI_ML_OFFSET_NONE and (b_off < 0 or b_off >= w0_words):
                    errors.append(f"step{idx}: b_off={b_off} >= weight0 ({w0_words} words)")

        step_count = len(steps)
        kernel_count = len(kernels)

    # Match Base PS5 1440p VRAM estimate (2x RGBA16F history ~60 MiB + extra_history + scratch + weights + overhead)
    hist_1440p = align_up(2560 * 1440 * 8, 1 << 20)
    scratch_mult = 2 if manifest_version == OPTI_ML_MANIFEST_V2 else 1
    est_vram_bytes = (
        hist_1440p * (2 + max(extra_history, 0))
        + eff_scratch * scratch_mult
        + total_weight_bytes
        + (8 << 20)
    )

    ok = len(errors) == 0
    report.update(
        {
            "valid": ok,
            "manifest_version": manifest_version,
            "arch_tag": arch_tag,
            "require_fp16": require_fp16,
            "kernel_count": kernel_count,
            "step_count": step_count,
            "weight_count": len(weights),
            "weight_bytes": total_weight_bytes,
            "spv_bytes": total_spv_bytes,
            "scratch_bytes": eff_scratch,
            "extra_history_count": extra_history,
            "est_base_ps5_vram_mib": round(est_vram_bytes / (1024.0 * 1024.0), 1),
            "errors": errors,
        }
    )
    return ok, report, errors


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pack or inspect user-supplied neural upscaler packs for Prism5 Custom ML v2."
    )
    p.add_argument(
        "--preset",
        choices=("e", "k"),
        default="e",
        help="Target graph preset: 'e' (CNN encoder-decoder, Base PS5 viable) or 'k' (Swin Transformer, experimental).",
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument("--inspect", type=Path, help="Validate an existing BYO Custom ML pack directory (manifest.ini, D4RKP501, or raw d4r k-model).")
    src.add_argument("--d4r-model", type=Path, help="User-supplied countervolts/d4r Preset K k-model/ directory (offsets.bin + weights.bin + lut.bin).")
    src.add_argument("--d4r-synth", action="store_true", help="Generate deterministic zero-NVIDIA synthetic D4RK0002 Preset K weights (for --preset k self-test).")
    src.add_argument("--dll", type=Path, help="Local legally obtained PE/DLL to inspect for raw FP16 payload.")
    src.add_argument("--safetensors", type=Path, help="Exported .safetensors file (F16/F32/BF16 -> packed FP16).")
    src.add_argument("--npy-dir", type=Path, help="Directory of exported .npy tensors (<layer>.weight.npy / .bias.npy).")
    src.add_argument("--raw-fp16", type=Path, help="Raw little-endian IEEE-754 FP16 weight dump.")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Self-test mode: generate synthetic deterministic FP16 weights and validate manifest + binary layout.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output pack directory (writes manifest.ini + weights.bin). Optional in --dry-run (uses temp dir).",
    )
    p.add_argument(
        "--require-fp16",
        type=int,
        choices=(0, 1),
        default=1,
        help="Set require_fp16 in manifest.ini (default: 1).",
    )
    p.add_argument(
        "--max-render-w",
        type=int,
        default=1280,
        help="Max render width for scratch SSBO sizing (default: 1280 for Base PS5 VRAM budget).",
    )
    p.add_argument(
        "--max-render-h",
        type=int,
        default=720,
        help="Max render height for scratch SSBO sizing (default: 720 for Base PS5 VRAM budget).",
    )
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON summary.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.inspect is not None:
        ok, rep, errs = inspect_pack_dir(args.inspect)
        if args.json:
            print(json.dumps(rep, indent=2))
        elif ok:
            print(
                f"[pack_dlss_byo] PASS inspect={args.inspect} | v{rep['manifest_version']} ({rep['arch_tag']}) | "
                f"kernels={rep['kernel_count']} steps={rep['step_count']} | "
                f"weights={rep['weight_bytes'] / 1024.0:.1f} KiB spv={rep['spv_bytes'] / 1024.0:.1f} KiB | "
                f"scratch={rep['scratch_bytes'] / (1024.0 * 1024.0):.1f} MiB | "
                f"est_base_ps5_vram={rep['est_base_ps5_vram_mib']:.1f} MiB | fp16_req={rep['require_fp16']}"
            )
        else:
            print(f"[pack_dlss_byo] FAIL inspect={args.inspect} ({len(errs)} error(s)):", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
        return 0 if ok else 1

    if args.max_render_w < 64 or args.max_render_h < 64 or args.max_render_w > 3840 or args.max_render_h > 2160:
        print("ERROR: --max-render-w/h must be within 64..3840 x 64..2160", file=sys.stderr)
        return 2

    # countervolts/d4r Preset K packer path (--d4r-model <k-model-dir> or --d4r-synth)
    if args.d4r_model is not None or args.d4r_synth:
        try:
            if args.d4r_model is not None:
                off_raw, w_raw, lut_raw = load_d4rk_model_dir(args.d4r_model)
                source_desc = f"d4r-model ({args.d4r_model})"
            else:
                off_raw, w_raw, lut_raw = synthesize_d4rk_buffers(full_lut=True)
                source_desc = "d4r-synth deterministic D4RK0002"
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

        weights_blob = pack_d4rk_container(off_raw, w_raw, lut_raw)
        manifest_text = format_d4rk_manifest("k")
        weights_sha256 = hashlib.sha256(weights_blob).hexdigest()
        lut_tables = len(lut_raw) // D4RK_LUT_1TBL_BYTES

        def write_d4rk_pack(out_dir: Path) -> None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "manifest.ini").write_text(manifest_text, encoding="utf-8")
            (out_dir / "weights.bin").write_bytes(weights_blob)

        if args.out is not None:
            write_d4rk_pack(args.out)
            ok, _rep, errs = inspect_pack_dir(args.out)
            if not ok:
                print(f"ERROR: generated pack failed self-inspect: {errs}", file=sys.stderr)
                return 1
            written_path = str(args.out)
        elif args.dry_run:
            with tempfile.TemporaryDirectory(prefix="prism5_d4rk_") as tmp:
                tmp_dir = Path(tmp)
                write_d4rk_pack(tmp_dir)
                ok, _rep, errs = inspect_pack_dir(tmp_dir)
                if not ok:
                    raise RuntimeError(f"d4r_k dry-run self-inspect failed: {errs}")
            written_path = "(temp-validated-and-cleaned)"
        else:
            default_dir = Path("dlss_k")
            write_d4rk_pack(default_dir)
            written_path = str(default_dir)

        summary = {
            "preset": "k",
            "arch_tag": "d4r_k",
            "manifest_version": OPTI_ML_MANIFEST_V2,
            "require_fp16": 0,
            "source": source_desc,
            "format": "D4RKP501",
            "lut_tables": lut_tables,
            "kernels": len(D4RK_KERNELS),
            "steps": 50,
            "weights_bytes": len(weights_blob),
            "weights_sha256": weights_sha256[:16],
            "est_pack_vram_mib_1440p": 223.0,
            "output_dir": written_path,
        }
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(
                f"[pack_dlss_byo] OK preset=k (d4r_k / D4RKP501) v2 | "
                f"kernels={len(D4RK_KERNELS)} steps=50 lut={lut_tables}tbl | "
                f"weights={len(weights_blob) / 1024.0:.1f} KiB (sha256={weights_sha256[:12]}) | "
                f"est_1440p_vram=223.0 MiB | out={written_path}"
            )
        return 0

    named_tensors: Optional[Dict[str, bytes]] = None
    raw_stream: Optional[bytes] = None
    source_desc = "dry-run synthetic FP16"

    if args.safetensors is not None:
        if not args.safetensors.is_file():
            print(f"ERROR: file not found: {args.safetensors}", file=sys.stderr)
            return 2
        named_tensors = load_safetensors_fp16(args.safetensors)
        source_desc = f"safetensors ({len(named_tensors)} tensors)"
    elif args.npy_dir is not None:
        if not args.npy_dir.is_dir():
            print(f"ERROR: directory not found: {args.npy_dir}", file=sys.stderr)
            return 2
        named_tensors = load_npy_dir_fp16(args.npy_dir)
        source_desc = f"npy-dir ({len(named_tensors)} tensors)"
    elif args.raw_fp16 is not None:
        if not args.raw_fp16.is_file():
            print(f"ERROR: file not found: {args.raw_fp16}", file=sys.stderr)
            return 2
        raw_stream = args.raw_fp16.read_bytes()
        source_desc = f"raw-fp16 ({len(raw_stream)} B)"
    elif args.dll is not None:
        if not args.dll.is_file():
            print(f"ERROR: file not found: {args.dll}", file=sys.stderr)
            return 2
        blob, msg = inspect_local_pe_dll(args.dll)
        if blob is None:
            print(f"INFO: {msg}", file=sys.stderr)
            if not args.dry_run:
                return 3
            source_desc = "dll-inspected + dry-run fallback"
        else:
            raw_stream = blob
            source_desc = f"dll ({msg})"
    elif not args.dry_run:
        print(
            "ERROR: specify one of --safetensors, --npy-dir, --raw-fp16, --dll, or --dry-run",
            file=sys.stderr,
        )
        return 2

    if args.preset == "e":
        arch_tag, kernels, steps, scratch_bytes = build_preset_e_graph(args.max_render_w, args.max_render_h)
        extra_history = 1
    else:
        arch_tag, kernels, steps, scratch_bytes = build_preset_k_graph(args.max_render_w, args.max_render_h)
        extra_history = 1

    weights_blob = pack_weights_and_layout(steps, named_tensors, raw_stream, args.dry_run)
    validate_pack(arch_tag, kernels, steps, scratch_bytes, weights_blob)
    manifest_text = format_manifest(
        args.preset, arch_tag, args.require_fp16, scratch_bytes, extra_history, kernels, steps
    )

    weights_sha256 = hashlib.sha256(weights_blob).hexdigest()
    est_vram_bytes = (scratch_bytes * 2) + len(weights_blob) + (extra_history * 16 * 1024 * 1024)

    def write_pack(out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "manifest.ini").write_text(manifest_text, encoding="utf-8")
        (out_dir / "weights.bin").write_bytes(weights_blob)

    if args.out is not None:
        write_pack(args.out)
        written_path = str(args.out)
    elif args.dry_run:
        with tempfile.TemporaryDirectory(prefix=f"prism5_dlss_{args.preset}_") as tmp:
            tmp_dir = Path(tmp)
            write_pack(tmp_dir)
            # Verify round-trip readback & full --inspect validator pass
            assert (tmp_dir / "manifest.ini").read_text(encoding="utf-8") == manifest_text
            assert (tmp_dir / "weights.bin").stat().st_size == len(weights_blob)
            ok, _rep, errs = inspect_pack_dir(tmp_dir)
            if not ok:
                raise RuntimeError(f"dry-run self-inspect failed: {errs}")
        written_path = "(temp-validated-and-cleaned)"
    else:
        default_dir = Path(f"dlss_{args.preset}")
        write_pack(default_dir)
        written_path = str(default_dir)

    summary = {
        "preset": args.preset,
        "arch_tag": arch_tag,
        "manifest_version": OPTI_ML_MANIFEST_V2,
        "require_fp16": args.require_fp16,
        "source": source_desc,
        "kernels": len(kernels),
        "steps": len(steps),
        "weights_bytes": len(weights_blob),
        "weights_sha256": weights_sha256[:16],
        "scratch_bytes_each": scratch_bytes,
        "est_pack_vram_mib": round(est_vram_bytes / (1024.0 * 1024.0), 1),
        "output_dir": written_path,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"[pack_dlss_byo] OK preset={args.preset} ({arch_tag}) v2 | "
            f"kernels={len(kernels)} steps={len(steps)} | "
            f"weights={len(weights_blob) / 1024.0:.1f} KiB (sha256={weights_sha256[:12]}) | "
            f"scratch={scratch_bytes / (1024.0 * 1024.0):.1f} MiB x2 | "
            f"out={written_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
