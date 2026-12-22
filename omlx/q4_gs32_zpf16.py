# SPDX-License-Identifier: Apache-2.0
"""Learned-grid asymmetric INT4 KV cache (q4_gs32_zpf16).

Implements Muse Glimmer 1.5's dynamic per-token, group-size-32 asymmetric
unsigned 4-bit KV cache quantization with float16 scale and float16
zero-point/bias parameters and no orthogonal rotation:

    x_hat = float(q) * float(scale) + float(bias),   q in {0, ..., 15}

State layout reuses TurboQuantMSEState(norms, indices) so generic cache
bookkeeping (slicing, rollback/trim, growth, batching, SSD persistence) works
without adding a third tensor:

    indices: uint32  (B, H_kv, T, head_dim // 8)        # 8 uint4 nibbles/word
    norms:   float16 (B, H_kv, T, 2 * (head_dim // 32)) # [scales | biases]

For head_dim=128, n_kv_heads=2, and 13 global layers (Glimmer 1.5):
    per K or V per head: 16 * 4 + 8 * 2 = 80 bytes
    per token (K+V, 2 heads, 13 layers): 80 * 2 * 2 * 13 = 4,160 bytes/token
    at 1,048,576 tokens: 4.0625 GiB
"""

from __future__ import annotations

import json
import logging
import struct
from dataclasses import replace
from functools import cache, lru_cache
from pathlib import Path

import mlx.core as mx
from mlx_vlm.turboquant import (
    TurboQuantKVCache,
    TurboQuantMSEState,
    _QuantizedStateProxy,
    _state_length,
    _state_nbytes,
)

from .turboquant_kv import (
    BatchTurboQuantKVCache,
    _growth_step,
    _reserve_state_capacity_nd,
    _slice_state_nd,
    _write_state_nd,
)
from .utils.fatal import is_command_buffer_error

logger = logging.getLogger(__name__)

Q4_GS32_ZPF16_SCHEME = "q4_gs32_zpf16"
Q4_GS32_GROUP_SIZE = 32
Q4_GS32_BITS = 4
Q4_GS32_VALUES_PER_WORD = 32 // Q4_GS32_BITS  # 8

__all__ = [
    "Q4_GS32_ZPF16_SCHEME",
    "Q4_GS32_GROUP_SIZE",
    "Q4_GS32_BITS",
    "Q4Gs32Zpf16Codec",
    "Q4Gs32Zpf16KVCache",
    "BatchQ4Gs32Zpf16KVCache",
    "is_muse_glimmer_int4_checkpoint",
    "with_default_kv_settings",
]

_MIN_NATIVE_TOKENS = 128
_MAX_VERIFY_Q_LEN = 16
# Rows scored per threadgroup by the TensorOps decode kernel.
_MAX_PADDED_ROWS = 16
_MAX_SCORE_ELEMENTS = 16 * 1024 * 1024
_FUSED_QUANTIZE_LAUNCHABLE: dict[tuple, bool] = {}
_DEQUANTIZE_LAUNCHABLE: dict[tuple, bool] = {}
_DECODE_KERNEL_LAUNCHABLE: dict[tuple, bool] = {}
_LEGACY_DECODE_KERNEL_LAUNCHABLE: dict[tuple, bool] = {}


def is_muse_glimmer_int4_checkpoint(model_config: dict | None) -> bool:
    """Return True if ``model_config`` identifies a Muse Glimmer 1.5 INT4 model."""
    if not isinstance(model_config, dict):
        return False
    model_type = str(model_config.get("model_type") or "").lower()
    text_config = model_config.get("text_config") or {}
    text_type = str(text_config.get("model_type") or "").lower()
    if model_type != "muse_glimmer" and text_type != "muse_glimmer_text":
        return False
    qcfg = model_config.get("quantization_config") or model_config.get("quantization")
    if not isinstance(qcfg, dict):
        return False
    bits = qcfg.get("bits")
    if bits != 4:
        return False
    # Mixed-precision (oQ) exports also report a 4-bit base width, but carry
    # 5/6-bit layer overrides; the QAD INT4 export only uses 4 and 8.
    if any(
        isinstance(v, dict) and v.get("bits") not in (None, 4, 8)
        for v in qcfg.values()
    ):
        return False
    layer_types = text_config.get("layer_types") or model_config.get("layer_types") or []
    return "full_attention" in layer_types


def with_default_kv_settings(settings, model_path):
    """Turn on the trained KV cache for Glimmer 1.5 INT4 when KV is unset.

    ``turboquant_kv_enabled`` of ``None`` means the user never chose, while
    ``False`` is an explicit opt-out. Returns ``settings`` unchanged unless the
    default applies.
    """
    if settings.turboquant_kv_enabled is not None or settings.vlm_mtp_enabled:
        return settings
    if not model_path:
        return settings
    try:
        config = json.loads((Path(model_path) / "config.json").read_text("utf-8"))
    except (OSError, ValueError):
        return settings
    if not is_muse_glimmer_int4_checkpoint(config):
        return settings
    return replace(
        settings,
        turboquant_kv_enabled=True,
        turboquant_kv_scheme="q4_gs32_zpf16",
        turboquant_kv_bits=4.0,
        turboquant_skip_last=False,
    )


def _float_bits(value: float) -> int:
    return struct.unpack("I", struct.pack("f", float(value)))[0]


# ---------------------------------------------------------------------------
# Metal kernels
# ---------------------------------------------------------------------------


_FUSED_QUANTIZE_SOURCE = r"""
    constexpr uint kGroupSize = 32u;
    constexpr uint kWordsPerGroup = 4u;  // 32 uint4 values packed into 4 uint32 words
    constexpr uint kNumGroups = Dim / kGroupSize;
    constexpr uint kPackedWidth = Dim / 8u;

    uint tid = thread_position_in_threadgroup.x;
    uint g = tid / kGroupSize;
    uint lane = thread_index_in_simdgroup;  // 0..31 within each group of 32
    uint row = threadgroup_position_in_grid.x;
    uint is_value = threadgroup_position_in_grid.y;

    long in_off = 0;
    uint r = row;
    if (is_value) {
        for (int axis = 2; axis >= 0; --axis) {
            uint coord = r % uint(values_shape[axis]);
            r /= uint(values_shape[axis]);
            in_off += long(coord) * long(values_strides[axis]);
        }
        in_off += long(tid) * long(values_strides[3]);
    } else {
        for (int axis = 2; axis >= 0; --axis) {
            uint coord = r % uint(keys_shape[axis]);
            r /= uint(keys_shape[axis]);
            in_off += long(coord) * long(keys_strides[axis]);
        }
        in_off += long(tid) * long(keys_strides[3]);
    }

    float x = is_value
        ? static_cast<float>(values[in_off])
        : static_cast<float>(keys[in_off]);

    if (NormK && !is_value) {
        threadgroup float sq_shared[kNumGroups];
        float sg_sq = simd_sum(x * x);
        if (lane == 0u) {
            sq_shared[g] = sg_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total_sq = 0.0f;
        for (uint gi = 0u; gi < kNumGroups; ++gi) {
            total_sq += sq_shared[gi];
        }
        float inv_rms = metal::rsqrt(total_sq * (1.0f / float(Dim)) + norm_params[0]);
        x = static_cast<float>(static_cast<KeyType>(x * inv_rms));
    }

    float mn = simd_min(x);
    float mx_val = simd_max(x);
    half scale_h = static_cast<half>((mx_val - mn) * (1.0f / 15.0f));
    half bias_h = static_cast<half>(mn);

    if (lane == 0u) {
        uint meta_base = row * (2u * kNumGroups);
        if (is_value) {
            value_norms[meta_base + g] = scale_h;
            value_norms[meta_base + kNumGroups + g] = bias_h;
        } else {
            key_norms[meta_base + g] = scale_h;
            key_norms[meta_base + kNumGroups + g] = bias_h;
        }
    }

    float scale = static_cast<float>(scale_h);
    float bias = static_cast<float>(bias_h);
    uint q = 0u;
    if (scale > 0.0f) {
        float qf = rint(clamp((x - bias) / scale, 0.0f, 15.0f));
        q = static_cast<uint>(qf) & 0xFu;
    }

    // Pack 8 consecutive lanes into one uint32 word (little-endian nibbles).
    uint sub = lane & 7u;
    uint shifted = q << (sub * 4u);
    shifted |= simd_shuffle_xor(shifted, 1u);
    shifted |= simd_shuffle_xor(shifted, 2u);
    shifted |= simd_shuffle_xor(shifted, 4u);
    if (sub == 0u) {
        uint word_idx = g * kWordsPerGroup + (lane >> 3u);
        if (is_value) {
            value_packed[row * kPackedWidth + word_idx] = shifted;
        } else {
            key_packed[row * kPackedWidth + word_idx] = shifted;
        }
    }
"""

_FUSED_QUANTIZE_DEQ_SOURCE = _FUSED_QUANTIZE_SOURCE + r"""
    float deq = static_cast<float>(q) * scale + bias;
    if (is_value) {
        value_deq[row * Dim + tid] = static_cast<DeqType>(deq);
    } else {
        key_deq[row * Dim + tid] = static_cast<DeqType>(deq);
    }
"""


@cache
def _fused_quantize_kernel(dim: int, emit_dequant: bool = False):
    if (
        not (hasattr(mx, "metal") and mx.metal.is_available())
        or dim < 32
        or dim > 512
        or dim % 32 != 0
    ):
        return None
    if emit_dequant:
        return mx.fast.metal_kernel(
            name=f"q4_gs32_zpf16_fused_kv_quantize_deq_d{dim}",
            input_names=["keys", "values", "norm_params"],
            output_names=[
                "key_norms",
                "key_packed",
                "value_norms",
                "value_packed",
                "key_deq",
                "value_deq",
            ],
            ensure_row_contiguous=False,
            source=_FUSED_QUANTIZE_DEQ_SOURCE,
        )
    return mx.fast.metal_kernel(
        name=f"q4_gs32_zpf16_fused_kv_quantize_d{dim}",
        input_names=["keys", "values", "norm_params"],
        output_names=["key_norms", "key_packed", "value_norms", "value_packed"],
        ensure_row_contiguous=False,
        source=_FUSED_QUANTIZE_SOURCE,
    )


_NORM_PARAMS_CACHE: dict[float, mx.array] = {}


def _get_norm_params(eps: float) -> mx.array:
    key = float(eps)
    arr = _NORM_PARAMS_CACHE.get(key)
    if arr is None:
        arr = mx.array([key], dtype=mx.float32)
        mx.eval(arr)
        _NORM_PARAMS_CACHE[key] = arr
    return arr


_DEQUANTIZE_SOURCE = r"""
    constexpr uint kGroupSize = 32u;
    constexpr uint kNumGroups = Dim / kGroupSize;
    constexpr uint kPackedWidth = Dim / 8u;

    uint index = thread_position_in_grid.x;
    uint total_rows = 1u;
    for (int axis = 0; axis < Rank; ++axis) {
        total_rows *= norms_shape[axis];
    }
    uint size = total_rows * Dim;
    if (index >= size) return;

    uint row = index / Dim;
    uint d = index % Dim;
    uint g = d / kGroupSize;
    uint word_col = d >> 3u;
    uint nibble = (d & 7u) * 4u;

    long packed_off = long(word_col) * long(packed_strides[Rank]);
    long norm_off = 0;
    uint r = row;
    for (int axis = Rank - 1; axis >= 0; --axis) {
        uint coord = r % norms_shape[axis];
        r /= norms_shape[axis];
        packed_off += long(coord) * long(packed_strides[axis]);
        norm_off += long(coord) * long(norms_strides[axis]);
    }
    long meta_stride = long(norms_strides[Rank]);
    float scale = static_cast<float>(norms[norm_off + long(g) * meta_stride]);
    float bias = static_cast<float>(norms[norm_off + long(kNumGroups + g) * meta_stride]);
    uint code = (packed[packed_off] >> nibble) & 0xFu;
    output[index] = static_cast<Output>(static_cast<float>(code) * scale + bias);
"""


@cache
def _dequantize_kernel():
    if not (hasattr(mx, "metal") and mx.metal.is_available()):
        return None
    return mx.fast.metal_kernel(
        name="q4_gs32_zpf16_dequantize",
        input_names=["packed", "norms"],
        output_names=["output"],
        ensure_row_contiguous=False,
        source=_DEQUANTIZE_SOURCE,
    )


# TensorOps (MetalPerformancePrimitives) tiled decode / small-verify attention.
# One threadgroup handles a ChunkRows slice of a KV head's
# (repeat, query_position) rows across a partition of token tiles. Each KV
# tile of BK tokens is unpacked and dequantized ONCE into a shared threadgroup
# tile (x_hat = q * scale + bias) and then reused by every GQA row and both
# matmuls via matmul2d (QK and AV), replacing the per-GQA-head scalar dot
# products of the earlier two-pass kernel.
# Legacy 2-pass scalar decode / small-verify attention kernel.
# Each threadgroup keeps all GQA heads of one KV head together, unpacking each
# KV token once per simdgroup in registers: it stays the faster path for
# multi-row verify blocks (L>1) where the TensorOps tile kernel would split the
# rows across many threadgroups and re-read the KV cache per chunk.
_DECODE_2PASS1_SOURCE = r"""
    constexpr uint kGroupSize = 32u;
    constexpr uint kNumGroups = Dim / kGroupSize;
    constexpr uint kPackedWidth = Dim / 8u;
    constexpr uint kElemsPerLane = Dim / 32u;  // 4 for dim=128

    uint kv_head = threadgroup_position_in_grid.x;
    uint batch = threadgroup_position_in_grid.y;
    uint block = threadgroup_position_in_grid.z;
    uint lane = thread_index_in_simdgroup;
    uint gqa_idx = thread_position_in_threadgroup.y;

    uint kv_heads = uint(key_norms_shape[1]);
    int visible = params[0];
    int blocks = params[1];
    float attn_scale = as_type<float>(params[2]);
    int causal = params[3];
    int start = valid_starts[batch];
    int valid_end = min(visible, valid_ends[batch]);

    uint bh = batch * kv_heads + kv_head;
    uint bqh = batch * kv_heads * RepeatCount + kv_head * RepeatCount + gqa_idx;

    float q[QRows][kElemsPerLane];
    uint d_base = lane * kElemsPerLane;
    for (int r = 0; r < QRows; ++r) {
        const device QType* qr = queries + (bqh * QRows + r) * Dim + d_base;
        for (uint i = 0; i < kElemsPerLane; ++i) {
            q[r][i] = static_cast<float>(qr[i]) * attn_scale;
        }
    }

    float o[QRows][kElemsPerLane];
    float max_score[QRows];
    float sum_exp[QRows];
    for (int r = 0; r < QRows; ++r) {
        max_score[r] = -INFINITY;
        sum_exp[r] = 0.0f;
        for (uint i = 0; i < kElemsPerLane; ++i) {
            o[r][i] = 0.0f;
        }
    }

    uint g = d_base / kGroupSize;
    uint word_base = d_base >> 3u;
    uint nibble_base = (d_base & 7u) * 4u;

    // Direct strided addressing avoids per-step mx.contiguous copies on
    // sliced views of the step-allocated KV buffers.
    const device uint* k_pk_base = key_packed
        + long(batch) * long(key_packed_strides[0])
        + long(kv_head) * long(key_packed_strides[1])
        + long(word_base) * long(key_packed_strides[3]);
    long k_pk_t_stride = long(key_packed_strides[2]);
    const device half* k_nm_base = key_norms
        + long(batch) * long(key_norms_strides[0])
        + long(kv_head) * long(key_norms_strides[1]);
    long k_nm_t_stride = long(key_norms_strides[2]);
    long k_nm_m_stride = long(key_norms_strides[3]);

    const device uint* v_pk_base = val_packed
        + long(batch) * long(val_packed_strides[0])
        + long(kv_head) * long(val_packed_strides[1])
        + long(word_base) * long(val_packed_strides[3]);
    long v_pk_t_stride = long(val_packed_strides[2]);
    const device half* v_nm_base = val_norms
        + long(batch) * long(val_norms_strides[0])
        + long(kv_head) * long(val_norms_strides[1]);
    long v_nm_t_stride = long(val_norms_strides[2]);
    long v_nm_m_stride = long(val_norms_strides[3]);

    int q_pos_base = valid_end - QRows;
    for (int t = start + int(block); t < valid_end; t += blocks) {
        // Dequantize K/V in registers (all kElemsPerLane elements lie inside one
        // group of 32 and one uint32 word when kElemsPerLane <= 8).
        long k_nm_off = long(t) * k_nm_t_stride;
        long v_nm_off = long(t) * v_nm_t_stride;
        float ks = static_cast<float>(k_nm_base[k_nm_off + long(g) * k_nm_m_stride]);
        float kb = static_cast<float>(k_nm_base[k_nm_off + long(kNumGroups + g) * k_nm_m_stride]);
        float vs = static_cast<float>(v_nm_base[v_nm_off + long(g) * v_nm_m_stride]);
        float vb = static_cast<float>(v_nm_base[v_nm_off + long(kNumGroups + g) * v_nm_m_stride]);

        uint kw = k_pk_base[long(t) * k_pk_t_stride];
        uint vw = v_pk_base[long(t) * v_pk_t_stride];

        float k_el[kElemsPerLane];
        float v_el[kElemsPerLane];
        for (uint i = 0; i < kElemsPerLane; ++i) {
            uint shift = nibble_base + i * 4u;
            uint kcode = (kw >> shift) & 0xFu;
            uint vcode = (vw >> shift) & 0xFu;
            k_el[i] = static_cast<float>(kcode) * ks + kb;
            v_el[i] = static_cast<float>(vcode) * vs + vb;
        }

        int first_row = causal ? (t - q_pos_base) : 0;
        for (int r = 0; r < QRows; ++r) {
            float dot = 0.0f;
            for (uint i = 0; i < kElemsPerLane; ++i) {
                dot += q[r][i] * k_el[i];
            }
            float score = simd_sum(dot);
            if (r >= first_row) {
                float new_max = max(max_score[r], score);
                float factor = isinf(max_score[r]) ? 0.0f : fast::exp(max_score[r] - new_max);
                float p = fast::exp(score - new_max);
                max_score[r] = new_max;
                sum_exp[r] = sum_exp[r] * factor + p;
                for (uint i = 0; i < kElemsPerLane; ++i) {
                    o[r][i] = o[r][i] * factor + p * v_el[i];
                }
            }
        }
    }

    for (int r = 0; r < QRows; ++r) {
        long row_out = long(bqh) * QRows + r;
        long slot = row_out * blocks + block;
        if (lane == 0u) {
            out_sums[slot] = sum_exp[r];
            out_maxs[slot] = max_score[r];
        }
        for (uint i = 0; i < kElemsPerLane; ++i) {
            out_acc[slot * Dim + d_base + i] = o[r][i];
        }
    }
"""

_DECODE_2PASS2_SOURCE = r"""
    uint d = thread_index_in_threadgroup;
    uint row = threadgroup_position_in_grid.x;
    int blocks = params[1];

    threadgroup float global_m;
    threadgroup float global_l;
    if (d == 0u) {
        float m = -INFINITY;
        for (int b = 0; b < blocks; ++b) {
            long idx = long(row) * blocks + b;
            if (in_sums[idx] > 0.0f) {
                m = max(m, in_maxs[idx]);
            }
        }
        float l = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            long idx = long(row) * blocks + b;
            if (in_sums[idx] > 0.0f) {
                l += in_sums[idx] * fast::exp(in_maxs[idx] - m);
            }
        }
        global_m = m;
        global_l = l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        long idx = long(row) * blocks + b;
        if (in_sums[idx] > 0.0f) {
            acc += in_acc[idx * Dim + d] * fast::exp(in_maxs[idx] - global_m);
        }
    }
    float out_val = (global_l > 0.0f) ? (acc / global_l) : 0.0f;
    output[long(row) * Dim + d] = static_cast<OutType>(out_val);
"""


@cache
def _decode_2pass1_kernel(dim: int):
    if (
        not (hasattr(mx, "metal") and mx.metal.is_available())
        or dim < 32
        or dim > 256
        or dim % 32 != 0
        or (dim // 32) > 8
    ):
        return None
    return mx.fast.metal_kernel(
        name=f"q4_gs32_zpf16_decode_2pass1_d{dim}",
        input_names=[
            "queries",
            "key_norms",
            "key_packed",
            "val_norms",
            "val_packed",
            "valid_starts",
            "valid_ends",
            "params",
        ],
        output_names=["out_acc", "out_sums", "out_maxs"],
        ensure_row_contiguous=False,
        source=_DECODE_2PASS1_SOURCE,
    )


@cache
def _decode_2pass2_kernel(dim: int):
    if not (hasattr(mx, "metal") and mx.metal.is_available()):
        return None
    return mx.fast.metal_kernel(
        name=f"q4_gs32_zpf16_decode_2pass2_d{dim}",
        input_names=["in_acc", "in_sums", "in_maxs", "params"],
        output_names=["output"],
        source=_DECODE_2PASS2_SOURCE,
    )


def _decode_blocks(tokens: int) -> int:
    if tokens <= 2048:
        return 32
    if tokens <= 8192:
        return 64
    if tokens <= 32768:
        return 128
    if tokens <= 65536:
        return 256
    return 512


_MPP_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Register staging for one 32-dim KV group (4 packed uint32 words, fp16
// scale, fp16 bias) so device loads can be prefetched ahead of the tile that
// consumes them.
struct Q4GroupData {
    uint w0, w1, w2, w3;
    half s, b;
};

template <int NumGroups>
METAL_FUNC Q4GroupData q4_load_group(
    const device half* norms,
    const device uint* packed,
    int t,
    int tokens,
    int n_token_stride,
    int n_meta_stride,
    int p_token_stride,
    int p_word_stride,
    int g) {
    Q4GroupData d;
    d.w0 = 0u;
    d.w1 = 0u;
    d.w2 = 0u;
    d.w3 = 0u;
    d.s = half(0.0f);
    d.b = half(0.0f);
    if (t < tokens) {
        d.s = norms[long(t) * n_token_stride + long(g) * n_meta_stride];
        d.b = norms[
            long(t) * n_token_stride + long(NumGroups + g) * n_meta_stride];
        long base = long(t) * p_token_stride + long(g * 4) * p_word_stride;
        d.w0 = packed[base];
        d.w1 = packed[base + long(p_word_stride)];
        d.w2 = packed[base + long(p_word_stride) * 2];
        d.w3 = packed[base + long(p_word_stride) * 3];
    }
    return d;
}

// Unpack and dequantize one staged group into the shared half tile with an
// 8-half padded token stride (dim+8). The 4-word rotation per group keeps
// half2 stores spread across threadgroup banks.
template <int Dim, int NumGroups>
METAL_FUNC void q4_store_group(
    threadgroup uint* tile_words, int c, int g, Q4GroupData d) {
    constexpr int PaddedPairs = (Dim + 8) / 2;
    threadgroup uint* dst = tile_words + c * PaddedPairs + g * 16;
    half2 s2 = half2(d.s, d.s);
    half2 b2 = half2(d.b, d.b);
    for (int k = 0; k < 4; ++k) {
        int wi = (k + g) & 3;
        uint word = wi == 0 ? d.w0 : (wi == 1 ? d.w1 : (wi == 2 ? d.w2 : d.w3));
        threadgroup uint* out = dst + wi * 4;
        for (int q = 0; q < 4; ++q) {
            // Convert two 4-bit codes to half2 via the 1024.0 mantissa trick
            // (half bits 0x6400 hold 1024.0 with 1.0 ulp in the low mantissa).
            uint b = (word >> (q * 8)) & 0xFFu;
            uint spread = (b | (b << 12)) & 0x000F000Fu;
            half2 codes = as_type<half2>(0x64006400u | spread) -
                half2(half(1024.0f), half(1024.0f));
            union {
                half2 h;
                uint u;
            } pair;
            pair.h = codes * s2 + b2;
            out[q] = pair.u;
        }
    }
}

// One threadgroup handles a ChunkRows slice of a KV head's (repeat, query
// position) rows across a partition of BK-token tiles. Each KV tile is
// unpacked and dequantized once into the shared half tile (x_hat = q*s + b)
// and reused by every GQA row via matmul2d for both QK and AV. Per-thread
// loads of the next group are issued ahead of the consuming math so DRAM
// latency overlaps the tensor ops and barriers.
template <int Dim, int Repeats, int QueryLength, int ChunkRows, int Chunks,
          int PaddedRows, int Warps, int NumKvHeads,
          typename QType>
METAL_FUNC void q4_attention_impl(
    const device QType* queries,
    int q_stride_batch,
    int q_stride_head,
    int q_stride_pos,
    const device half* key_norms,
    const device uint* key_packed,
    int kn_token_stride,
    int kn_meta_stride,
    int kp_token_stride,
    int kp_word_stride,
    const device half* value_norms,
    const device uint* value_packed,
    int vn_token_stride,
    int vn_meta_stride,
    int vp_token_stride,
    int vp_word_stride,
    device float* partials,
    device float* sums,
    device float* maxs,
    int tokens,
    int blocks,
    int valid_start,
    int valid_end,
    bool causal,
    float attention_scale,
    uint tid,
    uint sg,
    uint3 group,
    threadgroup half* q_tile,
    threadgroup float* scores,
    threadgroup half* probabilities,
    threadgroup uint* kv_tile_words,
    threadgroup float* row_m,
    threadgroup float* row_l,
    threadgroup float* row_factor,
    threadgroup float* query_scales,
    threadgroup int* row_limits,
    threadgroup int* row_active) {
    constexpr int BK = 64;
    constexpr int NumGroups = Dim / 32;
    constexpr int ActiveRows = ChunkRows;
    constexpr int TotalRows = Repeats * QueryLength;
    constexpr int OutDim = Dim / Warps;
    constexpr int NumThreads = 32 * Warps;
    constexpr int QKWarps = BK % Warps == 0 ? Warps : (Warps >= 2 ? 2 : 1);
    constexpr int QKCols = BK / QKWarps;
    constexpr int KVStride = Dim + 8;
    static_assert(
        BK * NumGroups == NumThreads,
        "prefetch pipeline requires one KV group per thread");

    int row_base = (int(group.x) % Chunks) * ChunkRows;
    int bh = int(group.y) * NumKvHeads + int(group.x);
    int block = int(group.z);
    int ntiles = (tokens + BK - 1) / BK;
    int tiles_per_block = (ntiles + blocks - 1) / blocks;
    int tile_begin = block * tiles_per_block;
    int tile_end = min(ntiles, tile_begin + tiles_per_block);

    if (tile_begin >= tile_end) {
        for (int i = int(tid); i < ActiveRows * Dim; i += NumThreads) {
            int row = bh * ActiveRows + i / Dim;
            partials[(row * blocks + block) * Dim + i % Dim] = 0.0f;
        }
        for (int row = int(tid); row < ActiveRows; row += NumThreads) {
            int idx = (bh * ActiveRows + row) * blocks + block;
            sums[idx] = 0.0f;
            maxs[idx] = 0.0f;
        }
        return;
    }

    for (int row = int(tid); row < PaddedRows; row += NumThreads) {
        row_m[row] = -INFINITY;
        row_l[row] = 0.0f;
        row_factor[row] = 0.0f;
        int global_row = row_base + row;
        if (row < ActiveRows && global_row < TotalRows) {
            int position = global_row % QueryLength;
            row_limits[row] = causal
                ? (valid_end - QueryLength + position + 1) : valid_end;
            row_active[row] = 1;
        } else {
            row_limits[row] = 0;
            row_active[row] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using HTensor = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    HTensor q_tensor(q_tile, dextents<int, 2>{Dim, PaddedRows});
    HTensor kv_tensor(
        reinterpret_cast<threadgroup half*>(kv_tile_words),
        dextents<int, 2>{Dim, BK},
        array<int, 2>{1, KVStride});
    HTensor p_tensor(probabilities, dextents<int, 2>{BK, PaddedRows});

    constexpr auto av_desc = matmul2d_descriptor(
        PaddedRows, OutDim, BK, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<av_desc, execution_simdgroup> av_op;
    auto v_slice = kv_tensor.template slice<OutDim, BK>(
        int(sg) * OutDim, 0);
    auto output_tile = av_op.template get_destination_cooperative_tensor<
        decltype(p_tensor), decltype(v_slice), float>();
    for (short i = 0; i < output_tile.get_capacity(); ++i)
        output_tile[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One group per thread for dim=128/BK=64/Warps=8.
    int c = int(tid) / NumGroups;
    int g = int(tid) % NumGroups;

    Q4GroupData k_cur = q4_load_group<NumGroups>(
        key_norms,
        key_packed,
        tile_begin * BK + c,
        tokens,
        kn_token_stride,
        kn_meta_stride,
        kp_token_stride,
        kp_word_stride,
        g);

    for (int tile_idx = tile_begin; tile_idx < tile_end; ++tile_idx) {
        int token = tile_idx * BK;
        int tile_valid_start = max(token, valid_start);
        int tile_valid_end = min(min(token + BK, tokens), valid_end);

        q4_store_group<Dim, NumGroups>(kv_tile_words, c, g, k_cur);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Prefetch the V group while QK matmul and softmax run.
        Q4GroupData v_cur = q4_load_group<NumGroups>(
            value_norms,
            value_packed,
            token + c,
            tokens,
            vn_token_stride,
            vn_meta_stride,
            vp_token_stride,
            vp_word_stride,
            g);

        if (int(sg) < QKWarps) {
            constexpr auto qk_desc = matmul2d_descriptor(
                PaddedRows, QKCols, Dim, false, true, false);
            matmul2d<qk_desc, execution_simdgroup> qk_op;
            auto q_slice = q_tensor.template slice<Dim, PaddedRows>(0, 0);
            auto k_slice = kv_tensor.template slice<Dim, QKCols>(
                0, int(sg) * QKCols);
            auto score_tile = qk_op.template get_destination_cooperative_tensor<
                decltype(q_slice), decltype(k_slice), float>();
            qk_op.run(q_slice, k_slice, score_tile);
            for (short i = 0; i < score_tile.get_capacity(); ++i) {
                if (score_tile.is_valid_element(i)) {
                    auto coord = score_tile.get_multidimensional_index(i);
                    int column = int(sg) * QKCols + coord[0];
                    int row = coord[1];
                    int absolute_token = token + column;
                    scores[row * BK + column] =
                        row < ActiveRows && row_active[row] &&
                        absolute_token >= tile_valid_start &&
                        absolute_token < tile_valid_end &&
                        absolute_token < row_limits[row]
                        ? score_tile[i] * query_scales[row] * attention_scale
                        : -INFINITY;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            // Online softmax: 16 lanes per row, tile max/sum via half-simd shuffles.
            constexpr int SoftmaxLanes = 16;
            constexpr int ColsPerLane = BK / SoftmaxLanes;
            constexpr int RowsPerPass = NumThreads / SoftmaxLanes;
            int lane = int(tid) % SoftmaxLanes;
            int first_column = lane * ColsPerLane;
            for (int row = int(tid) / SoftmaxLanes;
                 row < PaddedRows; row += RowsPerPass) {
                if (row >= ActiveRows) {
                    for (int cc = 0; cc < ColsPerLane; ++cc)
                        probabilities[row * BK + first_column + cc] = half(0.0f);
                    continue;
                }
                float tile_m = -INFINITY;
                for (int cc = 0; cc < ColsPerLane; ++cc)
                    tile_m = max(tile_m, scores[row * BK + first_column + cc]);
                for (ushort offset = SoftmaxLanes / 2; offset > 0; offset >>= 1)
                    tile_m = max(tile_m, simd_shuffle_xor(tile_m, offset));
                float old_m = row_m[row];
                if (isinf(tile_m)) {
                    for (int cc = 0; cc < ColsPerLane; ++cc)
                        probabilities[row * BK + first_column + cc] = half(0.0f);
                    if (lane == 0)
                        row_factor[row] = 1.0f;
                } else {
                    float new_m = max(old_m, tile_m);
                    float factor = isinf(old_m) ? 0.0f : fast::exp(old_m - new_m);
                    float part = 0.0f;
                    for (int cc = 0; cc < ColsPerLane; ++cc) {
                        int column = first_column + cc;
                        float score = scores[row * BK + column];
                        bool active = !isinf(score);
                        float weight = active ? fast::exp(score - new_m) : 0.0f;
                        part += weight;
                        probabilities[row * BK + column] = half(weight);
                    }
                    for (ushort offset = SoftmaxLanes / 2; offset > 0; offset >>= 1)
                        part += simd_shuffle_xor(part, offset);
                    if (lane == 0) {
                        row_m[row] = new_m;
                        row_l[row] = row_l[row] * factor + part;
                        row_factor[row] = factor;
                    }
                }
            }
        }

        // Write the prefetched V tile into the shared buffer (K was finished
        // by the QK barrier above), then prefetch the next tile's K group.
        q4_store_group<Dim, NumGroups>(kv_tile_words, c, g, v_cur);
        if (tile_idx + 1 < tile_end) {
            k_cur = q4_load_group<NumGroups>(
                key_norms,
                key_packed,
                token + BK + c,
                tokens,
                kn_token_stride,
                kn_meta_stride,
                kp_token_stride,
                kp_word_stride,
                g);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short i = 0; i < output_tile.get_capacity(); ++i) {
            auto coord = output_tile.get_multidimensional_index(i);
            if (output_tile.is_valid_element(i))
                output_tile[i] *= row_factor[coord[1]];
        }
        av_op.run(p_tensor, v_slice, output_tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (int(tid) < ActiveRows) {
        int idx = (bh * ActiveRows + int(tid)) * blocks + block;
        sums[idx] = row_l[tid];
        maxs[idx] = row_m[tid];
    }
    for (short i = 0; i < output_tile.get_capacity(); ++i) {
        auto coord = output_tile.get_multidimensional_index(i);
        if (output_tile.is_valid_element(i) && coord[1] < ActiveRows) {
            int row = bh * ActiveRows + coord[1];
            int dimension = int(sg) * OutDim + coord[0];
            partials[(row * blocks + block) * Dim + dimension] = output_tile[i];
        }
    }
}
"""

_MPP_ATTENTION_SOURCE = r"""
    uint tid = thread_index_in_threadgroup;
    uint3 group = threadgroup_position_in_grid;
    constexpr int BK = 64;
    constexpr int NumGroups = Dim / 32;
    constexpr int ActiveRows = ChunkRows;
    constexpr int TotalRows = Repeats * QueryLength;
    threadgroup half q_tile[PaddedRows * Dim];
    threadgroup float scores[PaddedRows * BK];
    threadgroup half probabilities[PaddedRows * BK];
    threadgroup uint kv_tile[BK * (Dim + 8) / 2];
    threadgroup float row_m[PaddedRows];
    threadgroup float row_l[PaddedRows];
    threadgroup float row_factor[PaddedRows];
    threadgroup float query_scales[PaddedRows];
    threadgroup int row_limits[PaddedRows];
    threadgroup int row_active[PaddedRows];

    int batch = int(group.y);
    int kv_head = int(group.x) / Chunks;
    int row_base = (int(group.x) % Chunks) * ChunkRows;
    if (int(tid) < PaddedRows) {
        int row = int(tid);
        float maximum = 0.0f;
        if (row < ActiveRows && row_base + row < TotalRows) {
            int head = kv_head * Repeats + (row_base + row) / QueryLength;
            int position = (row_base + row) % QueryLength;
            for (int d = 0; d < Dim; ++d)
                maximum = max(maximum, abs(float(queries[
                    batch * queries_strides[0] + head * queries_strides[1] +
                    position * queries_strides[2] + d])));
        }
        query_scales[row] = max(1.0f, maximum / 60000.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < PaddedRows * Dim; i += 32 * Warps) {
        int row = i / Dim;
        if (row < ActiveRows && row_base + row < TotalRows) {
            int head = kv_head * Repeats + (row_base + row) / QueryLength;
            int position = (row_base + row) % QueryLength;
            q_tile[i] = half(queries[
                batch * queries_strides[0] + head * queries_strides[1] +
                position * queries_strides[2] + i % Dim] / query_scales[row]);
        } else {
            q_tile[i] = half(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int tokens = int(params[0]);
    int blocks = int(params[1]);
    float attention_scale = as_type<float>(params[2]);
    bool causal = bool(params[3]);
    q4_attention_impl<
        Dim, Repeats, QueryLength, ChunkRows, Chunks, PaddedRows, Warps,
        NumKvHeads, QType>(
        queries,
        int(queries_strides[0]),
        int(queries_strides[1]),
        int(queries_strides[2]),
        key_norms + long(batch) * long(key_norms_strides[0]) +
            long(kv_head) * long(key_norms_strides[1]),
        key_packed + long(batch) * long(key_packed_strides[0]) +
            long(kv_head) * long(key_packed_strides[1]),
        int(key_norms_strides[2]),
        int(key_norms_strides[3]),
        int(key_packed_strides[2]),
        int(key_packed_strides[3]),
        value_norms + long(batch) * long(value_norms_strides[0]) +
            long(kv_head) * long(value_norms_strides[1]),
        value_packed + long(batch) * long(value_packed_strides[0]) +
            long(kv_head) * long(value_packed_strides[1]),
        int(value_norms_strides[2]),
        int(value_norms_strides[3]),
        int(value_packed_strides[2]),
        int(value_packed_strides[3]),
        partials,
        sums,
        maxs,
        tokens,
        blocks,
        int(valid_starts[batch]),
        int(valid_ends[batch]),
        causal,
        attention_scale,
        tid,
        simdgroup_index_in_threadgroup,
        group,
        q_tile,
        scores,
        probabilities,
        kv_tile,
        row_m,
        row_l,
        row_factor,
        query_scales,
        row_limits,
        row_active);
"""

_MPP_REDUCE_SOURCE = r"""
    constexpr int MaxBlocks = 512;
    uint dimension = thread_index_in_threadgroup;
    uint row = threadgroup_position_in_grid.x;
    int blocks = int(params[1]);
    threadgroup float global_m;
    threadgroup float global_l;
    threadgroup float weights[MaxBlocks];
    if (dimension == 0u) {
        float maximum = -INFINITY;
        for (int block = 0; block < blocks; ++block) {
            int idx = int(row) * blocks + block;
            if (sums[idx] > 0.0f)
                maximum = max(maximum, maxs[idx]);
        }
        global_m = maximum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scale factors are computed once per block and broadcast to every
    // dimension thread instead of recomputing exp() Dim times per block.
    for (int block = int(dimension); block < blocks; block += Dim) {
        int idx = int(row) * blocks + block;
        weights[block] = sums[idx] > 0.0f
            ? fast::exp(maxs[idx] - global_m) : 0.0f;
    }
    if (dimension == 0u) {
        float normalizer = 0.0f;
        for (int block = 0; block < blocks; ++block) {
            int idx = int(row) * blocks + block;
            if (sums[idx] > 0.0f)
                normalizer += sums[idx] * weights[block];
        }
        global_l = normalizer;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float value = 0.0f;
    for (int block = 0; block < blocks; ++block) {
        int idx = int(row) * blocks + block;
        value += partials[idx * Dim + int(dimension)] * weights[block];
    }
    output[int(row) * Dim + int(dimension)] = static_cast<OutType>(
        global_l > 0.0f ? value / global_l : 0.0f);
"""


@cache
def _mpp_attention_kernel(
    dim: int,
    repeats: int,
    query_length: int,
    chunk_rows: int,
    chunks: int,
    padded_rows: int,
    warps: int,
    kv_heads: int,
):
    return mx.fast.metal_kernel(
        name=(
            f"q4_gs32_zpf16_mpp_d{dim}_r{repeats}_l{query_length}_"
            f"c{chunk_rows}x{chunks}_m{padded_rows}_w{warps}_h{kv_heads}"
        ),
        input_names=[
            "queries",
            "key_norms",
            "key_packed",
            "value_norms",
            "value_packed",
            "valid_starts",
            "valid_ends",
            "params",
        ],
        output_names=["partials", "sums", "maxs"],
        header=_MPP_HEADER,
        source=_MPP_ATTENTION_SOURCE,
        ensure_row_contiguous=False,
        compile_options={"math_mode": "fast"},
    )


@cache
def _mpp_reduce_kernel(dim: int):
    return mx.fast.metal_kernel(
        name=f"q4_gs32_zpf16_mpp_reduce_d{dim}",
        input_names=["partials", "sums", "maxs", "params"],
        output_names=["output"],
        header="using namespace metal;\n",
        source=_MPP_REDUCE_SOURCE,
        ensure_row_contiguous=False,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(maxsize=1)
def _tensor_ops_available() -> bool:
    # Systems without Metal TensorOps fail the first launch -> fallback path.
    return hasattr(mx, "metal") and mx.metal.is_available()


def _padded_rows(active_rows: int) -> int:
    return max(8, ((active_rows + 7) // 8) * 8)


def _attention_warps(dim: int) -> int:
    # dim=128 uses 8 warps (256 threads) so each thread owns exactly one
    # 32-dim KV group for the prefetch pipeline (BK=64, 4 groups/tile).
    if dim == 128:
        return 8
    if dim <= 64:
        return 1
    if dim == 96:
        return 3
    return 4


def _attention_blocks(tokens: int, kv_heads: int, dim: int) -> int:
    bk = 64 if dim <= 128 else 32
    token_tiles = (tokens + bk - 1) // bk
    target_groups = 256 if dim <= 64 else 168
    # The reduction kernel precomputes per-block softmax weights in a fixed
    # 512-entry threadgroup array.
    blocks = min(token_tiles, max(1, (target_groups + kv_heads - 1) // kv_heads))
    return min(blocks, 512)


# ---------------------------------------------------------------------------
# Codec
# ---------------------------------------------------------------------------


class Q4Gs32Zpf16Codec:
    """Asymmetric unsigned INT4 codec with group_size=32 and FP16 scale/bias.

    No orthogonal rotation is applied: vectors are quantized directly in the
    model's native head-dimension basis to preserve Muse Glimmer 1.5's QAD grid.
    """

    bits = Q4_GS32_BITS
    group_size = Q4_GS32_GROUP_SIZE
    values_per_word = Q4_GS32_VALUES_PER_WORD

    def __init__(self, dim: int, seed: int = 0):
        dim = int(dim)
        if dim <= 0 or dim % self.group_size != 0:
            raise ValueError(
                f"{Q4_GS32_ZPF16_SCHEME} requires head_dim divisible by "
                f"{self.group_size}, got {dim}"
            )
        self.dim = dim
        self.seed = int(seed)
        self.num_groups = dim // self.group_size
        self.packed_width = dim // self.values_per_word

    def quantize(self, vectors: mx.array) -> TurboQuantMSEState:
        """Quantize ``(..., dim)`` vectors into ``(norms, packed)``."""
        prefix_shape = vectors.shape[:-1]
        if vectors.shape[-1] != self.dim:
            raise ValueError(
                f"{Q4_GS32_ZPF16_SCHEME} expected dim={self.dim}, "
                f"got {vectors.shape[-1]}"
            )
        x = vectors.astype(mx.float32).reshape(
            *prefix_shape, self.num_groups, self.group_size
        )
        mn = mx.min(x, axis=-1)
        mx_val = mx.max(x, axis=-1)
        scales_h = ((mx_val - mn) * (1.0 / 15.0)).astype(mx.float16)
        biases_h = mn.astype(mx.float16)

        scales_f = scales_h.astype(mx.float32)
        biases_f = biases_h.astype(mx.float32)
        divisor = mx.where(scales_f > 0.0, scales_f, 1.0)[..., None]
        codes = mx.clip(
            mx.round((x - biases_f[..., None]) / divisor), 0.0, 15.0
        ).astype(mx.uint32)
        codes = mx.where(scales_f[..., None] > 0.0, codes, mx.zeros_like(codes))

        words = codes.reshape(*prefix_shape, self.packed_width, self.values_per_word)
        shifts = mx.arange(self.values_per_word, dtype=mx.uint32) * self.bits
        packed = mx.sum(words << shifts, axis=-1).astype(mx.uint32)
        norms = mx.concatenate([scales_h, biases_h], axis=-1)
        return TurboQuantMSEState(norms, packed)

    def dequantize(
        self, state: TurboQuantMSEState, dtype=mx.float32
    ) -> mx.array:
        """Dequantize ``state`` back to ``(*norms.shape[:-1], dim)``."""
        if state.norms.ndim == 1:
            expanded = TurboQuantMSEState(state.norms[None], state.indices[None])
            return self.dequantize(expanded, dtype)[0]

        signature = (self.dim, state.norms.ndim, state.norms.dtype, dtype)
        if (
            mx.default_device() == mx.gpu
            and _DEQUANTIZE_LAUNCHABLE.get(signature) is not False
            and state.norms.size
        ):
            try:
                kernel = _dequantize_kernel()
                if kernel is not None:
                    out_shape = (*state.norms.shape[:-1], self.dim)
                    total_rows = state.norms.size // (2 * self.num_groups)
                    output = kernel(
                        inputs=[state.indices, state.norms],
                        template=[
                            ("Dim", self.dim),
                            ("Rank", state.norms.ndim - 1),
                            ("Output", dtype),
                        ],
                        output_shapes=[out_shape],
                        output_dtypes=[dtype],
                        grid=(total_rows * self.dim, 1, 1),
                        threadgroup=(256, 1, 1),
                    )[0]
                    if signature not in _DEQUANTIZE_LAUNCHABLE:
                        mx.eval(output)
                        _DEQUANTIZE_LAUNCHABLE[signature] = True
                    return output
            except (RuntimeError, ValueError) as error:
                if is_command_buffer_error(error):
                    raise
                _DEQUANTIZE_LAUNCHABLE[signature] = False

        # Portable CPU / fallback dequantization.
        prefix_shape = state.norms.shape[:-1]
        scales = state.norms[..., : self.num_groups].astype(mx.float32)
        biases = state.norms[..., self.num_groups :].astype(mx.float32)
        dims = mx.arange(self.dim, dtype=mx.uint32)
        words = mx.take(state.indices, dims // self.values_per_word, axis=-1)
        codes = ((words >> ((dims % self.values_per_word) * self.bits)) & 0xF).astype(
            mx.float32
        )
        codes = codes.reshape(*prefix_shape, self.num_groups, self.group_size)
        out = codes * scales[..., None] + biases[..., None]
        return out.reshape(*prefix_shape, self.dim).astype(dtype)

    dequantize_rotated = dequantize

    def prepare_queries(self, queries: mx.array) -> mx.array:
        return queries

    def _rotate_inverse(self, x: mx.array) -> mx.array:
        return x


# ---------------------------------------------------------------------------
# Attention dispatch
# ---------------------------------------------------------------------------


def _legacy_decode_attention(
    cache: "Q4Gs32Zpf16KVCache",
    queries: mx.array,
    keys_state: TurboQuantMSEState,
    values_state: TurboQuantMSEState,
    scale: float,
    mask,
    batch: int,
    q_heads: int,
    q_len: int,
    dim: int,
    kv_heads: int,
    tokens: int,
) -> mx.array | None:
    """Two-pass scalar kernel used for multi-row verify blocks (L>1)."""
    if dim > 256 or (dim // 32) > 8:
        return None
    pass1 = _decode_2pass1_kernel(dim)
    pass2 = _decode_2pass2_kernel(dim)
    if pass1 is None or pass2 is None:
        return None

    repeats = q_heads // kv_heads
    blocks = _decode_blocks(tokens)
    causal = 1 if mask == "causal" else 0
    is_batch = isinstance(cache, BatchQ4Gs32Zpf16KVCache)
    valid_starts = (
        cache.left_padding.astype(mx.int32)
        if is_batch
        else mx.zeros((batch,), dtype=mx.int32)
    )
    row_ends = getattr(cache, "_row_ends", None) if is_batch else None
    if row_ends is not None and len(row_ends) == batch:
        valid_ends = mx.array([min(int(e), tokens) for e in row_ends], dtype=mx.int32)
    else:
        valid_ends = mx.full((batch,), tokens, dtype=mx.int32)

    params = mx.array(
        [tokens, blocks, _float_bits(scale), causal], dtype=mx.uint32
    )
    n_rows = batch * q_heads * q_len
    sig = (dim, repeats, q_len, queries.dtype)
    if _LEGACY_DECODE_KERNEL_LAUNCHABLE.get(sig) is False:
        return None

    try:
        q_in = mx.contiguous(queries)
        out_acc, out_sums, out_maxs = pass1(
            inputs=[
                q_in,
                keys_state.norms,
                keys_state.indices,
                values_state.norms,
                values_state.indices,
                valid_starts,
                valid_ends,
                params,
            ],
            template=[
                ("Dim", dim),
                ("RepeatCount", repeats),
                ("QRows", q_len),
                ("QType", queries.dtype),
            ],
            output_shapes=[
                (n_rows * blocks, dim),
                (n_rows * blocks,),
                (n_rows * blocks,),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
            grid=(kv_heads * 32, batch * repeats, blocks),
            threadgroup=(32, repeats, 1),
        )
        out = pass2(
            inputs=[out_acc, out_sums, out_maxs, params],
            template=[("Dim", dim), ("OutType", queries.dtype)],
            output_shapes=[(batch, q_heads, q_len, dim)],
            output_dtypes=[queries.dtype],
            grid=(n_rows * dim, 1, 1),
            threadgroup=(dim, 1, 1),
        )[0]
        if sig not in _LEGACY_DECODE_KERNEL_LAUNCHABLE:
            mx.eval(out)
            _LEGACY_DECODE_KERNEL_LAUNCHABLE[sig] = True
            logger.info(
                "q4_gs32_zpf16 legacy decode kernel active (d=%d, r=%d, L=%d)",
                dim,
                repeats,
                q_len,
            )
        return out
    except (RuntimeError, ValueError) as error:
        if is_command_buffer_error(error):
            raise
        _LEGACY_DECODE_KERNEL_LAUNCHABLE[sig] = False
        logger.warning(
            "q4_gs32_zpf16 legacy decode unavailable for d=%d r=%d L=%d; "
            "falling back to dequant SDPA",
            dim,
            repeats,
            q_len,
        )
        return None


def _try_fused_decode_attention(
    cache: "Q4Gs32Zpf16KVCache",
    queries: mx.array,
    keys_state: TurboQuantMSEState,
    values_state: TurboQuantMSEState,
    scale: float,
    mask,
) -> mx.array | None:
    if (
        mx.default_device() != mx.gpu
        or not _tensor_ops_available()
        or queries.ndim != 4
        or queries.dtype not in (mx.float16, mx.bfloat16)
        or isinstance(mask, mx.array)
    ):
        return None
    if mask is not None and mask != "causal":
        return None
    if not isinstance(keys_state, TurboQuantMSEState) or not isinstance(
        values_state, TurboQuantMSEState
    ):
        return None

    batch, q_heads, q_len, dim = queries.shape
    kv_heads = keys_state.norms.shape[1]
    tokens = _state_length(keys_state)
    num_groups = dim // Q4_GS32_GROUP_SIZE
    if (
        q_len < 1
        or q_len > _MAX_VERIFY_Q_LEN
        or tokens < _MIN_NATIVE_TOKENS
        or dim != cache.key_codec.dim
        or dim != cache.value_codec.dim
        or dim % Q4_GS32_GROUP_SIZE != 0
        or dim > 256
        or kv_heads <= 0
        or q_heads % kv_heads != 0
        or keys_state.norms.ndim != 4
        or keys_state.indices.ndim != 4
        or keys_state.norms.shape[:2] != (batch, kv_heads)
        or values_state.norms.shape != keys_state.norms.shape
        or values_state.indices.shape != keys_state.indices.shape
        or keys_state.norms.shape[-1] != 2 * num_groups
        or keys_state.norms.dtype != mx.float16
        or keys_state.indices.shape[-1] != dim // Q4_GS32_VALUES_PER_WORD
        or keys_state.indices.dtype != mx.uint32
        or _state_length(values_state) != tokens
    ):
        return None

    repeats = q_heads // kv_heads
    if q_len > 1:
        return _legacy_decode_attention(
            cache,
            queries,
            keys_state,
            values_state,
            scale,
            mask,
            batch,
            q_heads,
            q_len,
            dim,
            kv_heads,
            tokens,
        )
    # The TensorOps decode kernel is specialized for head_dim=128
    # (Muse Glimmer 1.5); other head dimensions use the dequant+SDPA path.
    if dim != 128:
        return None
    warps = _attention_warps(dim)
    total_rows = repeats * q_len
    group = min(total_rows, _MAX_PADDED_ROWS)
    if not group or dim % warps or dim % Q4_GS32_GROUP_SIZE:
        return None
    padded_rows = _padded_rows(group)
    chunks = (total_rows + group - 1) // group
    blocks = _attention_blocks(tokens, kv_heads, dim)
    causal = 1 if mask == "causal" else 0
    is_batch = isinstance(cache, BatchQ4Gs32Zpf16KVCache)
    valid_starts = (
        cache.left_padding.astype(mx.int32)
        if is_batch
        else mx.zeros((batch,), dtype=mx.int32)
    )
    row_ends = getattr(cache, "_row_ends", None) if is_batch else None
    if row_ends is not None and len(row_ends) == batch:
        valid_ends = mx.array([min(int(e), tokens) for e in row_ends], dtype=mx.int32)
    else:
        valid_ends = mx.full((batch,), tokens, dtype=mx.int32)

    params = mx.array(
        [tokens, blocks, _float_bits(scale), causal], dtype=mx.uint32
    )
    head_rows = chunks * group
    rows = batch * kv_heads * head_rows
    geometry = (dim, repeats, q_len, group, chunks, padded_rows, warps, kv_heads)
    sig = (*geometry, queries.dtype, keys_state.norms.dtype)
    if _DECODE_KERNEL_LAUNCHABLE.get(sig) is False:
        return None

    try:
        pass1 = _mpp_attention_kernel(*geometry)
        partials, sums, maxs = pass1(
            inputs=[
                queries,
                keys_state.norms,
                keys_state.indices,
                values_state.norms,
                values_state.indices,
                valid_starts,
                valid_ends,
                params,
            ],
            template=[
                ("Dim", dim),
                ("Repeats", repeats),
                ("QueryLength", q_len),
                ("ChunkRows", group),
                ("Chunks", chunks),
                ("PaddedRows", padded_rows),
                ("Warps", warps),
                ("NumKvHeads", kv_heads * chunks),
                ("QType", queries.dtype),
            ],
            output_shapes=[
                (rows, blocks, dim),
                (rows, blocks),
                (rows, blocks),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
            grid=(kv_heads * chunks * 32, batch * warps, blocks),
            threadgroup=(32, warps, 1),
        )
        out = _mpp_reduce_kernel(dim)(
            inputs=[partials, sums, maxs, params],
            template=[("Dim", dim), ("OutType", queries.dtype)],
            output_shapes=[(batch, kv_heads, head_rows, dim)],
            output_dtypes=[queries.dtype],
            grid=(rows * dim, 1, 1),
            threadgroup=(dim, 1, 1),
        )[0]
        if head_rows > total_rows:
            out = out[:, :, :total_rows]
        out = out.reshape(batch, q_heads, q_len, dim)
        if sig not in _DECODE_KERNEL_LAUNCHABLE:
            mx.eval(out)
            _DECODE_KERNEL_LAUNCHABLE[sig] = True
            logger.info(
                "q4_gs32_zpf16 mpp decode kernel active (d=%d, r=%d, L=%d)",
                dim,
                repeats,
                q_len,
            )
        return out
    except (RuntimeError, ValueError) as error:
        if is_command_buffer_error(error):
            raise
        _DECODE_KERNEL_LAUNCHABLE[sig] = False
        logger.warning(
            "q4_gs32_zpf16 mpp decode unavailable for d=%d r=%d L=%d; "
            "falling back to dequant SDPA",
            dim,
            repeats,
            q_len,
        )
        return None


# ---------------------------------------------------------------------------
# Cache classes
# ---------------------------------------------------------------------------


class Q4Gs32Zpf16KVCache(TurboQuantKVCache):
    """Dynamic group-size-32 asymmetric INT4 KV cache (FP16 scale + bias)."""

    bits = Q4_GS32_BITS
    group_size = Q4_GS32_GROUP_SIZE
    quantization_scheme = Q4_GS32_ZPF16_SCHEME
    codec_class = Q4Gs32Zpf16Codec

    def __init__(self, bits: float | None = None, seed: int = 0):
        bits = self.bits if bits is None else bits
        if float(bits) != self.bits:
            raise ValueError(
                f"{self.quantization_scheme} requires exactly {self.bits} bits, "
                f"got {bits}"
            )
        super().__init__(bits=self.bits, seed=int(seed))
        self.group_size = Q4_GS32_GROUP_SIZE
        self._key_dim = self._value_dim = 0
        self._pending_prefill_deq = None

    @property
    def cache_step(self):
        return _growth_step(_state_length(self.keys) if self.keys is not None else 0)

    def _bytes_per_token(self) -> int:
        if self.keys is None:
            return 0
        state_bytes = _state_nbytes(self.keys) + _state_nbytes(self.values)
        return state_bytes // max(1, _state_length(self.keys))

    def prefill_capacity_bytes(self, tokens: int) -> int:
        if self.keys is None or not isinstance(self.offset, int):
            return 0
        rows = int(tokens) - _state_length(self.keys)
        return max(0, rows) * self._bytes_per_token()

    def prefill_spare_bytes(self) -> int:
        if self.keys is None or not isinstance(self.offset, int):
            return 0
        return (_state_length(self.keys) - self.offset) * self._bytes_per_token()

    def reserve_prefill_capacity(self, tokens: int) -> list:
        if not self.prefill_capacity_bytes(tokens):
            return []
        rows, step = int(tokens), self.cache_step
        self.keys = _reserve_state_capacity_nd(self.keys, self.offset, rows, step)
        self.values = _reserve_state_capacity_nd(self.values, self.offset, rows, step)
        return [*self.keys, *self.values]

    @classmethod
    def _contiguous_packed_state(cls, state):
        state = cls._unwrap(state)
        if state is None:
            return None
        return TurboQuantMSEState(
            mx.contiguous(state.norms), mx.contiguous(state.indices)
        )

    @property
    def state(self):
        if self.keys is None:
            return None, None
        return (
            _slice_state_nd(self.keys, self.offset),
            _slice_state_nd(self.values, self.offset),
        )

    @state.setter
    def state(self, value):
        if value is not None:
            keys, values = value
            keys = self._contiguous_packed_state(keys)
            values = self._contiguous_packed_state(values)
            self.keys = keys
            self.values = values
            self.offset = _state_length(keys) if keys is not None else 0
        else:
            self.keys = self.values = None
            self.offset = 0
        self._cached_state = None
        self._cached_state_offset = -1
        self._shadow_keys = self._shadow_values = None
        self._pending_prefill_deq = None

    @classmethod
    def from_state(cls, state, meta_state=None):
        if meta_state is None:
            raise ValueError(f"{cls.quantization_scheme} restoration requires metadata")
        result = cls()
        result.state = state
        result.meta_state = meta_state
        result.rebuild_codecs(*result.state)
        return result

    @classmethod
    def from_cache(cls, cache, bits: float | None = None, seed: int = 0):
        result = cls(bits=bits, seed=seed)
        if cache.empty():
            return result
        if callable(getattr(cache, "keys_and_values", None)):
            keys, values = (
                cache.keys_and_values() if cache.keys is not None else (None, None)
            )
        else:
            keys, values = cache.state
        if keys is None:
            return result
        if type(cache) is cls and cache.seed == result.seed:
            result.meta_state = cache.meta_state
            result.state = (cls._unwrap(keys), cls._unwrap(values))
            result.rebuild_codecs(*result.state)
        else:
            if isinstance(cache, TurboQuantKVCache):
                keys, values = cache.dequantize(keys, values)
            result.update_and_fetch(keys, values)
        return result

    @classmethod
    def merge(cls, caches):
        return BatchQ4Gs32Zpf16KVCache.merge(caches)

    def _ensure_codecs(self, keys: mx.array, values: mx.array):
        if keys.ndim != 4 or values.ndim != 4 or keys.shape[:3] != values.shape[:3]:
            raise ValueError(
                f"{self.quantization_scheme} keys and values must have matching B,H,T axes"
            )
        for name, tensor, seed in (
            ("key", keys, self.seed),
            ("value", values, self.seed + 1),
        ):
            dim = tensor.shape[-1]
            codec = getattr(self, f"{name}_codec")
            if codec is None:
                stored_dim = getattr(self, f"_{name}_dim", 0)
                if stored_dim and stored_dim != dim:
                    raise ValueError(
                        f"{self.quantization_scheme} {name} dimension differs from metadata"
                    )
                setattr(self, f"{name}_codec", self.codec_class(dim, seed))
                setattr(self, f"_{name}_dim", dim)
            elif codec.dim != dim:
                raise ValueError(
                    f"{self.quantization_scheme} {name} head dimension changed"
                )

    @property
    def meta_state(self):
        offset = self._phys_end if isinstance(self.offset, mx.array) else self.offset
        key_dim = self.key_codec.dim if self.key_codec is not None else self._key_dim
        value_dim = (
            self.value_codec.dim if self.value_codec is not None else self._value_dim
        )
        return tuple(
            map(
                str,
                (
                    offset,
                    self.bits,
                    self.seed,
                    self.quantization_scheme,
                    key_dim,
                    value_dim,
                ),
            )
        )

    @meta_state.setter
    def meta_state(self, value):
        if len(value) != 6 or value[3] != self.quantization_scheme:
            raise ValueError(
                f"{self.quantization_scheme} metadata requires scheme and key/value dimensions"
            )
        offset, bits, seed = int(value[0]), float(value[1]), int(value[2])
        key_dim, value_dim = int(value[4]), int(value[5])
        if bits != self.bits or offset < 0 or min(key_dim, value_dim) < 0:
            raise ValueError(f"Invalid {self.quantization_scheme} cache metadata")
        if (offset > 0 and min(key_dim, value_dim) == 0) or bool(key_dim) != bool(
            value_dim
        ):
            raise ValueError(
                f"{self.quantization_scheme} nonempty metadata requires positive dimensions"
            )
        self.bits, self.seed = bits, seed
        self._key_dim, self._value_dim = key_dim, value_dim
        self.key_codec = self.codec_class(key_dim, seed) if key_dim else None
        self.value_codec = self.codec_class(value_dim, seed + 1) if value_dim else None
        if hasattr(self, "left_padding"):
            self._row_ends = None
            self._phys_end = offset
            self.offset = offset - self.left_padding
        else:
            self.offset = offset
        self._cached_state = None
        self._cached_state_offset = -1
        self._shadow_keys = self._shadow_values = None
        self._pending_prefill_deq = None

    def rebuild_codecs(self, keys_state, values_state):
        keys_state, values_state = self._unwrap(keys_state), self._unwrap(values_state)
        if keys_state is None and values_state is None:
            return
        dimensions = (
            self.key_codec.dim if self.key_codec is not None else self._key_dim,
            self.value_codec.dim if self.value_codec is not None else self._value_dim,
        )
        for name, state, dim in zip(
            ("key", "value"), (keys_state, values_state), dimensions
        ):
            if dim <= 0:
                raise ValueError(
                    f"{self.quantization_scheme} {name} dimension is missing from metadata"
                )
            if not isinstance(state, TurboQuantMSEState):
                raise ValueError(
                    f"{self.quantization_scheme} {name} state must contain packed "
                    "norms and uint32 indices"
                )
            num_groups = dim // self.group_size
            packed_width = dim // Q4_GS32_VALUES_PER_WORD
            if (
                state.norms.ndim != 4
                or state.norms.shape[-1] != 2 * num_groups
                or state.norms.dtype != mx.float16
                or state.indices.shape != (*state.norms.shape[:-1], packed_width)
                or state.indices.dtype != mx.uint32
            ):
                raise ValueError(
                    f"{self.quantization_scheme} {name} state shape/dtype disagrees "
                    "with metadata"
                )
        if keys_state.norms.shape[:-1] != values_state.norms.shape[:-1]:
            raise ValueError(
                f"{self.quantization_scheme} key/value state axes disagree"
            )
        self._key_dim, self._value_dim = dimensions
        self.key_codec = self.codec_class(dimensions[0], self.seed)
        self.value_codec = self.codec_class(dimensions[1], self.seed + 1)

    def _try_fused_kv_quantize(
        self,
        keys: mx.array,
        values: mx.array,
        *,
        k_norm_eps: float | None = None,
        emit_dequant: bool = False,
    ):
        self._ensure_codecs(keys, values)
        if mx.default_device() != mx.gpu or values.shape != keys.shape:
            return None, None
        if emit_dequant and values.dtype != keys.dtype:
            return None, None
        dim = keys.shape[-1]
        norm_k = k_norm_eps is not None
        deq_dtype = keys.dtype if emit_dequant else None
        sig = (dim, keys.dtype, values.dtype, norm_k, emit_dequant, deq_dtype)
        if _FUSED_QUANTIZE_LAUNCHABLE.get(sig) is False:
            return None, None
        kernel = _fused_quantize_kernel(dim, emit_dequant=emit_dequant)
        if kernel is None:
            return None, None
        shape = keys.shape[:-1]
        rows = keys.shape[0] * keys.shape[1] * keys.shape[2]
        num_groups = dim // self.group_size
        packed_width = dim // Q4_GS32_VALUES_PER_WORD
        norm_params = _get_norm_params(k_norm_eps if norm_k else 0.0)
        template = [("Dim", dim), ("NormK", int(norm_k)), ("KeyType", keys.dtype)]
        output_shapes = [
            (rows, 2 * num_groups),
            (rows, packed_width),
            (rows, 2 * num_groups),
            (rows, packed_width),
        ]
        output_dtypes = [mx.float16, mx.uint32, mx.float16, mx.uint32]
        if emit_dequant:
            template.append(("DeqType", deq_dtype))
            output_shapes.extend([(rows, dim), (rows, dim)])
            output_dtypes.extend([deq_dtype, deq_dtype])
        try:
            outputs = kernel(
                inputs=[keys, values, norm_params],
                template=template,
                output_shapes=output_shapes,
                output_dtypes=output_dtypes,
                grid=(dim * rows, 2, 1),
                threadgroup=(dim, 1, 1),
            )
            if sig not in _FUSED_QUANTIZE_LAUNCHABLE:
                mx.eval(*outputs)
                _FUSED_QUANTIZE_LAUNCHABLE[sig] = True
            k_norms, k_packed, v_norms, v_packed = outputs[:4]
            ks = TurboQuantMSEState(
                k_norms.reshape(*shape, 2 * num_groups),
                k_packed.reshape(*shape, packed_width),
            )
            vs = TurboQuantMSEState(
                v_norms.reshape(*shape, 2 * num_groups),
                v_packed.reshape(*shape, packed_width),
            )
            if emit_dequant:
                return (
                    ks,
                    vs,
                    outputs[4].reshape(*shape, dim),
                    outputs[5].reshape(*shape, dim),
                )
            return ks, vs
        except (RuntimeError, ValueError) as error:
            if is_command_buffer_error(error):
                raise
            _FUSED_QUANTIZE_LAUNCHABLE[sig] = False
            return None, None

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
        *,
        k_norm_eps: float | None = None,
        emit_dequant: bool = False,
    ):
        self._ensure_codecs(keys, values)
        self._pending_prefill_deq = None
        prev = self.offset
        n_new = keys.shape[2]
        want_deq = bool(emit_dequant and prev == 0 and n_new > _MAX_VERIFY_Q_LEN)
        fused = self._try_fused_kv_quantize(
            keys, values, k_norm_eps=k_norm_eps, emit_dequant=want_deq
        )
        deq_pair = None
        if fused[0] is not None:
            if want_deq:
                new_keys, new_values, dk, dv = fused
                deq_pair = (dk, dv)
            else:
                new_keys, new_values = fused
        else:
            if k_norm_eps is not None:
                keys = mx.fast.rms_norm(keys, None, k_norm_eps)
            new_keys = self.key_codec.quantize(keys)
            new_values = self.value_codec.quantize(values)

        new_end = prev + n_new
        step = self.cache_step

        if self.keys is None:
            if n_new > 1024:
                # Cold prefill: own the freshly produced packed buffers directly
                # without allocating a larger buffer and copying into it.
                self.keys = new_keys
                self.values = new_values
            else:
                alloc = ((new_end + step - 1) // step) * step
                self.keys = _reserve_state_capacity_nd(new_keys, 0, alloc, step)
                self.values = _reserve_state_capacity_nd(new_values, 0, alloc, step)
                if alloc == n_new:
                    self.keys = new_keys
                    self.values = new_values
                else:
                    _write_state_nd(self.keys, new_keys, 0)
                    _write_state_nd(self.values, new_values, 0)
        else:
            self.keys = _reserve_state_capacity_nd(self.keys, prev, new_end, step)
            self.values = _reserve_state_capacity_nd(self.values, prev, new_end, step)
            _write_state_nd(self.keys, new_keys, prev)
            _write_state_nd(self.values, new_values, prev)

        self.offset = new_end
        if deq_pair is not None:
            self._pending_prefill_deq = (deq_pair[0], deq_pair[1], new_end)
        elif n_new > 16:
            mx.eval(self.keys, self.values)
        ks = _slice_state_nd(self.keys, new_end)
        vs = _slice_state_nd(self.values, new_end)
        return (
            _QuantizedStateProxy(ks, new_end, keys.shape[1]),
            _QuantizedStateProxy(vs, new_end, keys.shape[1]),
        )

    def dequantize(self, keys_state=None, values_state=None):
        if keys_state is None or values_state is None:
            keys_state, values_state = self.state
        keys_state = self._unwrap(keys_state)
        values_state = self._unwrap(values_state)
        if self.key_codec is None or self.value_codec is None:
            self.rebuild_codecs(keys_state, values_state)
        return (
            self.key_codec.dequantize(keys_state, mx.bfloat16),
            self.value_codec.dequantize(values_state, mx.bfloat16),
        )

    def _attention_mask(self, mask, query_length, tokens):
        if isinstance(mask, str) and mask != "causal":
            raise ValueError(
                f"Unsupported {self.quantization_scheme} attention mask: {mask}"
            )
        return mask

    def _portable_attention(self, queries, keys, values, scale, mask, sinks):
        batch, heads, query_length, _ = queries.shape
        tokens = keys.shape[-2]
        step = max(1, _MAX_SCORE_ELEMENTS // max(1, batch * heads * tokens))
        sinks = None if sinks is None else sinks.astype(queries.dtype)
        if query_length <= step:
            return mx.fast.scaled_dot_product_attention(
                queries,
                keys,
                values,
                scale=scale,
                mask=self._attention_mask(mask, query_length, tokens),
                sinks=sinks,
            )

        outputs = []
        for start in range(0, query_length, step):
            end = min(start + step, query_length)
            tile_mask = mask
            if isinstance(mask, str) and mask == "causal":
                positions = mx.arange(
                    tokens - query_length + start, tokens - query_length + end
                )
                tile_mask = positions[:, None] >= mx.arange(tokens)[None, :]
            elif isinstance(mask, mx.array) and mask.ndim >= 2 and mask.shape[-2] != 1:
                tile_mask = mask[..., start:end, :]
            out = mx.fast.scaled_dot_product_attention(
                queries[..., start:end, :],
                keys,
                values,
                scale=scale,
                mask=self._attention_mask(tile_mask, end - start, tokens),
                sinks=sinks,
            )
            mx.eval(out)
            outputs.append(out)
        return mx.concatenate(outputs, axis=-2)

    def attention(
        self,
        queries,
        keys_state=None,
        values_state=None,
        scale=1.0,
        mask=None,
        sinks=None,
    ):
        if keys_state is None or values_state is None:
            keys_state, values_state = self.state
        keys_state = self._unwrap(keys_state)
        values_state = self._unwrap(values_state)
        if keys_state is None or values_state is None:
            raise ValueError(
                f"Cannot attend to an empty {self.quantization_scheme} cache"
            )
        if self.key_codec is None or self.value_codec is None:
            self.rebuild_codecs(keys_state, values_state)

        if sinks is None:
            fused = _try_fused_decode_attention(
                self, queries, keys_state, values_state, float(scale), mask
            )
            if fused is not None:
                return fused

        # Prefill or fallback: reuse dequantized K/V emitted during the fused
        # quantize pass on cold prefill, otherwise dequantize directly to query
        # dtype and run MLX's fused O(L)-memory SDPA.
        pending = self._pending_prefill_deq
        self._pending_prefill_deq = None
        tokens = _state_length(keys_state)
        if (
            pending is not None
            and pending[2] == tokens
            and pending[0].dtype == queries.dtype
            and queries.shape[-2] == tokens
        ):
            dk, dv = pending[0], pending[1]
        else:
            dk = self.key_codec.dequantize(keys_state, queries.dtype)
            dv = self.value_codec.dequantize(values_state, queries.dtype)
        effective_mask = self._attention_mask(
            mask, queries.shape[-2], tokens
        )
        if (
            mx.default_device() == mx.gpu
            and queries.dtype in (mx.float16, mx.bfloat16)
            and self.key_codec.dim == self.value_codec.dim
            and self.key_codec.dim in (64, 72, 80, 96, 128, 256)
            and (effective_mask is None or isinstance(effective_mask, str))
            and queries.shape[-2] <= tokens
            and queries.shape[-3] % keys_state.norms.shape[-3] == 0
        ):
            fused_sinks = None if sinks is None else sinks.astype(queries.dtype)
            out = mx.fast.scaled_dot_product_attention(
                queries,
                dk,
                dv,
                scale=scale,
                mask=effective_mask,
                sinks=fused_sinks,
                force_fused=True,
            )
            return out
        return self._portable_attention(queries, dk, dv, scale, mask, sinks)

    decode_attention = attention
    prefill_attention = attention
    quantized_attention = attention


class BatchQ4Gs32Zpf16KVCache(BatchTurboQuantKVCache, Q4Gs32Zpf16KVCache):
    """q4_gs32_zpf16 cache with oMLX continuous-batching operations."""

    def __init__(self, left_padding, bits: float | None = None, seed: int = 0):
        if not left_padding:
            raise ValueError(
                f"{self.quantization_scheme} batch requires at least one row"
            )
        bits = self.bits if bits is None else bits
        super().__init__(left_padding, bits=bits, seed=seed)
        self.group_size = Q4_GS32_GROUP_SIZE
        self.offset = -self.left_padding

    @property
    def state(self):
        if isinstance(self.offset, int):
            return Q4Gs32Zpf16KVCache.state.fget(self)
        if self.keys is None:
            return None, None
        return (
            _slice_state_nd(self.keys, self._phys_end),
            _slice_state_nd(self.values, self._phys_end),
        )

    @state.setter
    def state(self, value):
        Q4Gs32Zpf16KVCache.state.fset(self, value)
        self._row_ends = None
        self._phys_end = self.offset
        self.offset = self._phys_end - self.left_padding

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
        *,
        k_norm_eps: float | None = None,
        emit_dequant: bool = False,
    ):
        if isinstance(self.offset, int):
            return Q4Gs32Zpf16KVCache.update_and_fetch(
                self, keys, values, k_norm_eps=k_norm_eps, emit_dequant=emit_dequant
            )
        if self._row_ends is not None:
            if k_norm_eps is not None:
                keys = mx.fast.rms_norm(keys, None, k_norm_eps)
            return self._update_rows(keys, values)
        T_new = keys.shape[2]
        int_offset = self._phys_end
        self.offset += T_new
        saved_offset = self.offset
        self.offset = int_offset
        result = Q4Gs32Zpf16KVCache.update_and_fetch(
            self, keys, values, k_norm_eps=k_norm_eps, emit_dequant=emit_dequant
        )
        self.offset = saved_offset
        self._phys_end = int_offset + T_new
        return result

    @classmethod
    def _validate_dimensions(cls, caches):
        dimensions = {
            c.meta_state[4:]
            for c in caches
            if getattr(c, "quantization_scheme", None) == cls.quantization_scheme
            and c.key_codec is not None
        }
        if len(dimensions) > 1:
            raise ValueError(
                f"Cannot batch {cls.quantization_scheme} caches with different "
                "key/value dimensions"
            )

    @classmethod
    def merge(cls, caches):
        cls._validate_dimensions(caches)
        return super().merge(caches)

    def extend(self, other):
        self._validate_dimensions((self, other))
        return super().extend(other)

    def _new_single_cache(self):
        return Q4Gs32Zpf16KVCache(bits=self.bits, seed=self.seed)

    def _attention_mask(self, mask, query_length, tokens):
        causal = isinstance(mask, str) and mask == "causal"
        if isinstance(mask, str) and not causal:
            raise ValueError(
                f"Unsupported {self.quantization_scheme} attention mask: {mask}"
            )
        row_ends = getattr(self, "_row_ends", None)
        ends = None
        if row_ends is not None and len(row_ends) == self.left_padding.shape[0]:
            if min(int(e) for e in row_ends) < tokens:
                ends = mx.array([min(int(e), tokens) for e in row_ends])
        if (
            (mask is None or causal)
            and ends is None
            and not self._has_left_padding()
        ):
            return mask
        columns = mx.arange(tokens)
        allowed = columns[None, None, None, :] >= self.left_padding[:, None, None, None]
        if causal:
            if ends is None:
                last = mx.arange(tokens - query_length, tokens)[None, :]
            else:
                last = ends[:, None] - query_length + mx.arange(query_length)[None, :]
            allowed = allowed & (columns[None, None, None, :] <= last[:, None, :, None])
        elif ends is not None:
            allowed = allowed & (columns[None, None, None, :] < ends[:, None, None, None])
        if mask is None or isinstance(mask, str):
            return allowed
        if mask.dtype == mx.bool_:
            return allowed & mask
        return mx.where(allowed, mask, -float("inf"))
