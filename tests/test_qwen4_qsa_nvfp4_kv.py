# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA NVFP4 KV cache: mode plumbing, attention parity, batching."""

from __future__ import annotations

import dataclasses
import importlib
import logging
import math
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from test_qwen4_qsa_decode_gather import _tiny_text_config

from omlx.cache.paged_ssd_cache import (
    _cache_compat_signature,
    _canonicalize_layer_cache_types,
)
from omlx.cache.type_handlers import (
    Qwen4BatchQSANVFP4KVCacheHandler,
    Qwen4QSAFP8IndexKVCacheHandler,
    Qwen4QSAInt8FP8KVCacheHandler,
    Qwen4QSANVFP4KVCacheHandler,
)
from omlx.cache.type_registry import CacheTypeRegistry
from omlx.memory_monitor import (
    collect_kv_layer_specs,
    estimate_qwen4_exp_kv_bytes_per_token,
)
from omlx.model_settings import ModelSettings
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
qsa_fast = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_fast")
qsa_nax = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_nax")
TextConfig = importlib.import_module("mlx_vlm.models.qwen4_exp.config").TextConfig
BatchQSAFP8IndexKVCache = language.BatchQSAFP8IndexKVCache
BatchQSAInt8FP8KVCache = language.BatchQSAInt8FP8KVCache
BatchQSANVFP4KVCache = language.BatchQSANVFP4KVCache
QSAFP8IndexKVCache = language.QSAFP8IndexKVCache
QSAInt8FP8KVCache = language.QSAInt8FP8KVCache
QSANVFP4KVCache = language.QSANVFP4KVCache
Qwen4ExpAttention = language.Qwen4ExpAttention
configure_qsa_kv_runtime = language.configure_qsa_kv_runtime
get_qsa_kv_runtime = language.get_qsa_kv_runtime


def _config(budget: int = 8):
    # NVFP4 needs a head_dim that is a multiple of its group size (16), and the
    # indexer head dim + mrope_section must match rotary_dim (head_dim).
    return dataclasses.replace(
        _tiny_text_config(budget=budget, ratio=2),
        head_dim=32,
        indexer_head_dim=32,
        rope_parameters={
            "mrope_section": [8, 4, 4],
            "rope_theta": 10000,
            "partial_rotary_factor": 1.0,
            "type": "default",
        },
    )


def _cos(a, b):
    a = a.astype(mx.float32).reshape(-1)
    b = b.astype(mx.float32).reshape(-1)
    return (mx.sum(a * b) / (mx.linalg.norm(a) * mx.linalg.norm(b))).item()


def _run(cache, config, attention, prefix, decode_steps):
    out = attention(prefix, mask="causal", cache=cache)
    mx.eval(out)
    outputs = []
    for step in decode_steps:
        outputs.append(attention(step, mask=None, cache=cache))
        mx.eval(outputs[-1])
    return mx.concatenate(outputs, axis=1)


def test_to_quantized_nvfp4_sets_mode_and_two_part_state():
    config = _config()
    attention = language.Qwen4ExpAttention(config)
    mx.eval(attention.parameters())
    mx.random.seed(3)
    cache = language.QSAKVCache()
    mx.eval(attention(mx.random.normal((1, 12, config.hidden_size)), mask="causal", cache=cache))
    quantized = cache.to_quantized(group_size=16, bits=4, mode="nvfp4")
    assert type(quantized) is language.QSAQuantizedKVCache
    assert (quantized.group_size, quantized.bits, quantized.mode) == (16, 4, "nvfp4")
    assert len(quantized.keys) == 2 and len(quantized.values) == 2
    assert quantized.offset == cache.offset == 12
    assert quantized.keys[1].dtype == mx.uint8
    assert quantized.index_keys.shape == cache.index_keys.shape
    assert quantized.meta_state[-1] == "nvfp4"


@pytest.mark.parametrize("budget", [8, 64])
@pytest.mark.parametrize("prefix_len", [12, 40])
def test_nvfp4_decode_tracks_bf16(budget, prefix_len):
    config = _config(budget=budget)
    attention = language.Qwen4ExpAttention(config)
    attention.set_dtype(mx.bfloat16)
    mx.eval(attention.parameters())
    mx.random.seed(11)
    prefix = (mx.random.normal((1, prefix_len, config.hidden_size)) * 0.5).astype(
        mx.bfloat16
    )
    steps = [
        (mx.random.normal((1, 1, config.hidden_size)) * 0.5).astype(mx.bfloat16)
        for _ in range(4)
    ]
    ref = _run(language.QSAKVCache(), config, attention, prefix, steps)

    cache = language.QSAKVCache()
    mx.eval(attention(prefix, mask="causal", cache=cache))
    quantized = cache.to_quantized(group_size=16, bits=4, mode="nvfp4")
    outputs = []
    for step in steps:
        outputs.append(attention(step, mask=None, cache=quantized))
        mx.eval(outputs[-1])
    got = mx.concatenate(outputs, axis=1)
    assert mx.all(mx.isfinite(got)).item()
    assert _cos(got, ref) > 0.95


def test_nvfp4_batch_merge_extract_roundtrip():
    config = _config()
    attention = language.Qwen4ExpAttention(config)
    mx.eval(attention.parameters())
    mx.random.seed(5)
    rows = []
    for length in (14, 9):
        cache = language.QSAKVCache()
        mx.eval(
            attention(
                mx.random.normal((1, length, config.hidden_size)),
                mask="causal",
                cache=cache,
            )
        )
        rows.append(cache.to_quantized(group_size=16, bits=4, mode="nvfp4"))
    merged = language.QSAQuantizedKVCache.merge(rows)
    assert type(merged) is language.BatchQSAQuantizedKVCache
    assert merged.mode == "nvfp4"
    assert len(merged.keys) == 2
    extracted = merged.extract(1)
    assert extracted.mode == "nvfp4"
    assert extracted.offset == 9
    for part, back in zip(rows[1].keys + rows[1].values, extracted.keys + extracted.values):
        assert mx.array_equal(part[..., :9, :], back[..., :9, :]).item()


def test_mixed_mode_batches_are_rejected():
    affine = language.QSAQuantizedKVCache(group_size=64, bits=4)
    nvfp4 = language.QSAQuantizedKVCache(group_size=16, bits=4, mode="nvfp4")
    for cache in (affine, nvfp4):
        cache.update_and_fetch(
            mx.random.normal((1, 2, 4, 64)).astype(mx.bfloat16),
            mx.random.normal((1, 2, 4, 64)).astype(mx.bfloat16),
        )
    with pytest.raises(ValueError):
        language.QSAQuantizedKVCache.merge([affine, nvfp4])


def test_validate_qsa_kv_accepts_nvfp4_pairs():
    keys = (
        mx.zeros((1, 2, 5, 32), dtype=mx.uint32),
        mx.zeros((1, 2, 5, 16), dtype=mx.uint8),
    )
    quantized, tokens = qsa_fast._validate_qsa_kv(
        keys,
        keys,
        batch=1,
        num_key_value_heads=2,
        head_dim=256,
        query_dtype=mx.bfloat16,
        kv_group_size=16,
        kv_bits=4,
    )
    assert quantized and tokens == 5
    with pytest.raises(ValueError):
        qsa_fast._validate_qsa_kv(
            keys,
            keys,
            batch=1,
            num_key_value_heads=3,
            head_dim=256,
            query_dtype=mx.bfloat16,
            kv_group_size=16,
            kv_bits=4,
        )


def _vllm_ref_nvfp4_qat(x_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy exact port of vLLM's ``_store_qat_row`` (QAT NVFP4 g16)."""
    orig_shape = x_np.shape
    D = orig_shape[-1]
    rows = x_np.astype(np.float32).reshape(-1, D // 16, 16)
    amax = np.max(np.abs(rows), axis=-1)
    raw_scale = np.clip(amax / 6.0, 2.0**-9, 448.0)

    def _f32_to_e4m3_pos(val: float) -> int:
        if not np.isfinite(val):
            return 0x7F
        if val < 0.015625:
            m = int(np.rint(val * 512.0))
            return max(1, min(8, m))
        bits = np.frombuffer(np.float32(val).tobytes(), dtype=np.uint32)[0]
        exp = int((bits >> 23) & 0xFF) - 127
        mant = int(bits & 0x7FFFFF)
        e4 = exp + 7
        m3 = mant >> 20
        rem = mant & 0xFFFFF
        if rem > 0x80000 or (rem == 0x80000 and (m3 & 1)):
            m3 += 1
            if m3 == 8:
                m3 = 0
                e4 += 1
        code = (e4 << 3) | m3
        return min(code, 0x7E)

    def _e4m3_to_f32(code: int) -> float:
        if code == 0x7F:
            return float("nan")
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0:
            return mant * (2.0**-9)
        return (1.0 + mant / 8.0) * (2.0 ** (exp - 7))

    flat_scale = raw_scale.reshape(-1)
    s_bytes = np.array([_f32_to_e4m3_pos(float(v)) for v in flat_scale], dtype=np.uint8)
    s_f32 = np.array([_e4m3_to_f32(int(c)) for c in s_bytes], dtype=np.float32)
    s_bytes = s_bytes.reshape(rows.shape[0], rows.shape[1])
    s_f32 = s_f32.reshape(rows.shape[0], rows.shape[1], 1)

    scaled = rows / s_f32
    sign = (scaled < 0).astype(np.uint32) << 3
    a = np.abs(scaled)
    code = np.zeros_like(sign)
    code = np.where(a > 0.25, 1, code)
    code = np.where(a >= 0.75, 2, code)
    code = np.where(a > 1.25, 3, code)
    code = np.where(a >= 1.75, 4, code)
    code = np.where(a > 2.5, 5, code)
    code = np.where(a >= 3.5, 6, code)
    code = np.where(a > 5.0, 7, code)
    nib = (sign | code).reshape(rows.shape[0], D // 8, 8)
    shifts = (np.arange(8, dtype=np.uint32) * 4)[None, None, :]
    packed = np.bitwise_or.reduce(nib << shifts, axis=-1)
    return (
        packed.reshape(*orig_shape[:-1], D // 8),
        s_bytes.reshape(*orig_shape[:-1], D // 16),
    )


def test_quantize_nvfp4_qat_bit_exact_vs_vllm():
    rng = np.random.default_rng(42)
    normal = rng.standard_normal((1, 2, 16, 256)).astype(np.float32) * 1.7
    tiny = rng.standard_normal((1, 2, 8, 256)).astype(np.float32) * 1e-4
    outlier = rng.standard_normal((1, 2, 8, 256)).astype(np.float32) * 500.0
    zeros = np.zeros((1, 2, 4, 256), dtype=np.float32)
    ties = np.zeros((1, 2, 2, 256), dtype=np.float32)
    tie_vals = [
        6.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75,
        -1.75, 2.5, -2.5, 3.5, -3.5, 5.0, -5.0, 0.0,
    ]
    for g in range(16):
        ties[:, :, :, g * 16 : (g + 1) * 16] = tie_vals

    x_np = np.concatenate([normal, tiny, outlier, zeros, ties], axis=2)
    x_bf16 = mx.array(x_np).astype(mx.bfloat16)
    x_bf16_f32 = np.array(x_bf16.astype(mx.float32))

    got_w, got_s = qsa_nax.quantize_nvfp4_qat(x_bf16)
    mx.eval(got_w, got_s)
    ref_w, ref_s = _vllm_ref_nvfp4_qat(x_bf16_f32)

    assert np.array_equal(np.array(got_w), ref_w)
    assert np.array_equal(np.array(got_s), ref_s)

    deq = mx.dequantize(got_w, got_s, group_size=16, bits=4, mode="nvfp4")
    mx.eval(deq)
    assert bool(mx.all(mx.isfinite(deq)).item())


@pytest.mark.skipif(not qsa_nax.nax_available(), reason="M5 NAX required")
@pytest.mark.parametrize("gqa", [8, 12])
@pytest.mark.parametrize("lq,tail_len", [(1, 0), (4, 3), (32, 2)])
def test_sparse_gqa_attention_nvfp4_nax_parity(gqa, lq, tail_len):
    mx.random.seed(100 + gqa + lq)
    kv_heads = 2
    q_heads = kv_heads * gqa
    head_dim = 256
    key_tokens = 2560
    blocks_total = key_tokens // 4
    n_sel = 512

    q = mx.random.normal((1, q_heads, lq, head_dim), dtype=mx.bfloat16) * 0.4
    k = mx.random.normal((1, kv_heads, key_tokens, head_dim), dtype=mx.bfloat16) * 0.4
    v = mx.random.normal((1, kv_heads, key_tokens, head_dim), dtype=mx.bfloat16) * 0.4

    kw, ks = qsa_nax.quantize_nvfp4_qat(k)
    vw, vs = qsa_nax.quantize_nvfp4_qat(v)
    k_deq = mx.dequantize(kw, ks, group_size=16, bits=4, mode="nvfp4").astype(mx.bfloat16)
    v_deq = mx.dequantize(vw, vs, group_size=16, bits=4, mode="nvfp4").astype(mx.bfloat16)

    rng = np.random.default_rng(7 + lq)
    sel_np = np.stack(
        [np.sort(rng.choice(blocks_total - 2, size=n_sel, replace=False)) for _ in range(lq)]
    ).astype(np.int32)
    sel = mx.array(sel_np)
    scale = 1.0 / math.sqrt(head_dim)

    got = qsa_nax.sparse_gqa_attention_nvfp4(
        q, (kw, ks), (vw, vs), sel, q_offset=key_tokens - lq, scale=scale
    )
    ref = qsa_nax.sparse_gqa_attention(
        q, k_deq, v_deq, sel, q_offset=key_tokens - lq, scale=scale
    )
    mx.eval(got, ref)
    max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff == 0.0, f"NAX NVFP4 vs BF16-deq max_diff={max_diff}"


@pytest.mark.parametrize("gqa", [8, 12])
@pytest.mark.parametrize("tail_len", [0, 3])
def test_sparse_gqa_decode_nvfp4_parity(gqa, tail_len):
    mx.random.seed(200 + gqa + tail_len)
    kv_heads = 2
    q_heads = kv_heads * gqa
    head_dim = 256
    key_tokens = 4096
    n_sel = 512

    q = mx.random.normal((1, q_heads, 1, head_dim), dtype=mx.bfloat16) * 0.4
    k = mx.random.normal((1, kv_heads, key_tokens, head_dim), dtype=mx.bfloat16) * 0.4
    v = mx.random.normal((1, kv_heads, key_tokens, head_dim), dtype=mx.bfloat16) * 0.4
    kw, ks = qsa_nax.quantize_nvfp4_qat(k)
    vw, vs = qsa_nax.quantize_nvfp4_qat(v)
    k_deq = mx.dequantize(kw, ks, group_size=16, bits=4, mode="nvfp4").astype(mx.bfloat16)
    v_deq = mx.dequantize(vw, vs, group_size=16, bits=4, mode="nvfp4").astype(mx.bfloat16)

    rng = np.random.default_rng(19 + gqa)
    sel_blocks = np.sort(rng.choice(key_tokens // 4 - 1, size=n_sel, replace=False)).astype(
        np.int32
    )
    toks = np.concatenate([sel_blocks[:, None] * 4 + np.arange(4)]).reshape(-1)
    if tail_len:
        toks = np.concatenate([toks, np.arange(key_tokens - 4, key_tokens - 4 + tail_len)])
    token_indices = mx.array(toks, dtype=mx.int32)
    scale = 1.0 / math.sqrt(head_dim)

    got = qsa_nax.sparse_gqa_decode_nvfp4(
        q, (kw, ks), (vw, vs), token_indices, scale=scale
    )
    gathered_k = k_deq[:, :, token_indices, :]
    gathered_v = v_deq[:, :, token_indices, :]
    ref = mx.fast.scaled_dot_product_attention(q, gathered_k, gathered_v, scale=scale)
    mx.eval(got, ref)
    max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff < 2e-3, f"Fused NVFP4 decode max_diff={max_diff}"


def test_gather_dequant_nvfp4_kv_rows_parity():
    mx.random.seed(301)
    k = mx.random.normal((2, 2, 128, 256), dtype=mx.bfloat16)
    kw, ks = qsa_nax.quantize_nvfp4_qat(k)
    k_deq = mx.dequantize(kw, ks, group_size=16, bits=4, mode="nvfp4").astype(mx.bfloat16)
    idx = mx.array(
        [[0, 5, 17, 63, 127, 42], [12, 1, 99, 100, 3, 7]], dtype=mx.int32
    )
    got = qsa_fast._gather_dequant_nvfp4_kv_rows((kw, ks), idx, out_dtype=mx.bfloat16)
    ref = mx.take_along_axis(k_deq, idx[:, None, :, None], axis=2)
    mx.eval(got, ref)
    assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) == 0.0


def test_fp8_indexer_head_scores_and_over_128k():
    mx.random.seed(401)
    q = mx.random.normal((2, 3, 4, 128), dtype=mx.bfloat16) * 0.5
    k_bf16 = mx.random.normal((2, 2048, 128), dtype=mx.bfloat16) * 0.5
    k_fp8 = mx.to_fp8(k_bf16)
    k_ref = mx.from_fp8(k_fp8, mx.float32)
    got = qsa_fast._fp8_indexer_head_scores(q, k_fp8, head_dim=128)
    ref = mx.einsum("blhd,bpd->blhp", q.astype(mx.float32), k_ref)
    mx.eval(got, ref)
    max_diff = float(mx.max(mx.abs(got - ref)).item())
    assert max_diff < 1e-4, f"FP8 head scores max_diff={max_diff}"

    q_long = mx.random.normal((1, 1, 4, 128), dtype=mx.bfloat16) * 0.5
    k_long_fp8 = mx.to_fp8(mx.random.normal((1, 36000, 128), dtype=mx.bfloat16) * 0.5)
    got_long = qsa_fast._fp8_indexer_head_scores(q_long, k_long_fp8, head_dim=128)
    mx.eval(got_long)
    assert got_long.shape == (1, 1, 4, 36000)
    assert bool(mx.all(mx.isfinite(got_long)).item())


@pytest.mark.skipif(not qsa_nax.nax_available(), reason="M5 NAX required")
def test_indexer_nax_fp8_parity():
    from omlx.patches.glm_moe_dsa.indexer_nax import indexer_scores_nax

    mx.random.seed(402)
    q = mx.random.normal((64, 4, 128), dtype=mx.bfloat16) * 0.5
    k_bf16 = mx.random.normal((1024, 128), dtype=mx.bfloat16) * 0.5
    k_fp8 = mx.to_fp8(k_bf16)
    k_deq = mx.from_fp8(k_fp8, mx.bfloat16)
    weights = mx.full((64, 4), 1.0 / math.sqrt(128.0), dtype=mx.bfloat16)

    got = indexer_scores_nax(q, k_fp8, weights, before=4096 - 64, pool_len=1024, ratio=4)
    ref = indexer_scores_nax(q, k_deq, weights, before=4096 - 64, pool_len=1024, ratio=4)
    mx.eval(got, ref)
    assert got is not None and ref is not None
    finite = mx.isfinite(ref)
    max_diff = float(
        mx.max(
            mx.where(finite, mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)), 0.0)
        ).item()
    )
    assert max_diff == 0.0, f"NAX FP8 indexer max_diff={max_diff}"


def test_decode_block_selection_scores_masks_fp8_parity():
    mx.random.seed(403)
    key_tokens = 4096
    q = mx.random.normal((1, 4, 2, 128), dtype=mx.bfloat16) * 0.5
    k_fp8 = mx.to_fp8(mx.random.normal((1, key_tokens // 4, 128), dtype=mx.bfloat16) * 0.5)
    k_deq = mx.from_fp8(k_fp8, mx.bfloat16)

    got = qsa_fast.decode_block_selection_scores_masks(
        q, k_fp8, head_dim=128, past_len=key_tokens - 2, compress_ratio=4, block_topk=512
    )
    ref = qsa_fast.decode_block_selection_scores_masks(
        q, k_deq, head_dim=128, past_len=key_tokens - 2, compress_ratio=4, block_topk=512
    )
    mx.eval(got, ref)
    assert got is not None and ref is not None
    assert bool(mx.all(got == ref).item())


def _dummy_indexer_ops():
    def norm(x):
        return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)

    def rope(x, pos):
        return x

    return norm, rope


class _DummyTag:
    pass


def test_compact_fp8_nvfp4_cache_nbytes_and_trim_lifecycle():
    mx.random.seed(501)
    norm, rope = _dummy_indexer_ops()
    cache = QSANVFP4KVCache()

    total = 8192
    chunk = 2048
    for start in range(0, total, chunk):
        k = mx.random.normal((1, 2, chunk, 256), dtype=mx.bfloat16)
        v = mx.random.normal((1, 2, chunk, 256), dtype=mx.bfloat16)
        ik = mx.random.normal((1, chunk, 128), dtype=mx.bfloat16)
        pos = mx.arange(start, start + chunk, dtype=mx.int32)[None, :]
        cache.update_and_fetch(k, v)
        cache.update_indexer(ik, pos)
        pooled = cache.pooled_indexer_keys(4, norm, rope, cache_tag="idx")
        mx.eval(pooled)

    assert cache.offset == total
    assert cache.indexer_aligned_with(total)
    assert cache.compressed_index_keys.dtype == mx.uint8
    assert cache.compressed_index_keys.shape == (1, total // 4, 128)
    assert cache.index_keys.shape[1] <= 16
    expected_kv_idx = total * 608
    assert cache.nbytes <= expected_kv_idx + 64 * 1024

    k5 = mx.random.normal((1, 2, 5, 256), dtype=mx.bfloat16)
    v5 = mx.random.normal((1, 2, 5, 256), dtype=mx.bfloat16)
    ik5 = mx.random.normal((1, 5, 128), dtype=mx.bfloat16)
    pos5 = mx.arange(total, total + 5, dtype=mx.int32)[None, :]
    cache.update_and_fetch(k5, v5)
    cache.update_indexer(ik5, pos5)
    pooled_before = cache.pooled_indexer_keys(4, norm, rope, cache_tag="idx")
    mx.eval(pooled_before)
    assert cache.offset == total + 5

    cache.trim(3)
    assert cache.offset == total + 2
    assert cache.indexer_aligned_with(total + 2)
    k2 = mx.random.normal((1, 2, 2, 256), dtype=mx.bfloat16)
    v2 = mx.random.normal((1, 2, 2, 256), dtype=mx.bfloat16)
    ik2 = mx.random.normal((1, 2, 128), dtype=mx.bfloat16)
    pos2 = mx.arange(total + 2, total + 4, dtype=mx.int32)[None, :]
    cache.update_and_fetch(k2, v2)
    cache.update_indexer(ik2, pos2)
    pooled_after = cache.pooled_indexer_keys(4, norm, rope, cache_tag="idx")
    mx.eval(pooled_after)
    assert pooled_after.shape == (1, total // 4 + 1, 128)

    cache.trim(cache.offset - 4096)
    assert cache.offset == 4096
    assert cache.indexer_aligned_with(4096)
    assert cache.compressed_index_keys.shape == (1, 1024, 128)

    with pytest.raises(ValueError, match="unaligned offset"):
        cache._trim_indexer(2001)


def test_batch_qsa_nvfp4_merge_extend_filter_extract_and_rollback():
    mx.random.seed(502)
    norm, rope = _dummy_indexer_ops()
    idx_tag = _DummyTag()

    def _make_warm(length: int):
        c = QSANVFP4KVCache()
        k = mx.random.normal((1, 2, length, 256), dtype=mx.bfloat16)
        v = mx.random.normal((1, 2, length, 256), dtype=mx.bfloat16)
        ik = mx.random.normal((1, length, 128), dtype=mx.bfloat16)
        pos = mx.arange(length, dtype=mx.int32)[None, :]
        c.update_and_fetch(k, v)
        c.update_indexer(ik, pos)
        c.pooled_indexer_keys(4, norm, rope, cache_tag=idx_tag)
        return c

    c0 = _make_warm(1024)
    c1 = _make_warm(514)
    batch = BatchQSANVFP4KVCache.merge([c0, c1])
    assert isinstance(batch, BatchQSANVFP4KVCache)
    assert batch.size() == 1024
    assert batch.indexer_aligned_with(1024, batch=2)

    batch.update_and_fetch(
        mx.random.normal((2, 2, 4, 256), dtype=mx.bfloat16),
        mx.random.normal((2, 2, 4, 256), dtype=mx.bfloat16),
    )
    batch.update_indexer(
        mx.random.normal((2, 4, 128), dtype=mx.bfloat16),
        mx.array([[1024, 1025, 1026, 1027], [514, 515, 516, 517]], dtype=mx.int32),
    )
    pooled = batch.pooled_indexer_rows(
        batch.left_padding.tolist(), 4, norm, rope, cache_tag=idx_tag
    )
    mx.eval(pooled)
    assert pooled.dtype == mx.uint8

    batch.prepare(lengths=[1027, 515], right_padding=[1, 3])
    batch.finalize()
    assert batch.indexer_aligned_with(batch._idx, batch=2)

    c2 = _make_warm(768).to_batch([0])
    assert isinstance(c2, BatchQSANVFP4KVCache)
    batch.extend(c2)
    assert batch.left_padding.shape == (3,)
    assert batch.indexer_aligned_with(batch._idx, batch=3)

    batch.filter([0, 2])
    assert batch.left_padding.shape == (2,)
    assert batch.indexer_aligned_with(batch._idx, batch=2)
    ext = batch.extract(1)
    assert isinstance(ext, QSANVFP4KVCache)
    assert ext.offset == 768
    assert ext.indexer_aligned_with(768)


def test_qwen4_attention_nvfp4_fp8_end_to_end_prefill_and_decode():
    mx.random.seed(601)
    cfg = TextConfig(
        model_type="qwen4_moe",
        hidden_size=512,
        num_hidden_layers=2,
        num_attention_heads=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=256,
        moe_intermediate_size=256,
        rms_norm_eps=1e-6,
        vocab_size=1024,
        num_key_value_heads=2,
        max_position_embeddings=262144,
        head_dim=256,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        indexer_budget=2048,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_ids=[],
    )
    attn = Qwen4ExpAttention(cfg)
    mx.eval(attn.parameters())

    cache = QSANVFP4KVCache()
    x_prefill = mx.random.normal((1, 2560, 512), dtype=mx.bfloat16) * 0.1
    out_prefill = attn(x_prefill, mask="causal", cache=cache)
    mx.eval(out_prefill)
    assert out_prefill.shape == (1, 2560, 512)
    assert bool(mx.all(mx.isfinite(out_prefill)).item())
    assert cache.offset == 2560
    assert cache.compressed_index_keys.dtype == mx.uint8
    assert cache.compressed_index_keys.shape == (1, 640, 128)
    assert cache.index_keys.shape[1] <= 16

    for _ in range(4):
        x_dec = mx.random.normal((1, 1, 512), dtype=mx.bfloat16) * 0.1
        out_dec = attn(x_dec, mask=None, cache=cache)
        mx.eval(out_dec)
        assert out_dec.shape == (1, 1, 512)
        assert bool(mx.all(mx.isfinite(out_dec)).item())
    assert cache.offset == 2564
    assert cache.compressed_index_keys.shape == (1, 641, 128)

    x_ver = mx.random.normal((1, 3, 512), dtype=mx.bfloat16) * 0.1
    out_ver = attn(x_ver, mask="causal", cache=cache, target_verify=True)
    mx.eval(out_ver)
    assert out_ver.shape == (1, 3, 512)
    assert bool(mx.all(mx.isfinite(out_ver)).item())
    cache.trim(2)
    assert cache.offset == 2565
    assert cache.indexer_aligned_with(2565)

    cache2 = QSANVFP4KVCache()
    x_prefill2 = mx.random.normal((1, 2200, 512), dtype=mx.bfloat16) * 0.1
    mx.eval(attn(x_prefill2, mask="causal", cache=cache2))
    batch_cache = BatchQSANVFP4KVCache.merge([cache, cache2])
    x_bdec = mx.random.normal((2, 1, 512), dtype=mx.bfloat16) * 0.1
    out_bdec = attn(x_bdec, mask="left_padded_decode", cache=batch_cache)
    mx.eval(out_bdec)
    assert out_bdec.shape == (2, 1, 512)
    assert bool(mx.all(mx.isfinite(out_bdec)).item())


def test_5tensor_ssd_handler_slice_concat_and_signature_isolation():
    mx.random.seed(701)
    norm, rope = _dummy_indexer_ops()
    idx_tag = _DummyTag()
    cache = QSANVFP4KVCache()
    k = mx.random.normal((1, 2, 515, 256), dtype=mx.bfloat16)
    v = mx.random.normal((1, 2, 515, 256), dtype=mx.bfloat16)
    ik = mx.random.normal((1, 515, 128), dtype=mx.bfloat16)
    pos = mx.arange(515, dtype=mx.int32)[None, :]
    cache.update_and_fetch(k, v)
    cache.update_indexer(ik, pos)
    cache.pooled_indexer_keys(4, norm, rope, cache_tag=idx_tag)

    handler = CacheTypeRegistry.get_handler_by_class_name("QSANVFP4KVCache")
    assert isinstance(handler, Qwen4QSANVFP4KVCacheHandler)
    assert handler.supports_block_slicing is True

    extracted = handler.extract_state(cache)
    assert len(extracted["states"]) == 5
    assert handler.get_seq_len(extracted) == 512

    blk0 = handler.slice_state(extracted, 0, 256)
    blk1 = handler.slice_state(extracted, 256, 512)
    assert blk0 is not None and blk1 is not None
    blk0_bytes = sum(t.nbytes for t in blk0["states"])
    assert blk0_bytes == 256 * 608

    with pytest.raises(ValueError, match="stride-4 aligned"):
        handler.slice_state(extracted, 0, 255)

    concat = handler.concatenate_states([blk0, blk1])
    restored = handler.reconstruct_cache(concat)
    assert isinstance(restored, QSANVFP4KVCache)
    assert restored.offset == 512
    assert restored.indexer_aligned_with(512)
    assert restored.compressed_index_keys.shape == (1, 128, 128)
    assert bool(
        mx.all(restored.compressed_index_keys == cache.compressed_index_keys[:, :128]).item()
    )
    assert bool(mx.all(restored.keys[0] == cache.keys[0][:, :, :512, :]).item())
    assert bool(mx.all(restored.keys[1] == cache.keys[1][:, :, :512, :]).item())

    for cls, h_cls, n_tensors in (
        (QSAInt8FP8KVCache, Qwen4QSAInt8FP8KVCacheHandler, 7),
        (QSAFP8IndexKVCache, Qwen4QSAFP8IndexKVCacheHandler, 3),
    ):
        c = cls()
        c.update_and_fetch(k[:, :, :256, :], v[:, :, :256, :])
        c.update_indexer(ik[:, :256, :], pos[:, :256])
        c.pooled_indexer_keys(4, norm, rope, cache_tag=idx_tag)
        h = CacheTypeRegistry.get_handler_by_class_name(cls.__name__)
        assert isinstance(h, h_cls)
        ex = h.extract_state(c)
        assert len(ex["states"]) == n_tensors
        sl = h.slice_state(ex, 0, 256)
        rc = h.reconstruct_cache(h.concatenate_states([sl]), ex.get("meta_state"))
        assert type(rc) is cls and rc.offset == 256

    b = cache.to_batch([0])
    bh = CacheTypeRegistry.get_handler_by_class_name("BatchQSANVFP4KVCache")
    assert isinstance(bh, Qwen4BatchQSANVFP4KVCacheHandler)
    b_restored = bh.reconstruct_cache(bh.extract_state(b))
    assert isinstance(b_restored, BatchQSANVFP4KVCache)
    assert b_restored.size() == 515

    sig_bf16 = _cache_compat_signature(
        model_name="q4", num_layers=10, block_size=256, layer_cache_types=["QSAKVCache"] * 10
    )
    sig_int8 = _cache_compat_signature(
        model_name="q4",
        num_layers=10,
        block_size=256,
        layer_cache_types=["QSAQuantizedKVCache"] * 10,
        turboquant_kv_bits=8.0,
    )
    sig_affine4 = _cache_compat_signature(
        model_name="q4",
        num_layers=10,
        block_size=256,
        layer_cache_types=["QSAQuantizedKVCache"] * 10,
        turboquant_kv_bits=4.0,
    )
    sig_nvfp4_bf16 = _cache_compat_signature(
        model_name="q4",
        num_layers=10,
        block_size=256,
        layer_cache_types=["QSAQuantizedKVCache"] * 10,
        turboquant_kv_bits=4.0,
        qsa_kv_mode="nvfp4",
    )
    sig_nvfp4 = _cache_compat_signature(
        model_name="q4",
        num_layers=10,
        block_size=256,
        layer_cache_types=["QSANVFP4KVCache"] * 10,
        turboquant_kv_bits=4.0,
    )
    sig_int8_fp8 = _cache_compat_signature(
        model_name="q4",
        num_layers=10,
        block_size=256,
        layer_cache_types=["QSAInt8FP8KVCache"] * 10,
        turboquant_kv_bits=8.0,
    )
    assert len({sig_bf16, sig_int8, sig_affine4, sig_nvfp4_bf16, sig_nvfp4, sig_int8_fp8}) == 6
    assert _canonicalize_layer_cache_types(["BatchQSANVFP4KVCache"]) == ["QSANVFP4KVCache"]


def test_compact_fp8_tail_stride_aligns_boundaries_and_skips_unaligned():
    from omlx.scheduler import Scheduler, junction_end, system_prefix_end

    req = SimpleNamespace(
        system_prefix_ids=list(range(30)),
        prompt_token_ids=list(range(60)),
        generation_prompt_start=46,
        cached_tokens=0,
    )
    assert system_prefix_end(req, 8192, tail_stride=4) == 28
    assert junction_end(req, 4539, 8192, tail_stride=4) == 0  # 4536 >= limit(46)
    req_long = SimpleNamespace(
        prompt_token_ids=list(range(4600)),
        generation_prompt_start=4545,
        cached_tokens=0,
    )
    assert junction_end(req_long, 4539, 8192, tail_stride=4) == 4536

    sched = Scheduler.__new__(Scheduler)
    sched.config = SimpleNamespace(paged_cache_block_size=8192)
    sched.model = SimpleNamespace()
    sched.paged_ssd_cache_manager = SimpleNamespace(
        _expected_layer_cache_types=["ArraysCache", "QSANVFP4KVCache"]
    )
    sched._boundary_cache_snapshots = {}
    assert sched._prefill_tail_stride() == 4
    assert sched._prefill_tail_stride([QSAFP8IndexKVCache()]) == 4

    # gen_start inside prompt aligns down to stride-4 boundary (4539 -> 4536).
    req_chat = SimpleNamespace(
        prompt_token_ids=list(range(4543)),
        generation_prompt_start=4539,
    )
    assert sched._prefill_tail_plan(req_chat, 0, 4543, True) == (4536, False)
    # Already cached up to the aligned 4536 boundary -> no extra tail stop.
    assert sched._prefill_tail_plan(req_chat, 4536, 7, True) == (None, False)

    # Raw prompt ending off stride-4 (prefill_end=30) pauses at 28 instead of end_tail.
    req_raw = SimpleNamespace(prompt_token_ids=list(range(31)), generation_prompt_start=0)
    assert sched._prefill_tail_plan(req_raw, 0, 31, True) == (28, False)

    # _emit_prefill_tail_snapshot rejects unaligned token counts for compact FP8 caches.
    captured: list[tuple[int, str]] = []
    sched._on_prefill_boundary_snapshot = lambda rid, sc, tc, source="prefill": (
        captured.append((tc, source))
    )
    compact_caches = [QSAFP8IndexKVCache()]
    sched._emit_prefill_tail_snapshot(
        SimpleNamespace(request_id="r1", prompt_token_ids=[]),
        compact_caches,
        4539,
    )
    sched._emit_prefill_tail_snapshot(
        SimpleNamespace(request_id="r1", prompt_token_ids=[]),
        compact_caches,
        4536,
    )
    assert captured == [(4536, "prefill_tail")]


def test_settings_memory_monitor_and_flash_next_warning(caplog):
    s_default = ModelSettings()
    assert s_default.turboquant_kv_scheme == "turboquant"
    assert s_default.qwen4_qsa_indexer_kv_dtype == "auto"

    s_nvfp4 = ModelSettings(
        turboquant_kv_enabled=True,
        turboquant_kv_scheme="nvfp4",
        turboquant_kv_bits=4,
    )
    assert s_nvfp4.turboquant_kv_scheme == "nvfp4"
    assert s_nvfp4.qwen4_qsa_indexer_kv_dtype == "auto"

    with pytest.raises(ValueError, match="nvfp4"):
        ModelSettings(
            turboquant_kv_enabled=True,
            turboquant_kv_scheme="nvfp4",
            turboquant_kv_bits=8,
        )

    with pytest.raises(ValueError, match="qwen4_qsa_indexer_kv_dtype"):
        ModelSettings(qwen4_qsa_indexer_kv_dtype="int4")

    prev_idx = get_qsa_kv_runtime()
    try:
        assert configure_qsa_kv_runtime(kv_scheme="affine8", indexer_kv_dtype="auto") == "bf16"
        assert configure_qsa_kv_runtime(kv_scheme="nvfp4", indexer_kv_dtype="auto") == "fp8"
        assert get_qsa_kv_runtime() == "fp8"

        with caplog.at_level(logging.WARNING):
            caplog.clear()
            configure_qwen4_exp_runtime(
                "/tmp/fake-qwen4-moe",
                kv_scheme="nvfp4",
                model_type="qwen4_moe",
            )
            assert not any("Flash-Next" in r.message for r in caplog.records)

            caplog.clear()
            configure_qwen4_exp_runtime(
                "/tmp/fake-flash-next",
                kv_scheme="nvfp4",
                model_type="qwen4_exp",
            )
            assert any(
                "Flash-Next" in r.message and r.levelno == logging.WARNING
                for r in caplog.records
            )
    finally:
        configure_qsa_kv_runtime(kv_scheme=None, indexer_kv_dtype=prev_idx)

    cfg = SimpleNamespace(
        model_type="qwen4_moe",
        num_key_value_heads=2,
        head_dim=256,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
    )
    nvfp4_caches = [QSANVFP4KVCache() for _ in range(10)]
    int8_fp8_caches = [QSAInt8FP8KVCache() for _ in range(10)]
    full_count, _, _ = collect_kv_layer_specs(nvfp4_caches)
    assert full_count == 10
    assert estimate_qwen4_exp_kv_bytes_per_token(cfg, nvfp4_caches, 2.0) == 6080.0
    assert estimate_qwen4_exp_kv_bytes_per_token(cfg, int8_fp8_caches, 2.0) == 11200.0


def test_native_steel_sparse_gqa_attention_nvfp4_matches_reference():
    from omlx.custom_kernels.attention import fast as attn_fast

    if not attn_fast.is_native_available() or not attn_fast.has_symbol(
        "sparse_gqa_attention_nvfp4"
    ):
        pytest.skip("native sparse_gqa_attention_nvfp4 kernel unavailable")

    mx.random.seed(123)
    prev_nax = qsa_fast._NAX_QSA_MAIN_NVFP4_DISABLED
    prev_native = qsa_fast._NATIVE_QSA_MAIN_NVFP4_DISABLED
    try:
        qsa_fast._NAX_QSA_MAIN_NVFP4_DISABLED = True
        for num_heads in (16, 24):
            for dtype in (mx.bfloat16, mx.float16):
                q = mx.random.normal((1, num_heads, 64, 256)).astype(dtype)
                k = mx.random.normal((1, 2, 4096, 256)).astype(dtype)
                v = mx.random.normal((1, 2, 4096, 256)).astype(dtype)
                k_nv = qsa_nax.quantize_nvfp4_qat(k)
                v_nv = qsa_nax.quantize_nvfp4_qat(v)
                iq = mx.random.normal((1, 64, 4, 128)).astype(dtype)
                pk = mx.to_fp8(mx.random.normal((1, 1024, 128)).astype(dtype))
                mx.eval(q, k_nv[0], k_nv[1], v_nv[0], v_nv[1], iq, pk)

                qsa_fast._NATIVE_QSA_MAIN_NVFP4_DISABLED = False
                out_native = qsa_fast.contiguous_causal_gathered_qsa(
                    q,
                    k_nv,
                    v_nv,
                    iq,
                    None,
                    None,
                    num_query_heads=num_heads,
                    num_key_value_heads=2,
                    head_dim=256,
                    indexer_head_dim=128,
                    compress_ratio=4,
                    token_budget=2048,
                    index_key_norm=lambda x: x,
                    apply_index_rope=lambda x, p: x,
                    pooled_index_keys=pk,
                )
                qsa_fast._NATIVE_QSA_MAIN_NVFP4_DISABLED = True
                out_ref = qsa_fast.contiguous_causal_gathered_qsa(
                    q,
                    k_nv,
                    v_nv,
                    iq,
                    None,
                    None,
                    num_query_heads=num_heads,
                    num_key_value_heads=2,
                    head_dim=256,
                    indexer_head_dim=128,
                    compress_ratio=4,
                    token_budget=2048,
                    index_key_norm=lambda x: x,
                    apply_index_rope=lambda x, p: x,
                    pooled_index_keys=pk,
                )
                mx.eval(out_native, out_ref)
                assert int(mx.sum(mx.isnan(out_native))) == 0
                diff = mx.abs(
                    out_native.astype(mx.float32) - out_ref.astype(mx.float32)
                )
                tol = 0.02 if dtype == mx.bfloat16 else 0.005
                assert float(mx.max(diff)) < tol
    finally:
        qsa_fast._NAX_QSA_MAIN_NVFP4_DISABLED = prev_nax
        qsa_fast._NATIVE_QSA_MAIN_NVFP4_DISABLED = prev_native


def test_memory_monitor_resident_kv_honors_nvfp4_override():
    from omlx.memory_monitor import (
        MemoryMonitor,
        _make_qwen4_exp_prefill_memory_profile,
    )

    cfg = SimpleNamespace(
        model_type="qwen4_moe",
        num_hidden_layers=40,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        full_attention_interval=4,
    )
    profile = _make_qwen4_exp_prefill_memory_profile(cfg, compute_dtype_size=2.0)
    assert profile is not None
    mon = MemoryMonitor(max_kv_cache_memory=None, eviction_enabled=False)
    mon.set_model_info(
        num_layers=40,
        num_kv_heads=2,
        head_dim=256,
        dtype_size=2.0,
        num_attention_heads=16,
        num_kv_cache_layers=10,
        compute_dtype_size=2.0,
        kv_bytes_per_token=6080.0,
        prefill_memory_profile=profile,
    )
    assert mon.is_qwen4_gathered_prefill_profile()
    assert mon.estimate_resident_kv_bytes(262144) == int(6080.0 * 262144)


def test_fp8_indexer_block_scores_bit_exact_and_causal():
    mx.random.seed(321)
    for dtype in (mx.bfloat16, mx.float16):
        pk = mx.to_fp8(mx.random.normal((1, 4096, 128)).astype(dtype))
        for rows in (1, 4, 6, 8, 12):
            iq = mx.random.normal((1, rows, 4, 128)).astype(dtype)
            mx.eval(iq, pk)

            got = qsa_fast._fp8_indexer_block_scores(iq, pk, 128)
            assert got is not None
            ref_hs = qsa_fast._fp8_indexer_head_scores(iq, pk, 128)
            ref = mx.sum(mx.maximum(ref_hs, 0), axis=-2) / math.sqrt(128)
            mx.eval(got, ref)
            assert mx.array_equal(got.view(mx.uint32), ref.view(mx.uint32)).item()

        rows = 8
        past_len = 4094 * 4 - 2
        iq = mx.random.normal((1, rows, 4, 128)).astype(dtype)
        mx.eval(iq, pk)
        got_causal = qsa_fast._fp8_indexer_block_scores(
            iq, pk, 128, past_len=past_len, compress_ratio=4
        )
        assert got_causal is not None
        ref_hs = qsa_fast._fp8_indexer_head_scores(iq, pk, 128)
        ref = mx.sum(mx.maximum(ref_hs, 0), axis=-2) / math.sqrt(128)
        mx.eval(got_causal, ref)
        for r in range(rows):
            complete_r = (past_len + r + 1) // 4
            assert mx.array_equal(
                got_causal[0, r, :complete_r].view(mx.uint32),
                ref[0, r, :complete_r].view(mx.uint32),
            ).item()
            assert bool(mx.all(got_causal[0, r, complete_r:] < -1e30).item())


def test_long_context_decode_and_verify_over_128k_bit_exact():
    """Verify >128K decode & MTP verify (crossing 32,768 blocks) match serial fallback."""
    from omlx.custom_kernels.sparse_index import fast as sparse_fast

    if not sparse_fast.is_native_available() or not sparse_fast.has_symbol(
        "qsa_topk_indices"
    ):
        pytest.skip("native qsa_topk_indices kernel unavailable")

    mx.random.seed(999)
    past_len = 131069
    length = 8
    total_tokens = past_len + length
    total_blocks = total_tokens // 4
    pk = mx.to_fp8(mx.random.normal((1, total_blocks, 128)).astype(mx.bfloat16))
    iq = mx.random.normal((1, length, 4, 128)).astype(mx.bfloat16)
    q = mx.random.normal((1, 16, length, 256)).astype(mx.bfloat16)
    k_w = mx.random.randint(0, 2**31 - 1, (1, 2, total_tokens, 32), dtype=mx.uint32)
    k_s = mx.random.randint(1, 110, (1, 2, total_tokens, 16), dtype=mx.uint8)
    v_w = mx.random.randint(0, 2**31 - 1, (1, 2, total_tokens, 32), dtype=mx.uint32)
    v_s = mx.random.randint(1, 110, (1, 2, total_tokens, 16), dtype=mx.uint8)
    mx.eval(pk, iq, q, k_w, k_s, v_w, v_s)

    bs_batched = qsa_fast._fp8_indexer_block_scores(
        iq, pk, 128, past_len=past_len, compress_ratio=4
    )
    assert bs_batched is not None
    sb_batched = qsa_fast._native_topk_indices(bs_batched, 512, min_rows=1)
    assert sb_batched is not None
    mx.eval(sb_batched)

    prev_blk = qsa_fast._FP8_INDEXER_BLOCK_SCORES_DISABLED
    prev_topk = qsa_fast._NATIVE_QSA_TOPK_DISABLED
    try:
        for r in range(length):
            kt = past_len + r + 1
            complete = kt // 4
            assert int(mx.max(sb_batched[0, r]).item()) < complete

            q_r = mx.contiguous(q[:, :, r : r + 1])
            k_r = (k_w[:, :, :kt], k_s[:, :, :kt])
            v_r = (v_w[:, :, :kt], v_s[:, :, :kt])
            iq_r = iq[:, r : r + 1]
            pk_r = pk[:, :complete]

            out_batched = qsa_fast.contiguous_causal_gathered_qsa_decode(
                q_r,
                k_r,
                v_r,
                iq_r,
                pk_r,
                num_query_heads=16,
                num_key_value_heads=2,
                head_dim=256,
                indexer_head_dim=128,
                compress_ratio=4,
                token_budget=2048,
                selected_blocks=sb_batched[:, r : r + 1, :],
            )

            qsa_fast._FP8_INDEXER_BLOCK_SCORES_DISABLED = False
            qsa_fast._NATIVE_QSA_TOPK_DISABLED = False
            out_fast_serial = qsa_fast.contiguous_causal_gathered_qsa_decode(
                q_r,
                k_r,
                v_r,
                iq_r,
                pk_r,
                num_query_heads=16,
                num_key_value_heads=2,
                head_dim=256,
                indexer_head_dim=128,
                compress_ratio=4,
                token_budget=2048,
            )

            qsa_fast._FP8_INDEXER_BLOCK_SCORES_DISABLED = True
            qsa_fast._NATIVE_QSA_TOPK_DISABLED = True
            out_ref = qsa_fast.contiguous_causal_gathered_qsa_decode(
                q_r,
                k_r,
                v_r,
                iq_r,
                pk_r,
                num_query_heads=16,
                num_key_value_heads=2,
                head_dim=256,
                indexer_head_dim=128,
                compress_ratio=4,
                token_budget=2048,
            )
            mx.eval(out_batched, out_fast_serial, out_ref)
            assert mx.array_equal(out_batched, out_ref).item()
            assert mx.array_equal(out_fast_serial, out_ref).item()
    finally:
        qsa_fast._FP8_INDEXER_BLOCK_SCORES_DISABLED = prev_blk
        qsa_fast._NATIVE_QSA_TOPK_DISABLED = prev_topk



def test_int4_fp8_indexer_blocks_validate_without_quant_meta():
    """Prefix block slicing reads lengths without passing group_size/bits."""
    from omlx.cache.type_handlers import Qwen4QSAInt8FP8KVCacheHandler

    packed = mx.zeros((1, 2, 8, 32), dtype=mx.uint32)
    scales = mx.zeros((1, 2, 8, 4), dtype=mx.bfloat16)
    elements = (packed, scales, scales, packed, scales, scales, mx.zeros((1, 2, 128), dtype=mx.uint8))

    assert Qwen4QSAInt8FP8KVCacheHandler().get_state_seq_len_from_tuple(elements) == 8
