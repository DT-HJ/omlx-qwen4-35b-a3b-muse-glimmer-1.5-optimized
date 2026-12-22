# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Muse Glimmer 1.5 learned-grid q4_gs32_zpf16 KV cache."""

import json
import mlx.core as mx
import pytest

from omlx.cache.paged_ssd_cache import _validate_affine_meta
from omlx.model_settings import validate_kv_compression_settings
from omlx.q4_gs32_zpf16 import (
    Q4_GS32_ZPF16_SCHEME,
    BatchQ4Gs32Zpf16KVCache,
    Q4Gs32Zpf16Codec,
    Q4Gs32Zpf16KVCache,
    is_muse_glimmer_int4_checkpoint,
)
from omlx.turboquant_kv import (
    _slice_state_nd,
    _slice_state_range_nd,
    quantized_cache_class,
)


def _reference_quant_dequant(x: mx.array) -> mx.array:
    prefix = x.shape[:-1]
    dim = x.shape[-1]
    g = dim // 32
    xg = x.astype(mx.float32).reshape(*prefix, g, 32)
    mn = mx.min(xg, axis=-1)
    mx_val = mx.max(xg, axis=-1)
    scale = ((mx_val - mn) / 15.0).astype(mx.float16).astype(mx.float32)
    bias = mn.astype(mx.float16).astype(mx.float32)
    denom = mx.where(scale > 0.0, scale, 1.0)[..., None]
    q = mx.clip(mx.round((xg - bias[..., None]) / denom), 0.0, 15.0)
    q = mx.where(scale[..., None] > 0.0, q, 0.0)
    return (q * scale[..., None] + bias[..., None]).reshape(*prefix, dim)


def test_registry_and_settings_validation():
    assert quantized_cache_class(Q4_GS32_ZPF16_SCHEME) is Q4Gs32Zpf16KVCache
    validate_kv_compression_settings(Q4_GS32_ZPF16_SCHEME, 4)
    with pytest.raises(ValueError):
        validate_kv_compression_settings(Q4_GS32_ZPF16_SCHEME, 8)
    with pytest.raises(ValueError):
        validate_kv_compression_settings(Q4_GS32_ZPF16_SCHEME, 3)


def test_is_muse_glimmer_int4_checkpoint():
    glimmer_cfg = {
        "model_type": "muse_glimmer",
        "quantization_config": {"bits": 4, "group_size": 64, "mode": "affine"},
        "text_config": {
            "model_type": "muse_glimmer_text",
            "layer_types": ["sliding_attention", "full_attention"],
        },
    }
    assert is_muse_glimmer_int4_checkpoint(glimmer_cfg) is True
    assert is_muse_glimmer_int4_checkpoint({"model_type": "qwen3"}) is False
    glimmer_bf16 = {**glimmer_cfg, "quantization_config": None}
    assert is_muse_glimmer_int4_checkpoint(glimmer_bf16) is False


def test_codec_quant_dequant_parity_and_memory():
    mx.random.seed(42)
    x = mx.random.normal((1, 2, 64, 128)).astype(mx.bfloat16)
    codec = Q4Gs32Zpf16Codec(128)
    state = codec.quantize(x)

    assert state.norms.shape == (1, 2, 64, 8)
    assert state.norms.dtype == mx.float16
    assert state.indices.shape == (1, 2, 64, 16)
    assert state.indices.dtype == mx.uint32

    # 13 global layers, 2 KV heads, K+V: 4,160 B/token -> 4.0625 GiB @ 1M
    bytes_per_kv_head_token = (state.norms.nbytes + state.indices.nbytes) // (2 * 64)
    assert bytes_per_kv_head_token == 80
    assert bytes_per_kv_head_token * 2 * 2 * 13 == 4160

    deq = codec.dequantize(state, dtype=mx.float32)
    ref = _reference_quant_dequant(x)
    max_err = float(mx.max(mx.abs(deq - ref)).item())
    assert max_err < 1e-3, f"max_err={max_err}"


def test_fused_quantize_matches_codec():
    mx.random.seed(7)
    k = mx.random.normal((1, 2, 32, 128)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, 32, 128)).astype(mx.bfloat16)
    cache = Q4Gs32Zpf16KVCache()
    fk, fv = cache._try_fused_kv_quantize(k, v)
    if fk is None:
        pytest.skip("Metal GPU not available")
    rk = cache.key_codec.quantize(k)
    rv = cache.value_codec.quantize(v)
    dk_fused = cache.key_codec.dequantize(fk, mx.float32)
    dk_ref = cache.key_codec.dequantize(rk, mx.float32)
    dv_fused = cache.value_codec.dequantize(fv, mx.float32)
    dv_ref = cache.value_codec.dequantize(rv, mx.float32)
    # Allow 1-bit tie-breaking on exact 0.5 rounding boundaries.
    assert float(mx.mean(mx.abs(dk_fused - dk_ref)).item()) < 1e-3
    assert float(mx.mean(mx.abs(dv_fused - dv_ref)).item()) < 1e-3
    assert fk.norms.dtype == mx.float16
    assert fk.indices.dtype == mx.uint32


@pytest.mark.parametrize("q_len,mask", [(1, None), (4, "causal"), (16, "causal")])
def test_fused_decode_and_verify_attention_parity(q_len, mask):
    mx.random.seed(123)
    kv_len = 300
    k = mx.random.normal((1, 2, kv_len, 128)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, kv_len, 128)).astype(mx.bfloat16)
    q = mx.random.normal((1, 32, q_len, 128)).astype(mx.bfloat16)

    cache = Q4Gs32Zpf16KVCache()
    ks, vs = cache.update_and_fetch(k, v)
    scale = 128**-0.5

    out = cache.attention(q, ks, vs, scale=scale, mask=mask)
    dk, dv = cache.dequantize(ks, vs)
    ref = mx.fast.scaled_dot_product_attention(
        q, dk, dv, scale=scale, mask=mask
    )
    max_err = float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item())
    mean_err = float(mx.mean(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert mean_err < 1e-2, f"mean_err={mean_err}, max_err={max_err}"
    assert max_err < 5e-2, f"max_err={max_err}"


def test_trim_rollback_and_meta_roundtrip():
    mx.random.seed(99)
    k1 = mx.random.normal((1, 2, 160, 128)).astype(mx.bfloat16)
    v1 = mx.random.normal((1, 2, 160, 128)).astype(mx.bfloat16)
    k2 = mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16)
    v2 = mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16)

    cache = Q4Gs32Zpf16KVCache()
    cache.update_and_fetch(k1, v1)
    cache.update_and_fetch(k2, v2)
    assert cache.offset == 176

    # DFlash-2 style verify rollback
    trimmed = cache.trim(10)
    assert trimmed == 10
    assert cache.offset == 166

    meta = cache.meta_state
    assert meta[3] == Q4_GS32_ZPF16_SCHEME
    assert _validate_affine_meta(meta, Q4_GS32_ZPF16_SCHEME) == meta
    with pytest.raises(ValueError):
        _validate_affine_meta(meta, "affine4")

    state = cache.state
    restored = Q4Gs32Zpf16KVCache.from_state(state, meta)
    assert restored.offset == 166
    rk, rv = restored.dequantize()
    ck, cv = cache.dequantize()
    assert float(mx.max(mx.abs(rk.astype(mx.float32) - ck.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(rv.astype(mx.float32) - cv.astype(mx.float32))).item()) == 0.0

    # Verify 4D-aware range slicing
    sliced = _slice_state_range_nd(state[0], 10, 42)
    assert sliced.norms.shape == (1, 2, 32, 8)
    assert sliced.indices.shape == (1, 2, 32, 16)
    prefix = _slice_state_nd(state[0], 20)
    assert prefix.norms.shape == (1, 2, 20, 8)


def test_batch_merge_and_attention():
    mx.random.seed(11)
    c1 = Q4Gs32Zpf16KVCache()
    c2 = Q4Gs32Zpf16KVCache()
    c1.update_and_fetch(
        mx.random.normal((1, 2, 48, 128)).astype(mx.bfloat16),
        mx.random.normal((1, 2, 48, 128)).astype(mx.bfloat16),
    )
    c2.update_and_fetch(
        mx.random.normal((1, 2, 64, 128)).astype(mx.bfloat16),
        mx.random.normal((1, 2, 64, 128)).astype(mx.bfloat16),
    )
    merged = BatchQ4Gs32Zpf16KVCache.merge([c1, c2])
    assert isinstance(merged, BatchQ4Gs32Zpf16KVCache)
    q = mx.random.normal((2, 32, 1, 128)).astype(mx.bfloat16)
    out = merged.attention(q, scale=128**-0.5, mask=None)
    assert out.shape == (2, 32, 1, 128)


def test_strided_sliced_decode_attention_no_contiguous_copy():
    """Verify the strided kernel matches reference on non-contiguous KV slices."""
    mx.random.seed(77)
    cache = Q4Gs32Zpf16KVCache()
    k = mx.random.normal((1, 2, 300, 128)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, 300, 128)).astype(mx.bfloat16)
    # 300 tokens into a 512-token capacity buffer -> sliced view has stride != shape[2]
    ks, vs = cache.update_and_fetch(k, v)
    raw_k = cache._unwrap(ks)
    raw_v = cache._unwrap(vs)
    assert raw_k.norms.shape[2] == 300
    assert cache.keys.norms.shape[2] >= 512

    q = mx.random.normal((1, 32, 1, 128)).astype(mx.bfloat16)
    scale = 128**-0.5
    out = cache.attention(q, ks, vs, scale=scale, mask=None)
    dk, dv = cache.dequantize(raw_k, raw_v)
    ref = mx.fast.scaled_dot_product_attention(q, dk, dv, scale=scale, mask=None)
    max_err = float(
        mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()
    )
    assert max_err < 5e-2, f"strided max_err={max_err}"

    # Verify a non-contiguous stride slice along axis 2 directly
    ks_mid = _slice_state_range_nd(cache.keys, 40, 220)
    vs_mid = _slice_state_range_nd(cache.values, 40, 220)
    out_mid = cache.attention(q, ks_mid, vs_mid, scale=scale, mask=None)
    dk_mid, dv_mid = cache.dequantize(ks_mid, vs_mid)
    ref_mid = mx.fast.scaled_dot_product_attention(
        q, dk_mid, dv_mid, scale=scale, mask=None
    )
    max_err_mid = float(
        mx.max(mx.abs(out_mid.astype(mx.float32) - ref_mid.astype(mx.float32))).item()
    )
    assert max_err_mid < 5e-2, f"mid-slice max_err={max_err_mid}"


def test_strided_fused_qknorm_and_emit_dequant_parity():
    """Verify fused strided quantize + in-register qk_norm + emit_dequant."""
    mx.random.seed(2026)
    B, H_q, H_kv, L, D = 1, 32, 2, 128, 128
    eps = 1e-5
    k_raw = mx.random.normal((B, L, H_kv, D)).astype(mx.bfloat16)
    v_raw = mx.random.normal((B, L, H_kv, D)).astype(mx.bfloat16)
    q = mx.random.normal((B, H_q, L, D)).astype(mx.bfloat16)

    # Non-contiguous transposed views matching projection output layout.
    k_t = k_raw.transpose(0, 2, 1, 3)
    v_t = v_raw.transpose(0, 2, 1, 3)

    fused_cache = Q4Gs32Zpf16KVCache()
    ks_f, vs_f = fused_cache.update_and_fetch(
        k_t, v_t, k_norm_eps=eps, emit_dequant=True
    )
    if fused_cache._pending_prefill_deq is None:
        pytest.skip("Metal GPU not available")
    pending = fused_cache._pending_prefill_deq
    assert pending[2] == L
    out_fused = fused_cache.attention(q, ks_f, vs_f, scale=D**-0.5, mask="causal")
    # Pending dequant pair must be consumed once and cleared immediately.
    assert fused_cache._pending_prefill_deq is None

    # Reference: separate rms_norm + contiguous transpose + quantize + dequant + SDPA
    k_normed = mx.fast.rms_norm(k_raw, None, eps).transpose(0, 2, 1, 3)
    ref_cache = Q4Gs32Zpf16KVCache()
    ks_r, vs_r = ref_cache.update_and_fetch(k_normed, v_t)
    dk_r, dv_r = ref_cache.dequantize(ks_r, vs_r)
    ref_out = mx.fast.scaled_dot_product_attention(
        q, dk_r, dv_r, scale=D**-0.5, mask="causal", force_fused=True
    )

    # Compare packed dequantized states and attention output.
    dk_f, dv_f = fused_cache.dequantize(ks_f, vs_f)
    k_mean_err = float(
        mx.mean(mx.abs(dk_f.astype(mx.float32) - dk_r.astype(mx.float32))).item()
    )
    v_max_err = float(
        mx.max(mx.abs(dv_f.astype(mx.float32) - dv_r.astype(mx.float32))).item()
    )
    out_mean_err = float(
        mx.mean(mx.abs(out_fused.astype(mx.float32) - ref_out.astype(mx.float32))).item()
    )
    assert k_mean_err == 0.0, f"k_mean_err={k_mean_err}"
    assert v_max_err == 0.0, f"v_max_err={v_max_err}"
    assert out_mean_err < 5e-3, f"out_mean_err={out_mean_err}"


def test_cold_prefill_direct_buffer_ownership_over_1024():
    """Verify cold prefill >1024 tokens owns packed state directly and decodes."""
    mx.random.seed(314)
    B, H_q, H_kv, L, D = 1, 32, 2, 1100, 128
    k_t = mx.random.normal((B, L, H_kv, D)).astype(mx.bfloat16).transpose(0, 2, 1, 3)
    v_t = mx.random.normal((B, L, H_kv, D)).astype(mx.bfloat16).transpose(0, 2, 1, 3)
    q_prefill = mx.random.normal((B, H_q, L, D)).astype(mx.bfloat16)
    cache = Q4Gs32Zpf16KVCache()
    ks, vs = cache.update_and_fetch(k_t, v_t, k_norm_eps=1e-5, emit_dequant=True)
    assert cache.keys.norms.shape[2] == L
    assert cache.offset == L
    out_p = cache.attention(q_prefill, ks, vs, scale=D**-0.5, mask="causal")
    assert out_p.shape == (B, H_q, L, D)
    assert cache._pending_prefill_deq is None

    # Subsequent decode step grows capacity cleanly and stays accurate.
    k_d = mx.random.normal((B, H_kv, 1, D)).astype(mx.bfloat16)
    v_d = mx.random.normal((B, H_kv, 1, D)).astype(mx.bfloat16)
    q_d = mx.random.normal((B, H_q, 1, D)).astype(mx.bfloat16)
    ks_d, vs_d = cache.update_and_fetch(k_d, v_d)
    assert cache.offset == L + 1
    out_d = cache.attention(q_d, ks_d, vs_d, scale=D**-0.5, mask=None)
    dk, dv = cache.dequantize(ks_d, vs_d)
    ref_d = mx.fast.scaled_dot_product_attention(q_d, dk, dv, scale=D**-0.5, mask=None)
    max_err = float(
        mx.max(mx.abs(out_d.astype(mx.float32) - ref_d.astype(mx.float32))).item()
    )
    assert max_err < 5e-2, f"decode max_err={max_err}"


def test_default_kv_applies_only_to_unset_int4(tmp_path):
    from omlx.model_settings import ModelSettings
    from omlx.q4_gs32_zpf16 import with_default_kv_settings

    def write(overrides):
        cfg = {
            "model_type": "muse_glimmer",
            "quantization_config": {"bits": 4, "group_size": 64, **overrides},
            "text_config": {"layer_types": ["full_attention"]},
        }
        (tmp_path / "config.json").write_text(json.dumps(cfg))

    write({"a": {"bits": 8, "group_size": 32}})
    on = with_default_kv_settings(ModelSettings(), tmp_path)
    assert on.turboquant_kv_enabled is True
    assert on.turboquant_kv_scheme == "q4_gs32_zpf16"
    assert on.turboquant_skip_last is False

    for kept in (
        ModelSettings(turboquant_kv_enabled=False),
        ModelSettings(vlm_mtp_enabled=True),
    ):
        assert with_default_kv_settings(kept, tmp_path) is kept

    write({"a": {"bits": 5, "group_size": 64}})  # oQ mixed precision
    unset = ModelSettings()
    assert with_default_kv_settings(unset, tmp_path) is unset
