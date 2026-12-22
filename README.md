> [!WARNING]
> **Muse Glimmer 1.5: we recommend `oQ4e` weights with the `affine4` KV cache.** Meta trained the INT4 weights and INT4 KV cache with QAD, but in our tests that did not pay off. Against a BF16 reference, the INT4 weights drifted much further than `oQ4e` (mean KL 0.061 vs 0.025). The INT4 KV cache was only slightly closer than `affine4` and uses about 18% more memory. Use the QAD path only if you are curious about it.

> [!WARNING]
> **Qwen4-35B-A3B: we recommend `oQ8e` weights with the `affine4` KV cache.** The NVFP4 KV cache and FP8 indexer follow Qwen's QAT setup, but we measured no quality gain from either over `affine4` and the BF16 indexer. Treat them as experimental.

**A note from me.** My quality tests used NLL and KLD on a limited corpus, so please do not take them as the final word either; my implementation may also fall short. I wanted to run Qwen4 and Muse Glimmer 1.5 as close to their QAT and QAD setups as I could, and in real work the quality felt very satisfying. Still, I cannot rule out that these are simply very good models, so I am going back to oMLX's more standard quantization. I learned a lot, and I will keep sharing things I am curious about as experimental forks from time to time. Thank you.

# oMLX (QAT/QAD fork)

A fork of [oMLX](https://github.com/jundot/omlx) whose purpose is an
**optimal implementation matched to QAT/QAD trained formats**: when a model
was quantization-aware trained with a specific weight, activation, or KV
format, this fork runs that exact format instead of substituting a
serving-time PTQ approximation.

Currently covered:

- **Qwen4-35B-A3B** — QAT NVFP4 KV cache + compact FP8 QSA indexer
- **Muse Glimmer 1.5** — QAD INT4 weights, W4A8 (INT8-activation) prefill,
  trained INT4 KV (`q4_gs32_zpf16`)

The fork is periodically rebased onto upstream oMLX `main`. Current base:
upstream `main` @ `ac72c2f8` (0.8.7). Operational-only commits (usage
logging, weight-override sidecars) are intentionally excluded.

> **Related research:** [1Cat-vLLM-Muse-Glimmer-Optimized](https://github.com/DT-HJ/1Cat-vLLM-Muse-Glimmer-Optimized) — Muse Glimmer 1.5 served in its trained NVFP4 format on NVIDIA Tesla V100 (SM70).

> **Note:** the change list and measurements below describe an earlier revision of
> this fork and have not been updated or re-measured for the current code.

## Changes vs upstream

| Area | Change | Status |
|---|---|---|
| Qwen4-35B-A3B | QAT NVFP4 KV cache and FP8 indexer Metal/NAX kernels, fused FP8 indexer block scores, batch native top-k over 128K, non-NAX Steel NVFP4 QSA prefill kernel, 5-tensor SSD persistence for the NVFP4/FP8 KV state | Included (5 commits rebased onto `ac72c2f8`) |
| Muse Glimmer 1.5 | A8 prefill routing for `muse_glimmer` through the QxA8 INT8-activation kernels (incl. Q6 tile classification, so mixed-bit builds route 416/416 projections; `lm_head` stays A16) | Included (upstream PR jundot/omlx#6672) |
| Muse Glimmer 1.5 | Trained INT4 KV cache `q4_gs32_zpf16` (asymmetric INT4, group size 32, FP16 scale+zero-point) for the 13 global-attention layers, with fused quantize/decode/verify Metal kernels and prefix/SSD cache support | Included |
| Muse Glimmer 1.5 | Fix: `dflash_draft_quant_enabled: false` was ignored and the QAT W4A16 DFlash-2 drafter was requantized on load | Included |
| Common A8 prefill | Stage-A quantize fusion (`Qa` permutation + scale transpose), Q5/Q6 bit-extraction specialization | Included |
| Common | Sliding-window attention uses native SDPA `window_size` instead of a dense bool mask; wrapper-order guard so a late Q4 patch cannot silently shadow the A8 wrapper | Included |
| Muse Glimmer 1.5 | Fused FP32-internal Metal kernels for centered RMSNorm, MLP residual transitions, and `qk_norm` scaling, gated to `>= 64` token rows (`_FUSED_NORM_MIN_ROWS = 64`) with `@mx.compile` fallback below that threshold | Included (upstream PR jundot/omlx#6795) |

## Measured improvements

Measured on MacBook Pro, M5 Max 40-core GPU, 128 GB unified memory, against
upstream oMLX 0.8.7 (`ac72c2f8`) with the same weights, unless noted.
Prefill/decode in `tok/s`.

### Muse Glimmer 1.5 (INT4 QAD weights)

| Metric | Upstream / baseline | This fork | Change |
|---|---:|---:|---:|
| Prefill 2K (A8 routing only) | 1,035.8 | 1,474.9 | **1.42×** |
| Prefill 8K (A8 routing only) | 754.1 | 1,158.9 | **1.54×** |
| Prefill 8K / 32K (native sliding-window SDPA, incremental) | — | — | **+4.0% / +6.1%** |
| Prefill 2K / 4K / 8K / 16K / 32K / 64K (fused FP32 RMSNorm/residual/qk-scale, `oQ4e`, server ABBA `n=4`, `_FUSED_NORM_MIN_ROWS=64`) | 1.382 / 2.569 / 5.054 / 10.500 / 22.925 / 48.687 s | 1.293 / 2.379 / 4.834 / 9.743 / 21.010 / 45.960 s | **+6.9% / +8.0% / +4.6% / +7.8% / +9.1% / +5.9%** (64K peak `-260.03 MiB`, `-1.13%`; decode `c=1..8` `-0.2%` to `+1.1%`; M4 Max `2K–16K` `+2.0%` to `+4.4%`, `c=1` decode `+0.02%`, 16K peak `-80.06 MiB`) |
| **Prefill 2K, full fork stack E2E** (`chunk=2048`) | 1,035.8 | **1,563.3** (`1.310 s`) | **1.51×** |
| **Prefill 8K, full fork stack E2E** (`chunk=2048`) | 754.1 | **1,606.6** (`5.099 s`) | **2.13×** |
| **Prefill 32K, full fork stack E2E** (`chunk=2048`) | — | **1,314.3** (`24.931 s`) | full-stack baseline |
| Decode, single token, 2K / 32K (BF16 KV vs fork, no DFlash) | ~29.7 (short) | 28.49 / 26.54 | bandwidth-bound |
| Decode at 128K context (`q4_gs32_zpf16` vs BF16 KV) | 24.77 | 26.43 | **+6.7%** |
| Decode with DFlash-2, avg over 6 prompts (greedy) | 31.42 (drafter off) | 84.79 | **2.70×** (drafter itself is upstream; this fork fixes its load-time requantization and verifies `q4_gs32_zpf16` combination) |
| KV cache, 1Mi context | ~13.1 GiB (BF16) | **4.14 GiB** (`q4_gs32_zpf16`, 4,160 B/tok) | **0.31×** |

Notes: A8 applies to prefill only; decode/verify and `lm_head` run A16.
The trained KV grid is reproduced exactly; vs upstream `affine4` KV
(3,536 B/token) `q4_gs32_zpf16` uses ~18% more bytes but matches the trained
format and measures lower KL against a BF16-KV teacher. Greedy output under
DFlash-2 is not bit-identical to single-token decode: batch verify (`M>1`)
changes reduction order, and near-tie argmax flips at the BF16 1-ULP level
occur (also with BF16 KV); no quality impact was measured.

One upstream-template caveat: the Glimmer 1.5 chat template injects the
current date (`current_date`, defaulting to `strftime_now`) near the very front
of the prompt, in the system header. A session that crosses midnight therefore
changes its prefix and loses the whole prefix cache on the first request of the
new day. If that matters, remove the automatic date from your local copy of
`chat_template.jinja`, or pin `current_date` via `chat_template_kwargs`. This
fork does not modify the checkpoint template.

### Qwen4-35B-A3B (`oQ8e-mtp`, QAT NVFP4 KV + compact FP8 indexer)

Recorded on M5 Max 40-core, 128 GiB with `oMLX 0.8.6rc1` + Qwen4 NVFP4/FP8
patches (`qwen4_ple_ssd_offload=true`, `a8_prefill_enabled=true`,
`qwen4_qsa_kv_dtype="nvfp4"`, `qwen4_qsa_indexer_kv_dtype="auto"`).

| Metric | Reference | This fork (NVFP4 + FP8 idx) | Notes |
|---|---:|---:|---|
| Prefill `8k` (~6.6K) | 5,186.1 (Splash `int8`) | **5,462.0** (`1.201 s`) | +5.3% vs Splash `int8` |
| Prefill `32k` (~26.1K) | 4,841.5 (Splash `int8`) | **5,611.8** (`4.658 s`) | +15.9% vs Splash `int8` |
| Prefill `64k` (~52.2K) | 4,651.7 (Splash `int8`) | **5,427.4** (`9.617 s`) | +16.7% vs Splash `int8` |
| Prefill `128k` (~104.3K) | 4,326.8 (Splash `int8`) | **4,692.9** (`22.225 s`) | +8.5% vs Splash `int8` |
| Decode (MTP, `oQ8e-mtp@a6ecad024f`) | — | **182.7** (code) / **158.0** (`8k`) / **126.8** (`32k`) / **138.2** (prose) | greedy |
| KV + indexer, per token | 6,400 B (NVFP4 KV + BF16 indexer) | **6,080 B** (FP8 indexer keys) | **−5.0%**; 5.94 GiB at 1M context |
| Peak memory (`phys_footprint`) at 128K | — | **42.35 GiB** (idle `37.80 GiB`) | PLE mmap |

## Measured on Mac Studio M5 Ultra

A separate measurement on different hardware. These numbers are **not
comparable** with the M5 Max tables above (different chip, GPU core count,
memory, base version, and harness); do not read them as a scaling factor.

- **Hardware:** Mac Studio, M5 Ultra, 64-core GPU, 96 GiB unified memory.
- **Date:** 2026-12-21.
- **Software:** this fork at `3539bf7` (oMLX 0.8.7 base), MLX 0.32.5.
- **Method:** the server's loaded model was unloaded first, then the
  `EnginePool` and the built-in `admin.benchmark` `_run_single_test` were driven
  directly. One request at a time, short warm-up, Python code corpus with a
  fixed prefix, temperature 0, `top_p` 1, max 192 output tokens,
  `prefill_step_size` 2,048, zero cache hits. 2K / 8K / 32K are exactly 2,048 /
  8,192 / 32,768 tokens. Each length was run for **2 passes after a warm-up and
  the table reports the second pass** (closer to repeated use; the first pass
  pays one-time kernel preparation costs). Model load time is excluded.
- **Peak memory** is the maximum **MLX-reported** memory over both passes. It is
  not system-wide and not directly comparable to the `phys_footprint` figure
  above.
- Only the two configurations below are reported here.

### Same-length code input

Cells are prefill / decode in `tok/s`.

| Configuration | 2K | 8K | 32K | 32K TTFT (s) | Peak (GiB) |
|---|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 INT4, this fork + DFlash | 2,452 / 159.3 | 2,428 / 128.4 | 2,260 / 75.6 | 14.50 | 21.10 |
| Qwen4-35B-A3B `oQ8e-mtp` (reference), this fork + MTP | 8,557 / 195.7 | 8,423 / 231.6 | 8,610 / 223.5 | 3.81 | 38.95 |

The first pass is much slower than the second (for example Glimmer + DFlash at
2K decoded at 50.0 tok/s on pass 1 and 159.3 tok/s on pass 2), because of
one-time preparation for new operation shapes and system state. With only two
passes, do not rank near-equal results.

### Six short prompts

One run each, greedy decode in `tok/s`, arithmetic mean. The prompts are
encoded directly with each model's tokenizer, without a chat template or a
real agent system prompt.

| Configuration | Mean decode (`tok/s`) |
|---|---:|
| Muse Glimmer 1.5 INT4, this fork + DFlash | 94.6 |
| Qwen4-35B-A3B `oQ8e-mtp` (reference), this fork + MTP | 186.2 |

### Long context (single run per length)

Each length was measured once in a separate process. The Qwen4 `8k`/`32k`/
`64k`/`128k` labels correspond to about 6.6K / 26.1K / 52.2K / 104.3K real
input tokens, rounded to integers here. For Glimmer, 104,300 tokens and the full
131,072-token window minus the 192-token output budget (130,880) were measured.

| Configuration | Input tokens | Prefill (`tok/s`) | Decode (`tok/s`) | TTFT (s) | Peak (GiB) |
|---|---:|---:|---:|---:|---:|
| Qwen4 `oQ8e-mtp` + MTP | 6,600 | 3,855.8 | 233.8 | 1.71 | 37.93 |
| Qwen4 `oQ8e-mtp` + MTP | 26,100 | 6,612.4 | 197.0 | 3.95 | 38.87 |
| Qwen4 `oQ8e-mtp` + MTP | 52,200 | 8,402.5 | 182.7 | 6.21 | 39.11 |
| Qwen4 `oQ8e-mtp` + MTP | 104,300 | 7,912.9 | 172.3 | 13.18 | 39.52 |
| Glimmer INT4 + DFlash | 104,300 | 1,838.9 | 38.2 | 56.72 | 21.43 |
| Glimmer INT4 + DFlash | 130,880 | 1,726.3 | 55.4 | 75.82 | 21.52 |

### Interpretation limits

- The Qwen4 reference weights are the `oQ8e-mtp` revision `a6ecad024f`, the same
  as in the section above, loaded only from a dedicated benchmark directory.
- Fork settings: Glimmer INT4 uses A8 prefill and `q4_gs32_zpf16` KV on the 13
  global layers, with requantization of the original DFlash-2 draft weights
  turned off. Qwen4 uses PLE SSD offload, A8 prefill, NVFP4 KV, and the FP8
  indexer.
- Comparisons with the previously released app (0.8.6rc2 with its own
  per-model settings) changed the version and several settings at the same
  time, so **any difference against it is not attributed to this fork** and is
  not reported here. Likewise, the ratio between speculative decoding on and
  off inside this fork is not an app-change effect, since the previous app
  already used speculative decoding.
- This is a speed test only. It does not evaluate code-execution success,
  hallucination, multilingual mixing, or long-horizon planning accuracy, and
  results depend on the generated content.

## Models used

| Model | Weights | Notes |
|---|---|---|
| Muse Glimmer 1.5 30B INT4 | [seudonym/Muse-Glimmer-1.5-30B-INT4-MLX-gs64](https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-INT4-MLX-gs64) | Bit-exact MLX repack of Meta's QAD checkpoint [meta-models/Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4); codes preserved, no re-quantization |
| Muse Glimmer 1.5 DFlash-2 drafter | [seudonym/Muse-Glimmer-1.5-30B-INT4-DFlash2-MLX-gs64](https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-INT4-DFlash2-MLX-gs64) | Load with `dflash_draft_quant_enabled: false` |
| Qwen4-35B-A3B (`oQ8e-mtp`) | [mlx-community/Qwen4-35B-A3B-oQ8e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ8e-mtp) (`@a6ecad024f`) | Base weights [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B); 8-bit mixed affine + PLE `group_size=32` 128-way shards |

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/icon-rounded-dark.svg" width="140">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/icon-rounded-light.svg" width="140">
    <img alt="oMLX" src="docs/images/icon-rounded-light.svg" width="140">
  </picture>
</p>

<h1 align="center">oMLX</h1>
<p align="center"><b>LLM inference, optimized for your Mac</b><br>Continuous batching and tiered KV caching, managed directly from your menu bar.</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License">
  <img src="https://img.shields.io/badge/python-3.11--3.13-green" alt="Python 3.11-3.13">
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple" alt="Apple Silicon">
</p>

<p align="center">
  <a href="mailto:junkim.dot@gmail.com">junkim.dot@gmail.com</a> · <a href="https://omlx.ai/me">https://omlx.ai/me</a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#features">Features</a> ·
  <a href="#models">Models</a> ·
  <a href="#cli-configuration">CLI Configuration</a> ·
  <a href="https://omlx.ai/benchmarks">Benchmarks</a> ·
  <a href="https://omlx.ai">oMLX.ai</a>
</p>

<p align="center">
  <b>English</b> ·
  <a href="README.zh.md">中文</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.it.md">Italiano</a>
</p>

---

<p align="center">
  <img src="docs/images/omlx_dashboard.png" alt="oMLX Admin Dashboard" width="800">
</p>

> *Every LLM server I tried made me choose between convenience and control. I wanted to pin everyday models in memory, auto-swap heavier ones on demand, set context limits - and manage it all from a menu bar.*
>
> *oMLX persists KV cache across a hot in-memory tier and cold SSD tier - even when context changes mid-conversation, all past context stays cached and reusable across requests, making local LLMs practical for real coding work with tools like Claude Code. That's why I built it.*

## Install

### macOS App

Download the `.dmg` from [Releases](https://github.com/jundot/omlx/releases), drag to Applications, done. The app includes in-app auto-update, so future upgrades are just one click. The macOS app also installs a lightweight `~/.omlx/bin/omlx` CLI shim so terminal commands and Apple Shortcuts can control the app-managed server.

### Homebrew

```bash
brew tap jundot/omlx https://github.com/jundot/omlx
brew install jundot/omlx/omlx --with-custom-kernel   # With native custom kernels (needs full Xcode)
# No full Xcode? brew install jundot/omlx/omlx installs without the kernels

# Upgrade to the latest version
brew update && brew upgrade omlx

# Run as a background service (auto-restarts on crash)
omlx start

# Optional: MCP (Model Context Protocol) support, then restart to load it
/opt/homebrew/opt/omlx/libexec/bin/pip install mcp
omlx restart
```

### From Source

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make install                # Editable install with the web UI and native custom kernels
# No full Xcode? make install-no-kernels installs without the kernels
make mcp                    # Optional: MCP support, restart `omlx serve` to load it
```

Requires macOS 15.0+ (Sequoia), Python 3.11–3.13, and Apple Silicon (M1/M2/M3/M4/M5).

> **Note on native custom kernels:** GLM-5.2, MiniMax M3, and Qwen3.5 need them.
> Without them those families silently fall back to much slower generic paths --
> for GLM-5.2 the fused DSA prefill is roughly 30x faster with the kernels
> (measured 845 vs ~29 tok/s on an M3 Ultra), and the fallback also uses more
> memory (#2137). `make install` builds them and checks that each one loads. That
> needs full Xcode with the Metal toolchain (`xcodebuild -downloadComponent
> MetalToolchain`); Command Line Tools alone do not provide it (`xcrun: error:
> unable to find utility "metal"`). Without Xcode, use the official DMG, which
> ships the kernels precompiled, or `make install-no-kernels`. A plain
> `pip install -e .` also skips them. `make kernels` rebuilds only the kernels
> from scratch. Homebrew builds them with `--with-custom-kernel`, which also needs
> full Xcode. To verify any install:
>
> ```bash
> python -c "from omlx.custom_kernels import native_kernel_status; print(native_kernel_status())"
> ```

## Quickstart

### macOS App

Launch oMLX from your Applications folder. The Welcome screen guides you through three steps - model directory, server start, and first model download. That's it. To connect OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, or DeepSeek Harness, see [Integrations](#integrations).

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.36.32.png" alt="oMLX Welcome Screen" width="360">
  <img src="docs/images/Screenshot 2026-02-10 at 00.34.30.png" alt="oMLX Menubar" width="240">
</p>

### CLI

```bash
# Managed background server (macOS app or Homebrew install)
omlx start
omlx stop
omlx restart

# Foreground server attached to this terminal
omlx serve --model-dir ~/models
```

The server discovers LLMs, VLMs, embedding models, and rerankers from subdirectories automatically. Any OpenAI-compatible client can connect to `http://localhost:8000/v1`. A built-in chat UI is also available at `http://localhost:8000/admin/chat`.

### Homebrew Service

If you installed via Homebrew, you can run oMLX as a managed background service:

```bash
omlx start                    # Start via brew services
omlx stop                     # Stop
omlx restart                  # Restart

brew services start omlx    # Start (auto-restarts on crash)
brew services stop omlx     # Stop
brew services restart omlx  # Restart
brew services info omlx     # Check status
```

The service runs `omlx serve` with zero-config defaults (`~/.omlx/models`, port 8000). `omlx start`, `omlx stop`, and `omlx restart` are the portable lifecycle commands; Homebrew installs delegate them to `brew services`. To customize, run `omlx serve --model-dir /your/path` once to persist settings to `~/.omlx/settings.json`.

Logs are written to two locations:
- **Service log**: `$(brew --prefix)/var/log/omlx.log` (stdout/stderr)
- **Server log**: `~/.omlx/logs/server.log` (structured application log)

## Features

Supports text LLMs, vision-language models (VLM), OCR models, embeddings, and rerankers on Apple Silicon.

### Admin Dashboard

Web UI at `/admin` for real-time monitoring, model management, chat, benchmark, and per-model settings. Supports English, Korean, Japanese, Chinese, French, Russian, Spanish, and Brazilian Portuguese. All CDN dependencies are vendored for fully offline operation.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.45.34.png" alt="oMLX Admin Dashboard" width="720">
</p>

### Experimental Multi-Mac Inference

Source builds can split one downloaded language model across unequal-memory Macs
using MLX pipeline ranks over Ring or Thunderbolt RDMA/JACCL. The Cluster
dashboard handles read-only peer discovery, strict SSH/runtime verification,
byte-aware unequal shard planning, measured compute/link rebalancing,
headroom-aware execution tuning, activation, and a live shard/performance map
on both Macs. Interactive, balanced, and throughput profiles expose coalesced
batching, prompt-cache affinity, rotating-KV limits, Ring connection tuning,
and a capability-gated experimental token-only output path. See
[Distributed inference across Macs](docs/experimental/distributed-cluster.md) for setup,
security boundaries, current limitations, and the physical-hardware validation
checklist.

A paired Mac can also speed up prefill without splitting the model: the
[Prefill Accelerator](docs/experimental/prefill-accelerator.md) runs the first
layers of long prompts on the other Mac while the model, its cache and
decoding stay on this one (DeepSeek V4.1, GLM-5.3, Qwen3.8 Flash-Next,
Qwen3.8 27B, MiniMax M3 and Inkling 2). The helper can also be a Linux machine with
NVIDIA GPUs running [omlx-cuda-helper](apps/omlx-cuda-helper/README.md).

### Vision-Language Models

Run VLMs with the same continuous batching and tiered KV cache stack as text LLMs. Supports multi-image chat, base64/URL/file image inputs, and tool calling with vision context. MiMo V2.6 checkpoints with bundled sidecars also accept sampled-frame video and 24 kHz audio. Qwen3.5, Qwen3.6 and Qwen3.8 checkpoints (dense and MoE) and Muse Glimmer 1.5 checkpoints with a video processor accept native video input as base64 `video_url` / `input_video` data URIs; video needs OpenCV (`opencv-python-headless`). Glimmer samples up to 64 frames per clip and pairs them with timestamps. Send video separately from images and audio. oQ conversion of official MiMo V2.6 checkpoints preserves image and audio support. OCR models (DeepSeek-OCR, DOTS-OCR, GLM-OCR) are auto-detected with optimized prompts.

### Tiered KV Cache (Hot + Cold)

Block-based KV cache management inspired by vLLM, with prefix sharing and Copy-on-Write. The cache operates across two tiers:

- **Hot tier (RAM)**: Frequently accessed blocks stay in memory for fast access.
- **Cold tier (SSD)**: When the hot cache fills up, blocks are offloaded to SSD in safetensors format. On the next request with a matching prefix, they're restored from disk instead of recomputed from scratch - even after a server restart.

While the cache is enabled, decision models (Clef, OpenJev) also reuse the system prompt, images and state that `/v1/systemone` requests repeat with other questions, kept in memory per model up to 1 GB.

Optional [Affine4](docs/affine4.md) and [Affine8](docs/affine8.md) KV compression add signed 4-bit and 8-bit cache formats with Metal TensorOps decode attention and a portable fallback. Select either under **Model settings → Memory Saving → KV cache compression**.

<p align="center">
  <img src="docs/images/omlx_hot_cold_cache.png" alt="oMLX Hot & Cold Cache" width="720">
</p>

### Continuous Batching

Handles concurrent requests through mlx-lm's BatchGenerator. Max concurrent requests is configurable via CLI or admin panel.

### Claude Code Optimization

Runs smaller context models with Claude Code by reporting the model's real context window to auto-compact instead of scaling token counts, and SSE keep-alive prevents read timeouts during long prefill.

### Multi-Model Serving

Load LLMs, VLMs, embedding models, and rerankers within the same server. Models are managed through a combination of automatic and manual controls:

- **LRU eviction**: Least-recently-used models are evicted automatically when memory runs low.
- **Manual load/unload**: Interactive status badges in the admin panel let you load or unload models on demand.
- **Model pinning**: Pin frequently used models to keep them always loaded.
- **Per-model TTL**: Set an idle timeout per model to auto-unload after a period of inactivity.
- **Process memory enforcement**: Total memory limit (default: system RAM - 8GB) prevents system-wide OOM.

### Per-Model Settings

Configure sampling parameters, chat template kwargs, TTL, model alias, model type override, and more per model directly from the admin panel. Changes apply immediately without server restart.

- **Model alias**: set a custom API-visible name. `/v1/models` returns the alias, and requests accept both the alias and directory name.
- **Model type override**: manually set a model as LLM or VLM regardless of auto-detection.
- **External engine**: serve the models [Splash](https://github.com/incoai/splash) supports, including GGUF files, from your model directories on Splash's Metal engine in its own process. See [docs/Splash.md](docs/Splash.md) for the supported models and Splash versions.
- **Profiles**: save named bundles of per-model settings and switch between them from the admin panel. A profile can optionally be exposed as its own model: `/v1/models` then also lists `<model>:<profile>` (e.g. `qwen3-8b:thinking`), which serves on the same engine as the base model with the profile's settings overlaid per request — no extra memory, no reload. When the base model has an alias, the exposed ID is advertised as `<alias>:<profile>`; the directory-name form keeps working, just like for the base model.

<p align="center">
  <img src="docs/images/omlx_ChatTemplateKwargs.png" alt="oMLX Chat Template Kwargs" width="480">
</p>

### Built-in Chat

Chat directly with any loaded model from the admin panel. Supports conversation history, model switching, dark mode, reasoning model output, and image upload for VLM/OCR models.

Document attachments support PDF, DOCX, PPTX, TXT, and MD. Attachments are accepted by filename extension. If the client reports a MIME type oMLX does not recognize, such as `application/octet-stream`, the converter MIME type is inferred from the extension.

<p align="center">
  <img src="docs/images/ScreenShot_2026-03-14_104350_610.png" alt="oMLX Chat" width="720">
</p>


### Model Downloader

Search and download models from HuggingFace directly in the admin dashboard, in MLX, GGUF or all formats. Browse model cards, then pick the files to download: an MLX checkpoint keeps the files it needs, and a GGUF brings its vision projector.

<p align="center">
  <img src="docs/images/downloader_omlx.png" alt="oMLX Model Downloader" width="720">
</p>

### Integrations

Set up OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, Pi, Oh My Pi, Mistral Vibe, and DeepSeek Harness directly from the admin dashboard with a single click. No manual config editing required.

<p align="center">
  <img src="docs/images/omlx_integrations.png" alt="oMLX Integrations" width="720">
</p>

`omlx launch codex` and `omlx launch codex_app` give Codex a catalog of every chat model on the server, so you switch models with `/model` or the app's model picker. `--model`, the saved Codex model, or the server default picks the starting model. This needs Codex 0.148 or newer; relaunch after you add or remove models.

`omlx launch copilot` gives Copilot CLI a catalog of every chat model on the server, so you switch models with `/model`. `--model`, the saved Copilot model, or the server default picks the starting model. The catalog goes into Copilot's `providers.json` next to your other providers, and the file is kept at `0600` because it holds the server's API key. This needs Copilot CLI 1.0.83 or newer; relaunch after you add or remove models.

Install [Mistral Vibe](https://github.com/mistralai/mistral-vibe) 2.26.0 or newer with `uv tool install mistral-vibe`, then run `omlx launch vibe` to select a local model, or `omlx launch vibe --model <model-id>`. Vibe's provider, model, API-key reference and context window are configured for that process through its `VIBE_*` environment overrides. Existing `config.toml`, `VIBE_HOME`, tool permissions and cloud configuration are preserved. Pass Vibe arguments after `--`, for example `omlx launch vibe --model <model-id> -- --resume`.

### Performance Benchmark

One-click benchmarking from the admin panel. Measures prefill (PP) and text generation (TG) tokens per second, with partial prefix cache hit testing for realistic performance numbers.

<p align="center">
  <img src="docs/images/benchmark_omlx.png" alt="oMLX Benchmark Tool" width="720">
</p>

### macOS Menubar App

Native Swift / SwiftUI menubar app (not Electron). Start, stop, and monitor the server without opening a terminal. Includes [local usage history](docs/usage-analytics.md) with per-model totals and an hourly heatmap, persistent serving stats (survives restarts), auto-restart on crash, and built-in auto-update.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.51.54.png" alt="oMLX Menubar Stats" width="400">
</p>

### API Compatibility

Drop-in replacement for OpenAI and Anthropic APIs. Supports streaming usage stats (`stream_options.include_usage`), llama.cpp-style prefill progress (`return_progress`), Anthropic adaptive thinking, and vision inputs (images as base64 or URL, video as base64).

| Endpoint | Description |
|----------|-------------|
| `POST /v1/chat/completions` | Chat completions (streaming) |
| `POST /v1/completions` | Text completions (streaming) |
| `POST /v1/messages` | Anthropic Messages API |
| `POST /v1/embeddings` | Text embeddings |
| `POST /v1/rerank` | Document reranking |
| `POST /v1/systemone` | Typed decisions with decision models or chat models (TypeSafe System One) |
| `GET /v1/models` | List available models |
| `GET /v1/models/{model_id}` | Retrieve one model |
| `POST /v1/audio/transcriptions` | Speech-to-text, including speaker labels when supported |
| `POST /tokenize`, `POST /detokenize` | vLLM-compatible tokenizer API (also under `/v1`); embedding models take `prompt` only |

The admin API for settings, models, downloads, quantization, and benchmarks takes the main API key as a Bearer token and also works in headless mode. See [Admin API](docs/admin-api.md).

#### Transcription with speaker labels

Select an installed speech model that supports timed speaker attribution, such as VibeVoice-ASR or Nemotron 3.5 Transcribe. Send a multipart request with the model ID from `GET /v1/models`:

```sh
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer $OMLX_API_KEY" \
  -F "file=@meeting.wav" \
  -F "model=$MODEL_ID" \
  -F "response_format=diarized_json" \
  -F "chunking_strategy=auto"
```

The response includes text, the audio duration, and one segment per speaker turn with `speaker`, `start`, `end`, and `text`. Speaker labels are local to the recording.

Streaming is not supported, and `chunking_strategy` must be `auto` or omitted; the whole file goes to the model. Models without timed speaker labels, including Nemotron checkpoints without the CTC alignment files, return HTTP 400.

### Tool Calling & Structured Output

Supports all function calling formats available in mlx-lm, JSON schema validation, and MCP tool integration. Tool calling requires the model's chat template to support the `tools` parameter. The following model families are auto-detected:

| Model Family | Format |
|---|---|
| Llama, Qwen, DeepSeek, etc. | JSON `<tool_call>` |
| Qwen3.5 Series, Raon-1 mini | XML `<function=...>` |
| Gemma | `<start_function_call>` |
| GLM (4.7, 5) | `<arg_key>/<arg_value>` XML |
| MiniMax | Namespaced `<minimax:tool_call>` |
| Mistral | `[TOOL_CALLS]` |
| IFM K2 Horizon | XML or JSON inside `<ifm\|tool_calls>`. Requires `omlx[grammar]` |
| Kimi K2 | `<\|tool_calls_section_begin\|>` |
| Longcat | `<longcat_tool_call>` |

Models not listed above may still work if their chat template accepts `tools` and their output uses a recognized `<tool_call>` XML format. For tool-enabled streaming, assistant text is emitted incrementally while known tool-call control markup is suppressed from visible content; structured tool calls are emitted after parsing the completed turn.

When tools are combined with `response_format` or `structured_outputs`, models with declared tool-call markers can make tool calls before returning the final text answer in the requested format; `tool_choice="none"` disables them. Tool arguments retain the existing parser validation. JSON format instructions stay in the leading system message across tool turns, so clients do not need to repeat the schema in their prompt. Requests without tools, models without declared markers, and Inkling 2 and Harmony models, which write tool calls as separate messages, keep their existing prompt and grammar.

A bare JSON, EBNF, or regex grammar constrains the answer from the first generated token, so `thinking_budget` is ignored. Configure a compatible `reasoning_parser` to combine constrained output with a separate, budgeted reasoning phase. Qwen4 (`qwen4_moe`) automatically uses its native `qwen4` structural tag when no parser is configured. It closes the reasoning block already opened by the chat encoder, including empty reasoning, and constrains the answer immediately after `</think>` without requiring padding newlines. `enable_thinking=false` or `reasoning_effort="off"` constrains the answer directly because the encoder prefills the closed block. Explicit parser selections take precedence.

## Models

Point `--model-dir` at a directory containing MLX-format model subdirectories. Two-level organization folders (e.g., `mlx-community/model-name/`) are also supported. GGUF files in these folders are listed one model per file and run on an [external engine](docs/Splash.md#gguf-models).

```
~/models/
├── Step-3.5-Flash-8bit/
├── Qwen3-Coder-Next-8bit/
├── gpt-oss-120b-MXFP4-Q8/
├── Qwen3.5-122B-A10B-4bit/
└── bge-m3/
```

Models are auto-detected by type. You can also download models directly from the admin dashboard.

| Type | Models |
|------|--------|
| LLM | Any model supported by [mlx-lm](https://github.com/ml-explore/mlx-lm) |
| VLM | Qwen3.5 Series, GLM-4V, Pixtral, and other [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) models |
| OCR | DeepSeek-OCR, DOTS-OCR, GLM-OCR |
| Embedding | BERT, BGE-M3, ModernBERT, EmbeddingGemma 2, Jina Embeddings v5 omni |
| Reranker | ModernBERT, XLM-RoBERTa |
| Decision | Clef, Clef-Flash, OpenJev, Decision 3.0 (d3, d3-flash, d3-mini, d3-nano, d3-lite, d3-edge) |

## CLI Configuration

```bash
# Managed background server (macOS app or Homebrew install)
omlx start
omlx stop
omlx restart

# Start with default settings (memory guard tier = balanced, manage via admin UI)
omlx serve --model-dir ~/models

# Choose a memory guard tier at startup
omlx serve --model-dir ~/models --memory-guard safe

# Set a custom memory guard ceiling in GB
omlx serve --model-dir ~/models --memory-guard-gb 48

# Enable SSD cache for KV blocks
omlx serve --model-dir ~/models --paged-ssd-cache-dir ~/.omlx/cache

# Set in-memory hot cache size
omlx serve --model-dir ~/models --hot-cache-max-size 20%

# Adjust max concurrent requests (default: 8)
omlx serve --model-dir ~/models --max-concurrent-requests 16

# With MCP tools
omlx serve --model-dir ~/models --mcp-config mcp.json

# HuggingFace mirror endpoint (for restricted regions)
omlx serve --model-dir ~/models --hf-endpoint https://hf-mirror.com

# API key authentication
omlx serve --model-dir ~/models --api-key your-secret-key
# Localhost-only: skip verification via admin panel global settings

# Network access requires authentication
omlx serve --model-dir ~/models --host 0.0.0.0 --api-key your-secret-key

# Serve the API and dashboard over HTTPS on the configured host
omlx serve --model-dir ~/models \
  --host 0.0.0.0 --api-key your-secret-key \
  --tls-port 8443 \
  --tls-cert ~/certs/chain.pem \
  --tls-key ~/certs/key.pem

# Inference and admin APIs only, without the web UI (not saved to settings)
omlx serve --model-dir ~/models --headless
```

With TLS enabled, `--host` and `--tls-port` (default `8443`) serve HTTPS, and plain HTTP on `--port` moves to `127.0.0.1` for the macOS app and other local tools. `chain.pem` starts with the server certificate, then any intermediates. The certificate must list every DNS name or IP that remote clients use, and those clients need its CA in their trust store. TLS cannot be combined with distributed inference yet.

The default SSD cache limit, `auto`, uses 50% of the sum of free disk space and existing SSD cache files, including GDN sidecars. The budget is refreshed during use and does not shrink simply because the cache grows or the server restarts. Other disk usage can change the budget. Set `--paged-ssd-cache-max-size 20GB` for a fixed limit.


Most settings can also be configured from the web admin panel at `/admin`. Settings are persisted to `~/.omlx/settings.json`, and CLI flags take precedence.
Set the main API key before changing the server host to a LAN address or `0.0.0.0`, or save both settings together. oMLX refuses to start on any non-loopback address without a main API key. "Disable all authentication" (`skip_api_key_verification`) turns off both inference and admin authentication, so it stays restricted to loopback-only binds.

For keyless inference on a network bind, turn on "Allow inference without API key" in the web admin settings or the Security screen of the macOS app. It sets `auth.allow_unauthenticated_inference`, defaults to `false`, and applies without a restart. This allows anyone who can reach the server to use inference (including stored Responses and audio), MCP tools, and web search. Management endpoints still require the main API key or an admin login.

<details>
<summary>Architecture</summary>

```
FastAPI Server (OpenAI / Anthropic API)
    │
    ├── EnginePool (multi-model, LRU eviction, TTL, manual load/unload)
    │   ├── BatchedEngine (LLMs, continuous batching)
    │   ├── VLMEngine (vision-language models)
    │   ├── EmbeddingEngine
    │   ├── RerankerEngine
    │   └── DecisionEngine
    │
    ├── ProcessMemoryEnforcer (total memory limit, TTL checks)
    │
    ├── Scheduler (FCFS, configurable concurrency)
    │   └── mlx-lm BatchGenerator
    │
    └── Cache Stack
        ├── PagedCacheManager (GPU, block-based, CoW, prefix sharing)
        ├── Hot Cache (in-memory tier, write-back)
        └── PagedSSDCacheManager (SSD cold tier, safetensors format)
```

</details>

## Development

### Build commands

| Command | What it does |
|---|---|
| `make install` | Editable install of the server and the web UI, then the native custom kernels |
| `make install-no-kernels` | The same without the kernels, for machines without full Xcode |
| `make mcp` | Add MCP (Model Context Protocol) support |
| `make dev` | Same as `make install`, with dev tools (`make dev-no-kernels` skips the kernels) |
| `make kernels` | Delete any built native custom kernels, compile them again in place, and check that each one loads |
| `make web` | Rebuild the web UI CSS and normalize the translation files |
| `make app` | Stage a runnable `oMLX.app` with freshly compiled native custom kernels |

The native custom kernels need full Xcode with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`).

### CLI Server

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make dev
pytest
```

### Web UI

The web admin UI lives in `apps/omlx-web/` and ships in the same package, so `make dev` installs it too. After editing its templates, JavaScript, or translations, run `make web` to rebuild the CSS and normalize the translation files.

### macOS App

The native SwiftUI app lives at `apps/omlx-mac/`. Requires Xcode 26.5+ and Python 3.11+. venvstacks is declared as a dev dependency so `make dev` (or `uv sync --dev`) brings the pinned version in. The build script also falls back to `uvx venvstacks` or `pipx run venvstacks` if you prefer a host-global tool runner.

```bash
# Stage a runnable oMLX.app (xcodebuild + venvstacks Python layers + native kernels + ad-hoc sign)
make app

# Result lands at apps/omlx-mac/build/Stage/oMLX.app
open apps/omlx-mac/build/Stage/oMLX.app

# Force a fresh venvstacks rebuild (otherwise it's cached by fingerprint)
apps/omlx-mac/Scripts/build.sh release --rebuild-donor
```

First cold build takes 10–20 minutes (venvstacks Python layer assembly). Subsequent builds reuse the cached `packaging/_export/` and finish in about 4 minutes. See [packaging/README.md](packaging/README.md) for the layer configuration and [apps/omlx-mac/](apps/omlx-mac/) for the Swift sources.

## Contributing

Contributions are welcome! See [Contributing Guide](docs/CONTRIBUTING.md) for details.

- Bug fixes and improvements
- Performance optimizations
- Documentation improvements

## License

[Apache 2.0](LICENSE)

## Acknowledgments

- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple
- [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) - Vision-language model inference on Apple Silicon
- [vllm-mlx](https://github.com/waybarrios/vllm-mlx) - oMLX started from vllm-mlx v0.1.0 and evolved significantly with multi-model serving, tiered KV caching, VLM with full paged cache support, an admin panel, and a macOS menu bar app
- [venvstacks](https://venvstacks.lmstudio.ai) - Portable Python environment layering for the macOS app bundle
- [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings) - Embedding model support for Apple Silicon
- [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) - Block diffusion speculative decoding on Apple Silicon
- [MTPLX](https://github.com/youssofal/mtplx) - Lightning MTP's verify-shape Metal kernels are powered by MTPLX by Youssof Altoukhi, which also inspired the depth-k pipeline
- [mlx-serve](https://github.com/ddalcu/mlx-serve) - Qwen GDN and QSA kernels (one via its mlxfast-challenge port) and the Linux helper's expert kernels and MLX CUDA patches are adapted from its MIT-licensed code
- [TensorFold](https://github.com/ashhart/TensorFold) - The Linux helper's sparse-attention and Gated DeltaNet CUDA kernels for MiniMax M3, GLM-5.3 and Qwen3.8 Flash-Next are adapted from its Apache-2.0 kernels
- [QTIP](https://arxiv.org/abs/2406.11235) - oQh builds on QTIP's trellis quantization for LLMs by Albert Tseng, Qingyao Sun, David Hou and Christopher De Sa
- [FITQ](https://github.com/Morrowmake/fitq) - oQh uses FITQ's trellis code types (spec by Morrowmake, CC BY 4.0), and its tile search rules and rounding are adapted from the FITQ converter (Apache-2.0) and rewritten for Metal
- [@robrrrrt](https://github.com/robrrrrt) - The shared oQh v2 expert offloader adapts the layout checks, slot cache and memory estimate from [Flint expert offload in #6404](https://github.com/jundot/omlx/pull/6404).
- [suntp/vllm-metal](https://github.com/suntp/vllm-metal) - Qwen4's packed QSA verify scoring and radix block selection kernels for batches beyond the Metal selector limit are adapted from suntp's Qwen4 work
- [Splash](https://github.com/incoai/splash) - The verify-shape linear and attention kernels and GGUF tokenizer loading are adapted from its Apache-2.0 code, and it can serve models as an external engine
- [SiliconScope](https://github.com/kennss/SiliconScope) - The menu bar statistics take their design and rendering approach from SiliconScope by Kennt Kim, which also inspired the energy-efficient re-render gating
- [m5gpu](https://github.com/beamivalice/m5gpu) - The GPU power limit writes the AGX GPU power target that m5gpu by beamivalice documented (`SetMaxGPUAbsolutePower` with `AbsoluteTarget`, and `-1000` to remove it)
- [ming-tts-serve](https://github.com/sbusso/ming-tts-serve) - Ming-3.0-tts's pipelined decode loop follows Stéphane Busso's ming-tts-serve, and its fused DiT kernels are adapted from ming-tts-serve's MIT-licensed `ming_fused.zig`
- [Wikipedia](https://www.wikipedia.org) - Parts of the built-in oQ and oQe calibration text are truncated excerpts of Wikipedia articles, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
