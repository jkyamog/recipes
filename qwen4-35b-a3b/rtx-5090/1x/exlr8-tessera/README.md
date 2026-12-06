# Qwen4-35B-A3B EXLR8 k4 on 1× RTX 5090 (32 GB)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, and native MTP drafter) in calibrated **EXLR8 `k4`** (`mul1` codebook) sized for **1× NVIDIA RTX 5090 (32 GB, Blackwell `sm_120`)** with [Tessera](https://github.com/kindlingai/tessera) `>=0.6.0`. On Tessera `v0.6.0` (`3b4767216`), full 4 bpw `k4` routed experts, Blackwell MXFP8 dense linears, INT4 `lm_head`, vision tower, and a `512K` pooled FP8 KV cache across 4 slots require `27.79 GB` (`25.88 GiB`) of discrete VRAM (`+5.48 GiB` below `31.36 GiB` total VRAM on an empty 32 GB card) while the 40.96 GB PLE table streams from host RAM or local NVMe.

## Results

Verified `2026-12-05` with `tesserax v0.6.0` (`3b4767216`) and SparkDash-benchmarked `2026-12-04` (`a6ac4b76f`) on 1× NVIDIA GeForce RTX 5090 (32 GB, `sm_120`) using `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@d2044afc`:

- **Live `v0.6.0` verification (`3b4767216`, `--kv-cache-tokens 131072` on shared host, `1` dec / `2` pf lowering fallbacks):** Ready in `40.1 s` (`23.07 GB` model resident), **`247.5 tok/s`** greedy parity (`17*23=391` PASS, `152 ms` first token), **`243.4 tok/s`** omitted-sampling-params haiku (`sampling_defaults = "model"` applying `T=0.7, top_p=0.95, top_k=20, min_p=0.05`, `finish=stop`), **`242.4 tok/s`** 400-tok code probe, and `2,137`-tok prompt first token in `306 ms` (`218.7 tok/s` decode).
- **Full SparkDash matrix (`a6ac4b76f`, measured at `128K` KV on a shared host, `--decode-temperature 0.0`, `thinking=true`, `400 max_tokens`):** **`202.3 tok/s`** code, **`201.0 tok/s`** prose, **`202.3 tok/s`** structured, **`203.6 tok/s`** JSON, **`180.3 tok/s`** 32K-ctx structured decode (`C=1`), **`322.1 tok/s`** 32K-ctx (`C=2`), **`374.9 tok/s`** at `C=2`, **`610.9 tok/s`** at `C=4`, and **`19,826 / 15,431 / 14,785 tok/s`** prefill at `2K / 8K / 32K`. Note: the shipped `512K` KV launch was sized via `tesserax size` rather than live-measured because resident host GPU services left `23.77 GiB` free VRAM.
- **Sizing (`tesserax v0.6.0 size` for shipped `256K` ctx / `512K` pooled FP8 KV / `4` slots):** **`27.79 GB` (`25.88 GiB`)** discrete VRAM (`19.10 GiB` weights, `6.25 GiB` KV, `0.53 GiB` scratch; `+5.48 GiB` below `31.36 GiB` total VRAM on an empty 32 GB card). Optional `--mtp 2` or `--mtp 3` at `256K` KV / `4` slots sizes at **`27.61 GB` (`25.71 GiB`)** (`+5.65 GiB` empty-card delta; `512K` KV + MTP-2 sizes at `31.12 GB` / `28.98 GiB`, too tight for CUDA context margin).
- **Quality & verification:** Historical paired full-vocab BF16 KL: `k4` default `mw-KL 0.0378` (`95.51%` top-1, WikiText-2 PPL `7.181`, `+0.10%`); full Blackwell stack (`k4` + FP8 KV + MXFP8 dense + INT4 `lm_head`): `mw-KL 0.0643` (`93.96%` top-1, WikiText-2 KL `0.0764`, PPL `7.318`, `+2.01%`; keeping BF16 `lm_head` yields `mw-KL 0.0603`, PPL `7.217`, `+0.60%`). `350/350` `SHA256SUMS` and `40/40` layers `xxh64` verified.
- **Model sampling defaults (`sampling_defaults = "model"`, `tesserax >=0.6.0`):** `recipe.toml` sets `temperature=0.7, top_p=0.95, top_k=20, min_p=0.05` in `[config."generation_config.json"]` and enables `sampling_defaults = "model"` ([kindlingai/tessera#1968](https://github.com/kindlingai/tessera/pull/1968)), verified live on `v0.6.0` with omitted sampling parameters (`2048`-tok sweep on `a6ac4b76f` passed `24/24`, `0/24` loop at `min_p=0.0` and `0.15`; GB10 MTP-3 sampling sweep selected `min_p=0.05`).

| Config | Engine build | Bench KV scope | Code / Prose / Structured (tok/s) | Prefill 2K / 8K / 32K (tok/s) | C=2 / C=4 agg (tok/s) | `tesserax size` |
|---|---|---|---:|---:|---:|---:|
| `k4-mxfp8-512k-fp8` (default) | `v0.6.0` (`3b4767216`) / `a6ac4b76f` SparkDash | 128K KV (live) | **202.3** / 201.0 / 202.3 (`242.4–247.5` `v0.6.0` C=1) | 19,826 / 15,431 / 14,785 | 374.9 / 610.9 | 27.79 GB (25.88 GiB, `v0.6.0` 512K KV) |
| `k4-mxfp8-mtp2-262k-fp8` (optional `--mtp 2` / `--mtp 3`) | `v0.6.0` (`3b4767216`) | – (sized only) | – | – | – | 27.61 GB (25.71 GiB, `v0.6.0` 256K KV) |

## Quickstart

1. Install **Tessera** `v0.6.0` or later:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/download/v0.6.0/install.sh | TESSERA_VERSION=0.6.0 sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start directly from `kindlingai/recipes` (Tessera selects the 32 GB CUDA `k4` tier automatically and downloads only the `k4` expert shards, shared `dense/`, and `ple/`, ~65.5 GB on disk):

```bash
tesserax --recipe kindling:qwen4-35b-a3b serve --host 0.0.0.0 --port 8100
```

Or fetch the recipe folder locally first:

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-rtx5090 && cd qwen4-35b-a3b-exlr8-tessera-1x-rtx5090
tesserax --recipe . serve --host 0.0.0.0 --port 8100
```

3. Send a test chat completion (omitted sampling parameters automatically inherit `temperature=0.7, top_p=0.95, top_k=20, min_p=0.05` via `sampling_defaults = "model"`):

```bash
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about local inference."}],
  "max_tokens": 512
}'
```

To download only `k4` manually and launch directly — note that `--model` bypasses `recipe.toml`, so `--sampling-defaults model` reads the pinned weights' `generation_config.json` (`temperature=1.0`, no `min_p`) rather than the recipe's `temperature=0.7` and `min_p=0.05`; use `--recipe .` (above) for the tested recipe defaults:

```bash
hf download kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 \
  --revision d2044afcbeef86845bff3f71db37b92fb93feeb2 \
  --exclude "experts/*.k2.safetensors" \
  --exclude "experts/*.k3.safetensors" \
  --local-dir ./Qwen4-35B-A3B-exlr8-k2-k3-k4

tesserax --model ./Qwen4-35B-A3B-exlr8-k2-k3-k4 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name qwen4-35b-a3b \
  --manifest k4 \
  --weight-dtype mxfp8 \
  --head-dtype int4_g32 \
  --dtype :operand=bf16 \
  --kv-dtype fp8 \
  --max-model-len 262144 \
  --kv-cache-tokens 524288 \
  --slots 4 \
  --max-batch-rows 1024 \
  --reuse-prefix \
  --sampling-defaults model
```

## What you need

- **1× NVIDIA RTX 5090 (32 GB, Blackwell `sm_120`)** — dedicated card (`>=25.88 GiB` free VRAM) for full `512K` KV; reduce `--kv-cache-tokens` (e.g., `131072`) on a shared host
- **64 GB+ host RAM** recommended (or fast PCIe 4.0/5.0 NVMe) so the 40.96 GB (`38.15 GiB`) host-resident PLE table stays warm in OS page cache
- **~70 GB** free local NVMe for `k4` + `dense/` + `ple/`
- **Tessera** `>=0.6.0` (`3b47672168c029fac568198ac51276168b71b600` or later; required for `sampling_defaults = "model"` and Qwen4 kernel improvements)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4 bpw `mul1` routed experts (`16.11 GB`) with BF16 dense, shared expert, vision, and MTP |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120`) |
| `--head-dtype` | `int4_g32` | Group-32 INT4 `lm_head` (`0.29 GB` vs `1.02 GB` BF16) |
| `--dtype` | `:operand=bf16` | BF16 Tensor Core compute (`[lower] compute = "bf16"` in `recipe.toml`, default `f32` activations) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`6.25 GiB` for 512K tokens on `v0.6.0`) |
| `--max-model-len` | `262144` | 256K max context per request |
| `--kv-cache-tokens` | `524288` | 512K pooled FP8 KV across 4 slots (`27.79 GB` / `25.88 GiB` discrete VRAM need on `v0.6.0`) |
| `--slots` | `4` | Up to 4 concurrent continuous-batched requests |
| `--max-batch-rows` | `1024` | Prefill chunk size |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers |
| `--sampling-defaults` | `model` | Applies `T=0.7, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |

## Optional MTP-2 / MTP-3 speculative decoding

To enable native MTP on 32 GB RTX 5090 (`tesserax v0.6.0` sizing: `27.61 GB` / `25.71 GiB` VRAM at `256K` KV for both `--mtp 2` and `--mtp 3`, `+5.65 GiB` empty-card margin; the batched MTP path honors `--reuse-prefix`):

```bash
tesserax --recipe . serve --host 0.0.0.0 --port 8100 \
  --kv-cache-tokens 262144 --mtp 3 --spec-adaptive
```

Keep default `f32` activations (do not pin `[lower.pins] activations = "bf16"`): on `a6ac4b76f` (`sm_120`, 128K KV), the multi-change Arm B config (`activations="bf16"`, `head_dtype="mxfp8"`, 47 `[lower].shape` entries) logged `142 dec / 121 pf` lowering fallback sites (vs `82 dec / 4 pf` on Arm A) and ran `-10.5%` C=1 mean and `-29.9%` to `-36.8%` prefill slower.

## Other sizes

- **16 GB RTX GPU (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`15.91 GB` / `14.82 GiB`, 128K FP8 KV)
- **24 GB RTX GPU (`k3` / `bit250` / `k2`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV, `126.3 tok/s` / `202.9 tok/s` `C=4`, `199.6 tok/s` with `bit250` + `--mtp 2`)
- **96 GB RTX PRO 6000 (BF16):** [1× RTX PRO 6000 BF16 Tessera recipe](../../../rtx-pro-6000/1x/bf16-tessera/README.md)
- **128 GB DGX Spark (`k4`):** [1× DGX Spark EXLR8 `k4`](../../../dgx-spark/1x/exlr8-tessera/README.md) (`2M` FP8 KV, 8 slots, `mtp = 3`, `53.46 GB` `v0.6.0` size)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-rtx5090` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.0` (`3b47672168c029fac568198ac51276168b71b600`; verified live at 128K KV and sized at 512K KV and 256K+MTP on `v0.6.0`). Full SparkDash matrix measured on `a6ac4b76faa3245d5e2f4517a012f597a8a529ea`.
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`d2044afcbeef86845bff3f71db37b92fb93feeb2`, `set_id` `b0442db094a699806c60dd3f31a8be8df890b3689b0db8b105d330b3cfdcbd4d`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
