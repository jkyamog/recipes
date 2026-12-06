# Qwen4-35B-A3B EXLR8 k4 on 1× DGX Spark (GB10)

![Recipe Card](docs/card.png)

Native single-Spark CUDA inference for **Qwen4-35B-A3B** (35B-A3B hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 256 routed + 1 shared expert, 40.96 GB host-resident PLE n-gram table, BF16 vision tower, native MTP drafter, and native 1M context) in calibrated **EXLR8 `k4`** (`mul1` codebook) on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** with [Tessera](https://github.com/kindlingai/tessera) `>=0.6.0`. On Tessera `v0.6.0` (`3b4767216`), the shipped `k4` + native `mtp = 3` + `2M` (`2× 1M`) pooled FP8 KV (8 slots) configuration sizes at `53.46 GB` (`49.79 GiB`), leaving `66.79 GiB` of unified RAM headroom for Linux and keeping the `38.15 GiB` PLE table hot in page cache.

## Results

Sized `2026-12-05` with `tesserax v0.6.0` (`3b4767216`) and benchmarked `2026-12-04` on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`, local NVMe) using `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@d2044afc`:

- **Memory (`tesserax v0.6.0 size` for shipped `mtp = 3` + 1M ctx / 2M FP8 KV / 8 slots):** **`53.46 GB` (`49.79 GiB`)** (`21.60 GiB` weights, `26.70 GiB` KV, `0.54 GiB` scratch, `0.95 GiB` load copy; `fits=true`, `+66.79 GiB` headroom). Non-MTP `a6ac4b76f` size was `48.15 GB` (`44.84 GiB`, `+72.98 GiB` headroom); historical `v0.5.7` size was `46.54 GB` (`43.34 GiB`) non-MTP and `51.65 GB` (`48.10 GiB`) with `--mtp 2`.
- **Non-MTP SparkDash (`k4-mxfp8-2m-fp8`, Tessera `main` `a6ac4b76f`, 21 scoped `[lower].shape` entries, single-run SparkDash `--decode-temperature 0.0`, `thinking=true`, `400 max_tokens`):** **`71.9 tok/s`** code, **`71.6 tok/s`** prose, **`71.8 tok/s`** structured, **`71.5 tok/s`** JSON, **`65.7 tok/s`** 32K-ctx structured decode, **`189.7 tok/s`** at `C=4`, **`311.5 tok/s`** at `C=8`, and **`4,653 / 3,962 / 3,848 tok/s`** prefill at `2K / 8K / 32K`. Compared to the un-tuned `a6ac4b76f` baseline (`71.08` mean), shipped Arm D observed `+0.86%` C=1 mean (`71.69` vs `71.08`, no repeat noise estimate), `+0.03%` C=4, and `-0.62%` C=8.
- **Historical non-MTP baseline (`v0.5.6` `3d177e76`, `65,536` ctx, `8` slots, greedy `temperature=0`):** `58.5 tok/s` code, `56.5 tok/s` prose, `2,298 / 2,280 tok/s` 2K/4K prefill, `162.0 tok/s` `C=4`, `236.5 tok/s` `C=8` (`v0.5.7` `#1898` reached `60.1` code / `58.0` prose and `2,580 tok/s` 2K prefill).
- **Historical optional native `--mtp 2` (`v0.5.7` / `373ffd5a`, PR `#1892`):** **`81.2–85.5 tok/s`** code, **`71.7–72.5 tok/s`** prose, **`201.2 tok/s`** at `C=4`.
- **Quality & verification:** Historical paired full-vocab BF16 KL (`64` rows, `102,291` pos): `k4` default **`mw-KL 0.0378`** (`95.51%` top-1, WikiText-2 KL `0.0430`, PPL `7.181`, `+0.10%`); `k4` + FP8 KV + MXFP8 dense (`BF16` head): `mw-KL 0.0603`, PPL `7.217` (`+0.60%`); full Spark Blackwell stack (`+ INT4 head`): **`mw-KL 0.0643`** (`93.96%` top-1, WikiText-2 KL `0.0764`, PPL `7.318`, `+2.01%`). `350/350` `SHA256SUMS` and `40/40` layers `xxh64` verified; historical `v0.5.7` greedy parity (`17*23=391`), `reasoning_effort`, tool calling, multimodal vision (`3D M-RoPE` + ViT), and `--reuse-prefix` verified.
- **Model sampling defaults (`sampling_defaults = "model"`, `tesserax >=0.6.0`):** `recipe.toml` sets `temperature=0.7, top_p=0.95, top_k=20, min_p=0.05` in `[config."generation_config.json"]` and enables `sampling_defaults = "model"` ([kindlingai/tessera#1968](https://github.com/kindlingai/tessera/pull/1968)), so requests that omit sampling parameters inherit these defaults automatically (`min_p=0.05` selected from the GB10 MTP-3 sampling sweep; RTX 5090 2048-tok sweep also passed `24/24`, `0/24` loop at `min_p=0.0` and `0.15`).

| Config | Engine build | Code (tok/s) | Prose (tok/s) | Structured (tok/s) | Prefill 2K / 8K / 32K (tok/s) | C=4 / C=8 agg (tok/s) | `tesserax size` (2M KV) |
|---|---|---:|---:|---:|---:|---:|---:|
| `k4-mxfp8-mtp3-2m-fp8` (default, shipped `mtp = 3`) | `v0.6.0` (`3b4767216`) | – | – | – | – | – | 53.46 GB (49.79 GiB, `v0.6.0` MTP-3) |
| `k4-mxfp8-2m-fp8` (non-MTP) | `a6ac4b76f` | **71.9** | 71.6 | 71.8 | 4,653 / 3,962 / 3,848 | 189.7 / 311.5 | 48.15 GB (44.84 GiB, `a6ac4b76f`) |
| `k4-mxfp8-2m-fp8` (historical) | `v0.5.6` (`3d177e76`) | 58.5 | 56.5 | – | 2,298 / – / – | 162.0 / 236.5 | 46.54 GB (43.34 GiB, `v0.5.7` size) |
| `k4-mxfp8-mtp2-2m-fp8` (historical, `--mtp 2`) | `v0.5.7` (`373ffd5a`) | **85.5** | 72.5 | – | – | 201.2 / – | 51.65 GB (48.10 GiB) |

## Quickstart

1. Install **Tessera** `v0.6.0` or later:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/download/v0.6.0/install.sh | TESSERA_VERSION=0.6.0 sh
export PATH="$HOME/.local/bin:$PATH"
```

2. Start directly from `kindlingai/recipes` (Tessera selects the 128 GB CUDA `k4` tier automatically and downloads only the `k4` expert shards, shared BF16 `dense/`, and `ple/`, ~65.5 GB total):

```bash
tesserax --recipe kindling:qwen4-35b-a3b serve --host 0.0.0.0 --port 8100
```

Or fetch the recipe folder locally first:

```bash
npx @kindlingai/recipe qwen4-35b-a3b-exlr8-tessera-1x-spark && cd qwen4-35b-a3b-exlr8-tessera-1x-spark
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

To download weights manually (`k4` only, skipping `k2` and `k3`) and run `tesserax serve` directly — note that `--model` bypasses `recipe.toml`, so `--sampling-defaults model` reads the pinned weights' `generation_config.json` (`temperature=1.0`, no `min_p`) rather than the recipe's `temperature=0.7` and `min_p=0.05` (and omits the 21 `[lower].shape` overrides); use `--recipe .` (above) for the tested recipe defaults:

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
  --max-model-len 1048576 \
  --kv-cache-tokens 2097152 \
  --slots 8 \
  --max-batch-rows 1024 \
  --reuse-prefix \
  --mtp 3 \
  --sampling-defaults model
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory, `sm_121a`)**
- **~70 GB** free local NVMe for `k4` + `dense/` + `ple/` (`85.67 GB` if downloading all three `k2`/`k3`/`k4` widths)
- **Tessera** `>=0.6.0` (`3b47672168c029fac568198ac51276168b71b600` or later; required for all 21 `,chip=sm_121` `[lower].shape` keys, `sampling_defaults = "model"`, and Qwen4 kernel optimizations)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | Selects 4 bpw `mul1` routed experts (`16.11 GB`) with BF16 dense, shared expert, vision, and MTP |
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears for Blackwell (`sm_120+` / `sm_121a`) |
| `--head-dtype` | `int4_g32` | Group-32 INT4 `lm_head` (`0.29 GB` vs `1.02 GB` BF16) |
| `--dtype` | `:operand=bf16` | BF16 Tensor Core compute (`[lower] compute = "bf16"` in `recipe.toml`, default `f32` activations) |
| `[lower].shape` | 21 `,chip=sm_121` entries | GB10 (`sm_121`) launch-knob overrides (`rows=1..1` decode, `rows=17..1024` prefill; scoped so non-GB10 GPUs ignore them) |
| `--kv-dtype` | `fp8` | FP8 KV cache across the 10 full-attention layers (`26.70 GiB` with `mtp = 3` for 2M pooled tokens on `v0.6.0`) |
| `--max-model-len` | `1048576` | Full native 1M context window |
| `--kv-cache-tokens` | `2097152` | `2× 1M` pooled FP8 KV capacity (`49.79 GiB` need with `mtp = 3`, `+66.79 GiB` headroom on 128 GB GB10) |
| `--slots` | `8` | Up to 8 concurrent continuous-batched requests |
| `--max-batch-rows` | `1024` | Prefill chunk size tuned for GB10 throughput |
| `--mtp` | `3` | Native multi-token prediction speculative decoding (depth 3, enabled by default) |
| `--sampling-defaults` | `model` | Applies `T=0.7, top_p=0.95, top_k=20, min_p=0.05` from `[config."generation_config.json"]` when requests omit sampling params |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots (honored by both non-MTP and batched MTP paths) |

## Running without MTP

Native `mtp = 3` is enabled by default in `recipe.toml` (and the batched MTP path honors `--reuse-prefix`). To run without MTP (saving ~`5.3 GB` of drafter/KV memory), fetch a local copy of the recipe, remove the `mtp = 3` line from `recipe.toml`, and launch with `tesserax --recipe . serve --host 0.0.0.0 --port 8100`.

## Other sizes

- **16 GB RTX GPU (`k2`):** [1× RTX 4080 (16 GB) EXLR8 `k2`](../../../rtx-4080/1x/exlr8-tessera/README.md) (`15.91 GB` / `14.82 GiB`, 128K FP8 KV)
- **24 GB RTX GPU (`k3` / `bit250` / `k2`):** [1× RTX 3090 (24 GB) EXLR8 `k3`](../../../rtx-3090/1x/exlr8-tessera/README.md) (`256K` FP8 KV, `126.3 tok/s` / `202.9 tok/s` `C=4`, `199.6 tok/s` with `bit250` + `--mtp 2`)
- **32 GB RTX GPU (`k4`):** [1× RTX 5090 (32 GB) EXLR8 `k4`](../../../rtx-5090/1x/exlr8-tessera/README.md) (`27.79 GB` / `25.88 GiB` sized at 512K FP8 KV on `v0.6.0`; `242.4–247.5 tok/s` C=1 live on `v0.6.0`, `202.3` C=1 / `610.9` C=4 SparkDash on `a6ac4b76f`)
- **Unquantized BF16 on DGX Spark:** [1× DGX Spark BF16 Tessera recipe](../bf16-tessera/README.md)
- **Apple Silicon Metal (`k2` / `k3` / `k4`):** [24 GB Mac mini M4 (`k2`)](../../../mac-mini-m4/1x/exlr8-tessera/README.md), [32–48 GB Mac mini M4 Pro (`k3`)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md), [64–128 GB Mac Studio (`k4`)](../../../mac-studio/1x/exlr8-tessera/README.md)

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues) with `qwen4-35b-a3b-exlr8-tessera-1x-spark` in the title.

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `>=0.6.0` (`3b47672168c029fac568198ac51276168b71b600`; required for the 21 `,chip=sm_121` `[lower].shape` keys, `sampling_defaults = "model"`, and Qwen4 kernel optimizations). Non-MTP SparkDash table measured on `a6ac4b76faa3245d5e2f4517a012f597a8a529ea`; historical MTP-2 config measured on `v0.5.7` (`373ffd5a` / `21fe40bd`, PR [#1892](https://github.com/kindlingai/tessera/pull/1892)).
- Weights: [kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) (`d2044afcbeef86845bff3f71db37b92fb93feeb2`, `set_id` `b0442db094a699806c60dd3f31a8be8df890b3689b0db8b105d330b3cfdcbd4d`; upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
