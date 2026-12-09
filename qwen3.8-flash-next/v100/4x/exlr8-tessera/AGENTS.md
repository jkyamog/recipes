# Agent Notes
- Native Tessera (`tesserax`) CUDA recipe for 4× V100-SXM2-32GB (`sm_70`), TP=4 over NVLink P2P (one rank per GPU, `--rank 0..3 --peers 127.0.0.1:9200..9203`); requires `kindlingai/tessera` `>=0.6.7` (unreleased at recipe publication; measured 2026-12-09 with the `de464eb3` build). The sm_70 attention/linear kernels are the release gate.
- The host must have NVRTC on the library path (CUDA toolkit); without it the engine falls back to host all-reduce (`0.40 GB/s`) and refuses to load (`no NVRTC` on sm_70 kernel JIT).
- The measured config is `manifest = "bit300"`, `kv_dtype = "fp8"`, `max_model_len = 262144`, `slots = 2`, `draft = "auto"` + `spec_adaptive = true`; keep those together with the Results numbers.
- Counting (integers 1 to 512) is a DFlash2 soft spot at TP=4 (`45.9 tok/s` vs `139.2` code / `99.5` prose); do not quote the counting number as the recipe's headline decode.
- `tessera.bytes` (`25176856580`, `25.18 GB` / `23.42 GiB`) is per-rank `weights + kv + scratch` from `tesserax size` on a V100-SXM2-32GB for `bit300` `256K` / `2` slots. Keep `recipe.toml`, `.env.example`, and `kindling.json` synchronized.
- The QSA layers stay whole at TP=4 (expected; logged at boot, not an error).
