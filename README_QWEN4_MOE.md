# Qwen4-MoE W4A8 + Smooth on Apple M5 Pro

Run single-request text generation on the M5 Pro CPU with vLLM 0.24.0+cpu, vLLM-plugin-FL, FlagGems and FlagTree-CPU. This release bundles the native Python environment, Arm kernels and OpenMP runtime. The tested machine was a Mac17,9 with 64 GiB of unified memory running macOS 27.0. Install Apple Command Line Tools for first-run Triton compilation. Allow time for weight preparation and JIT compilation on first launch.

## 1. Install the native release

In the same terminal, check the host and download the versioned archive. The archive extracts directly into the new runtime directory. Pick a fresh directory for each version.

```bash
uname -m
sysctl -n hw.model
xcrun --find clang
```

Expected host values are `arm64` and `Mac17,9`. If clang is missing, run `xcode-select --install` and complete the installation first.

```bash
export TAG=qwen4-moe-w4a8-m5pro-rc1
export ASSET="flagos-${TAG}.tar.gz"
export BASE="https://github.com/kevinzs2048/flagos-macos-runtime/releases/download/$TAG"
export RT="$HOME/Library/FlagOS/$TAG"
mkdir -p "$HOME/Downloads/$TAG" "$HOME/Library/FlagOS"
(
  set -eu
  cd "$HOME/Downloads/$TAG"
  curl -fL --retry 3 -O "$BASE/$ASSET"
  curl -fL --retry 3 -O "$BASE/$ASSET.sha256"
  shasum -a 256 -c "$ASSET.sha256"
  mkdir "$RT"
  tar -xzf "$ASSET" -C "$RT"
)
```

## 2. Point the runtime at the checkpoint

Obtain the matching **W4A8 + Smooth export** from your model distributor. The example below assumes you placed it under `~/Models`. Change `MODEL_DIR` to its actual location. The checkpoint requires about 60 GiB on disk and is distributed separately.

```bash
export MODEL_DIR="$HOME/Models/qwen4-moe-w4a8"
"$RT/bin/flagos-qwen4" check "$MODEL_DIR"
```

Keep all 13 indexed safetensors shards, the model configuration, `model.safetensors.index.json`, `input-smoothing.safetensors`, and the matching `tokenizer-compat/` directory together. The latter contains `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt` and `chat_template.jinja`. The check verifies the metadata, Smooth and tokenizer hashes and each shard's size. Expert weights are symmetric INT4 with 32 input channels per group. Quantized attention projections use INT8 weights. The plugin applies the checkpoint's Smooth scaling and dynamic A8 activation quantization. The output head uses BF16.

## 3. Serve a text request

The launcher selects the plugin's local checkpoint loader, eager CPU execution, a 1,024-token context, 512-token prefill chunks, one concurrent sequence, 16 prefill threads and 12 decode threads. Start the server in the foreground.

```bash
"$RT/bin/flagos-qwen4" serve "$MODEL_DIR"
```

In a second terminal, wait for startup, then send a request. Stop the foreground server with Ctrl-C before running the benchmark.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-moe","messages":[{"role":"user","content":"What is the capital of France? Reply with just the city."}],"chat_template_kwargs":{"enable_thinking":false},"temperature":0,"max_tokens":48}'
```

## 4. Reproduce PP512 and TG128

Back in the first terminal, run the packaged benchmark. It warms up with one full request, measures three requests with the same 512 input token IDs and 128 greedy output tokens, and checks every output ID against the W4A8 reference. It prints one JSON record per request plus a median record.

```bash
"$RT/bin/flagos-qwen4" bench "$MODEL_DIR"
```

| Apple M5 Pro CPU, batch 1 | Prefill / decode threads | PP512 (tokens/s) | TG128 (tokens/s) |
|---|---:|---:|---:|
| Release archive, first installation, measured after warmup | 16 / 12 | 244.92 | 24.39 |
| FlagOS development build, December 3 comparison | 16 / 12 | 288.90 | 31.16 |
| llama.cpp, same December 3 comparison | 8 / 8 | 154.94 | 30.34 |

The first row was measured from the extracted archive with its own Python environment and an initially empty JIT cache. The timed requests followed one full warmup, and each matched all 128 reference token IDs. The last two rows come from a separate same-machine comparison. Each engine received identical input IDs. PP512 is 512 divided by time to first token. TG128 is 127 divided by elapsed time between first and last output token. Both timers cover direct engine calls and exclude startup, tokenization and HTTP. llama.cpp used libllama at commit `8c447d583f57` with Metal disabled. The two engines use different weight formats. Thermals and background load affect results, especially the small decode difference. The measured scope is batch-one, short-context text inference.
