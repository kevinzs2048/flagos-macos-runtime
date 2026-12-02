# MiniCPM5-15B-A2.5B on Apple M5 Pro

This pre-release packages the FlagOS CPU runtime and vLLM `0.24.0+cpu` for MiniCPM5-15B-A2.5B. The target uses W4A8 G32 with a W8A8 execution head. The tested host is Mac17,9 with 64 GiB of memory and macOS arm64. The instructions below run ordinary decoding.

## 1. Install the native runtime

Apple Command Line Tools provide the linker for CPU kernels. Check with `xcrun --find clang`. If it is missing, run `xcode-select --install` and finish setup before continuing. Download the release assets and verify them in one terminal. [RC3 Release](https://github.com/kevinzs2048/flagos-macos-runtime/releases/tag/minicpm5-15b-m5pro-rc3) · [Runtime archive](https://github.com/kevinzs2048/flagos-macos-runtime/releases/download/minicpm5-15b-m5pro-rc3/flagos-minicpm5-15b-w4a8-g32-macos-arm64-unified-rc3.tar.gz) · [SHA-256](https://github.com/kevinzs2048/flagos-macos-runtime/releases/download/minicpm5-15b-m5pro-rc3/flagos-minicpm5-15b-w4a8-g32-macos-arm64-unified-rc3.tar.gz.sha256)

```sh
export RT="$HOME/Library/FlagOS/minicpm5-15b-unified-rc3"
(
  set -eu
  base=https://github.com/kevinzs2048/flagos-macos-runtime/releases/download/minicpm5-15b-m5pro-rc3
  pkg=flagos-minicpm5-15b-w4a8-g32-macos-arm64-unified-rc3.tar.gz
  mkdir -p "$HOME/Downloads/FlagOS/minicpm5-15b-rc3"
  cd "$HOME/Downloads/FlagOS/minicpm5-15b-rc3"
  curl -fL --retry 3 -o "$pkg.sha256" "$base/$pkg.sha256"
  curl -fL --retry 3 -o "$pkg" "$base/$pkg"
  shasum -a 256 -c "$pkg.sha256"
  if [ ! -e "$RT" ]; then
    mkdir -p "$(dirname "$RT")"
    stage=$(mktemp -d "$(dirname "$RT")/.minicpm5-15b.XXXXXX")
    (umask 022; tar --no-same-permissions -xzf "$pkg" -C "$stage")
    mv "$stage" "$RT"
  fi
  printf '%s  %s\n' '77f008a96d5f9a978d2ea1b7897157fb7a1128eedd78bc0e9c5df6476976b2a9' "$RT/share/minicpm15/mac-rc3.json" | shasum -a 256 -c -
  "$RT/bin/flagos-vllm" --version
)
```

The expected version is `0.24.0+cpu`.

## 2. Start the model

Obtain the MiniCPM5-15B-A2.5B W4A8 G32 FlagOS checkpoint separately. Set `MODEL_DIR` to its complete directory, including all 29 shards, the index, tokenizer, chat template, model code and configuration. Reserve at least 10 GiB of writable cache space in addition to the model and runtime.

```sh
export MODEL_DIR="$HOME/Models/MiniCPM5-15B-A2.5B-W4A8-G32-FlagOS"
export FLAGOS_CACHE_DIR="$HOME/Library/Caches/FlagOS/minicpm5-15b-mac-rc3"
"$RT/bin/flagos-vllm" serve "$MODEL_DIR" \
  --served-model-name minicpm5-15b --host 127.0.0.1 --port 18085 \
  --dtype bfloat16 --max-model-len 2048 --max-num-batched-tokens 512 \
  --max-num-seqs 1 --kv-cache-memory-bytes 536870912 \
  --distributed-executor-backend uni \
  --worker-cls vllm_fl.worker.cpu_phase_worker.CPUPhaseWorker \
  --enforce-eager --no-enable-prefix-caching --generation-config vllm
```

## 3. Verify a request

Leave the server running. After startup completes, run this in another terminal. The expected answer is `42`.

```sh
curl -fsS --noproxy '*' http://127.0.0.1:18085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"minicpm5-15b","messages":[{"role":"user","content":"What is 17 + 25? Reply with just the number."}],"chat_template_kwargs":{"enable_thinking":false},"temperature":0,"max_tokens":32}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'
```

The runtime pins FlagGems `28f9fae41e55` and vllm-plugin-FL `7a3233490ab0`. Their full commit IDs are recorded in `$RT/share/minicpm15/sources.json`.
