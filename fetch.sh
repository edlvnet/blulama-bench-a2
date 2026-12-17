#!/usr/bin/env bash
# Fetch everything A2 experiment #2 needs. Public data only; no credentials, no accounts.
#
#   ./fetch.sh            # data + models + llama.cpp b13357 (~5.4 GB total)
#   ./fetch.sh --data     # only the two BANKING77 CSVs (~1 MB)
#
# Sources (all verified reachable on 2026-12-17):
#   * BANKING77 CSVs — PolyAI-LDN/task-specific-datasets, CC BY 4.0
#     https://huggingface.co/datasets/PolyAI/banking77 for the dataset card
#   * Qwen2.5 GGUF weights — ungated, Apache-2.0
#   * llama.cpp b13357 CPU build — MIT
#
# Hugging Face serves an HTML page to curl's default User-Agent, so every request
# sends a browser UA. Every download is checked against its expected byte size, so
# a truncated or HTML-error "model" fails here instead of inside the run.
set -euo pipefail
cd "$(dirname "$0")"

UA="Mozilla/5.0 (X11; Linux x86_64) blulama-bench-a2/fetch.sh"
BANKING="https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"
SMALL_REPO="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main"
LARGE_REPO="https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main"
LLAMA_URL="https://github.com/ggml-org/llama.cpp/releases/download/b13357/llama-b13357-bin-ubuntu-x64.tar.gz"

DATA_ONLY=0
[ "${1:-}" = "--data" ] && DATA_ONLY=1

mkdir -p data

# get <url> <dest> <expected-bytes|->
get() {
  local url="$1" dest="$2" want="${3:--}"
  if [ -f "$dest" ] && { [ "$want" = "-" ] || [ "$(stat -c%s "$dest")" = "$want" ]; }; then
    echo "  ok      $dest"
    return 0
  fi
  echo "  fetch   $dest"
  curl -sSL --fail --retry 3 -A "$UA" -o "$dest.part" "$url"
  if [ "$want" != "-" ]; then
    local got
    got=$(stat -c%s "$dest.part")
    if [ "$got" != "$want" ]; then
      echo "!! $dest: expected $want bytes, got $got — not a model file. Aborting." >&2
      rm -f "$dest.part"
      return 1
    fi
  fi
  mv "$dest.part" "$dest"
}

echo "== BANKING77 (CC BY 4.0, 77 intents, 10,003 train / 3,080 test)"
get "$BANKING/train.csv" data/banking77_train.csv -
get "$BANKING/test.csv"  data/banking77_test.csv  -
echo "  lines (test): $(wc -l < data/banking77_test.csv) — 3,085 because 4 rows contain embedded newlines; parse with python's csv module"

if [ "$DATA_ONLY" = "1" ]; then
  echo "== --data: stopping before the 5.4 GB of weights"
  exit 0
fi

echo "== Qwen2.5 GGUF weights (ungated, Apache-2.0)"
mkdir -p models
get "$SMALL_REPO/qwen2.5-0.5b-instruct-q4_k_m.gguf" models/qwen2.5-0.5b-instruct-q4_k_m.gguf 491400032
get "$LARGE_REPO/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf" models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf 3993201344
get "$LARGE_REPO/qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf" models/qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf 689872288

echo "== llama.cpp b13357 (CPU build, MIT)"
if [ -x bin/llama-b13357/llama-server ]; then
  echo "  ok      bin/llama-b13357/llama-server"
else
  mkdir -p bin .fetch-tmp
  curl -sSL --fail --retry 3 -A "$UA" -o .fetch-tmp/llama.tar.gz "$LLAMA_URL"
  tar xzf .fetch-tmp/llama.tar.gz -C .fetch-tmp
  # the release archive unpacks into a single llama-b13357/ directory
  if [ -d .fetch-tmp/llama-b13357 ]; then
    rm -rf bin/llama-b13357
    mv .fetch-tmp/llama-b13357 bin/llama-b13357
  else
    mv .fetch-tmp/* bin/
  fi
  rm -rf .fetch-tmp
  chmod +x bin/llama-b13357/llama-server bin/llama-b13357/llama-tokenize 2>/dev/null || true
  echo "  ok      bin/llama-b13357/llama-server"
fi

# llama-server links against libgomp.so.1, which is not present on every host and cannot be
# installed here (no sudo). `apt-get download` only fetches the .deb — nothing is installed —
# and dpkg -x unpacks it into libs/, which router_bench.py puts on LD_LIBRARY_PATH.
echo "== libgomp (llama-server needs libgomp.so.1)"
LG_DIR="libs/root/usr/lib/x86_64-linux-gnu"
if ldconfig -p 2>/dev/null | grep -q 'libgomp\.so\.1'; then
  echo "  ok      libgomp.so.1 from the system loader path"
elif [ -f "$LG_DIR/libgomp.so.1" ]; then
  echo "  ok      $LG_DIR/libgomp.so.1 (already vendored)"
else
  mkdir -p libs
  ( cd libs && apt-get download libgomp1 >/dev/null 2>&1 ) || true
  if ls libs/libgomp1_*.deb >/dev/null 2>&1; then
    ( cd libs && dpkg -x libgomp1_*.deb root )
    echo "  ok      vendored $(cd libs && ls libgomp1_*.deb)"
  else
    echo "!! libgomp.so.1 is missing and could not be vendored." >&2
    echo "   Fix: install libgomp1 with your package manager, or drop a libgomp.so.1 into" >&2
    echo "   $LG_DIR and re-run." >&2
    exit 1
  fi
fi

echo
echo "Ready. Smoke test:"
echo "  python3 router_bench.py --arm small --limit 20     # ~15 s, writes results/expt2/items-small-limit20.jsonl"
