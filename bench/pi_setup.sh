#!/usr/bin/env bash
# Build llama.cpp on the Raspberry Pi 5 at the release pinned in LLAMA_CPP_VERSION.
#
# Usage (on the Pi, from the repo root):  bash bench/pi_setup.sh
# The checkout goes to ~/llama.cpp, outside the repo, so weights and build files never
# end up in git.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="$(tr -d '[:space:]' < "$REPO_ROOT/LLAMA_CPP_VERSION")"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"

if [[ "$(uname -m)" != "aarch64" ]]; then
    echo "This script is meant for a 64-bit OS on the Pi (aarch64), found $(uname -m)." >&2
    exit 1
fi

sudo apt-get update
sudo apt-get install -y build-essential cmake git time

if [[ ! -d "$LLAMA_DIR/.git" ]]; then
    git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi
git -C "$LLAMA_DIR" fetch --tags --quiet
git -C "$LLAMA_DIR" checkout --quiet "$TAG"

# GGML_NATIVE (on by default) compiles for the CPU it runs on, i.e. -mcpu=native on the
# Cortex-A76: NEON + dot-product instructions. Curl support is off: models are downloaded
# explicitly, never by the binaries themselves.
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=ON \
      -DLLAMA_CURL=OFF
cmake --build "$LLAMA_DIR/build" -j4 --target llama-bench llama-cli llama-perplexity

echo
echo "llama.cpp $TAG ($(git -C "$LLAMA_DIR" rev-parse --short HEAD)) built in $LLAMA_DIR/build/bin"
"$LLAMA_DIR/build/bin/llama-bench" --help | head -n 3
