#!/usr/bin/env bash
# First end-to-end run on the Pi: one small model, pp512 + tg128, 5 repetitions.
# It is not a result for the study, only a check that the toolchain, the JSON output
# and the system logging all work before the real matrix (J1).
#
# Usage: bash bench/smoke_test.sh path/to/model.gguf
set -euo pipefail

if [[ $# -ne 1 || ! -f "$1" ]]; then
    echo "usage: $0 path/to/model.gguf" >&2
    exit 2
fi
MODEL="$1"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${LLAMA_DIR:-$HOME/llama.cpp}/build/bin"
OUT="$REPO_ROOT/results/raw/smoke"
mkdir -p "$OUT"

# Board state goes next to the numbers: a run is meaningless without it.
{
    echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "kernel: $(uname -r)"
    grep PRETTY_NAME /etc/os-release
    echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
    echo "llama_cpp_tag: $(tr -d '[:space:]' < "$REPO_ROOT/LLAMA_CPP_VERSION")"
    echo "model_sha256: $(sha256sum "$MODEL" | cut -d' ' -f1)"
    echo "temp_before: $(vcgencmd measure_temp)"
    echo "throttled_before: $(vcgencmd get_throttled)"
} > "$OUT/env.txt"

# GNU time (not the bash builtin) gives the peak RSS of the whole process.
/usr/bin/time -v "$BIN/llama-bench" -m "$MODEL" -p 512 -n 128 -t 4 -r 5 -o json \
    > "$OUT/llama_bench.json" 2> "$OUT/time.txt"

{
    echo "temp_after: $(vcgencmd measure_temp)"
    echo "throttled_after: $(vcgencmd get_throttled)"
} >> "$OUT/env.txt"

cat "$OUT/env.txt"
echo "Results in $OUT"
