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

CPUFREQ=/sys/devices/system/cpu/cpu0/cpufreq

# Temperature, clock and throttle state. vcgencmd talks to the Pi firmware and is not
# installed on every distribution (Kali for instance), so the temperature and clock fall
# back to sysfs. The throttle mask only exists through the firmware: without vcgencmd it
# is logged as unavailable rather than guessed.
board_state() {
    local when="$1"
    echo "temp_c_${when}: $(awk '{printf "%.1f", $1 / 1000}' /sys/class/thermal/thermal_zone0/temp)"
    echo "cpu_khz_${when}: $(cat "$CPUFREQ/scaling_cur_freq")"
    if command -v vcgencmd > /dev/null; then
        echo "throttled_${when}: $(vcgencmd get_throttled)"
    else
        echo "throttled_${when}: unavailable (no vcgencmd)"
    fi
}

# Board state goes next to the numbers: a run is meaningless without it.
{
    echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "kernel: $(uname -r)"
    grep PRETTY_NAME /etc/os-release
    echo "governor: $(cat "$CPUFREQ/scaling_governor")"
    echo "systemd_target: $(systemctl get-default)"
    echo "graphical_session_active: $(systemctl is-active display-manager 2>/dev/null || true)"
    echo "llama_cpp_tag: $(tr -d '[:space:]' < "$REPO_ROOT/LLAMA_CPP_VERSION")"
    echo "model_sha256: $(sha256sum "$MODEL" | cut -d' ' -f1)"
    board_state before
} > "$OUT/env.txt"

# GNU time (not the bash builtin) gives the peak RSS of the whole process.
/usr/bin/time -v "$BIN/llama-bench" -m "$MODEL" -p 512 -n 128 -t 4 -r 5 -o json \
    > "$OUT/llama_bench.json" 2> "$OUT/time.txt"

board_state after >> "$OUT/env.txt"

cat "$OUT/env.txt"
echo "Results in $OUT"
