# Board setup

Everything below runs on the Raspberry Pi 5 (16 GB), reached over SSH from the PC.

## 1. System

- Raspberry Pi OS **Lite, 64-bit** (no desktop: fewer background processes during runs).
- Official 27 W USB-C power supply. A weaker supply triggers under-voltage, which caps the
  CPU clock and silently ruins a speed measurement; `vcgencmd get_throttled` is logged
  before and after every run to catch it.
- CPU governor set to `performance` for the measurements, so the clock does not ramp up
  and down between repetitions:

```bash
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

This setting does not survive a reboot, which is fine: each campaign script will set it
and write it into its log.

## 2. llama.cpp

The version is pinned in [`LLAMA_CPP_VERSION`](../LLAMA_CPP_VERSION). ARM kernels in
llama.cpp change often, so numbers from two different builds are not comparable.

```bash
git clone https://github.com/amine-belkacem/pi5-llm-quant-map
cd pi5-llm-quant-map
bash bench/pi_setup.sh
```

The build goes to `~/llama.cpp/build/bin`, outside this repo.

## 3. Smoke test

A first run on a small model checks the whole chain (binary, JSON output, peak RSS,
temperature and throttle logging). It is not part of the study.

```bash
mkdir -p ~/models
curl -L -o ~/models/qwen2.5-0.5b-instruct-q4_0.gguf \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf
bash bench/smoke_test.sh ~/models/qwen2.5-0.5b-instruct-q4_0.gguf
```

Outputs land in `results/raw/smoke/`: `llama_bench.json`, `time.txt` (peak RSS) and
`env.txt` (OS, governor, llama.cpp tag, model hash, temperature and throttle state).
