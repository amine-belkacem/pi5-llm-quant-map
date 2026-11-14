# Board setup

Everything below runs on the Raspberry Pi 5 (16 GB), reached over SSH from the PC.

## 1. System

- My board runs **Kali Linux (arm64)**, not Raspberry Pi OS. llama.cpp does not care, but
  two things do:
  - Kali boots into a desktop. A desktop session adds background CPU load and memory use,
    so measurement runs happen in text mode. The switch is reversible and only lasts until
    the next reboot:

    ```bash
    sudo systemctl isolate multi-user.target   # stop the desktop for the campaign
    sudo systemctl isolate graphical.target    # bring it back afterwards
    ```

    The smoke test logs whether a display manager was running, so a run done with the
    desktop up can be spotted later.
  - `vcgencmd` (the firmware tool that reports throttling) may be missing. Temperature and
    CPU clock are read from sysfs instead, which always works. The throttle mask has no
    sysfs equivalent: if `command -v vcgencmd` prints nothing, try
    `sudo apt-get install raspi-utils` (or `libraspberrypi-bin` on older repos). Without
    it the scripts log `unavailable` instead of a mask.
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

Run the scripts with `bash` explicitly: Kali's default shell is zsh.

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
`env.txt` (OS, governor, desktop on or off, llama.cpp tag, model hash, temperature, CPU
clock and throttle state before and after).
