"""Decode the bit mask returned by `vcgencmd get_throttled` on a Raspberry Pi.

Low bits describe the state right now, bits 16+ say whether it happened since boot.
A run is only valid for the speed tables if none of these bits is set during the run;
the thermal milestone looks at them on purpose.
"""

from __future__ import annotations

THROTTLE_BITS: dict[int, str] = {
    0: "under_voltage_now",
    1: "arm_freq_capped_now",
    2: "throttled_now",
    3: "soft_temp_limit_now",
    16: "under_voltage_occurred",
    17: "arm_freq_capped_occurred",
    18: "throttled_occurred",
    19: "soft_temp_limit_occurred",
}


def parse_throttled(value: str | int) -> int:
    """Accept the raw command output ('throttled=0x50005'), a hex string or an int."""
    if isinstance(value, int):
        mask = value
    else:
        text = value.strip()
        if text.startswith("throttled="):
            text = text.split("=", 1)[1]
        try:
            mask = int(text, 16) if text.lower().startswith("0x") else int(text)
        except ValueError:
            raise ValueError(f"cannot read a throttle mask from {value!r}") from None
    if mask < 0:
        raise ValueError(f"throttle mask cannot be negative, got {mask}")
    return mask


def decode_throttled(value: str | int) -> set[str]:
    """Names of the flags that are set. Unknown bits are reported, not silently dropped."""
    mask = parse_throttled(value)
    flags = {name for bit, name in THROTTLE_BITS.items() if mask & (1 << bit)}
    known = sum(1 << bit for bit in THROTTLE_BITS)
    if mask & ~known:
        flags.add(f"unknown_bits_0x{mask & ~known:x}")
    return flags
