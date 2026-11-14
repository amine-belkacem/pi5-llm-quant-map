"""Memory model of a llama.cpp run: KV cache size, bandwidth ceiling, peak RSS parsing."""

from __future__ import annotations

import re
from fractions import Fraction

# Bytes per stored element for the KV cache types llama.cpp accepts (--cache-type-k/-v).
# Quantized types are stored in blocks of 32 values plus a fp16 scale:
#   q8_0: 32 x int8 + 2-byte scale = 34 bytes / 32 values
#   q4_0: 32 x 4 bit (16 bytes) + 2-byte scale = 18 bytes / 32 values
KV_BYTES_PER_ELEMENT: dict[str, Fraction] = {
    "f32": Fraction(4),
    "f16": Fraction(2),
    "q8_0": Fraction(34, 32),
    "q4_0": Fraction(18, 32),
}

# Raspberry Pi 5 memory: LPDDR4X-4267 on a 32-bit bus.
# 4267e6 transfers/s x 4 bytes/transfer = 17.068 GB/s. That is the theoretical peak;
# what a CPU really reaches is lower, so this is a hard ceiling, not an estimate.
PI5_PEAK_BANDWIDTH_BYTES_PER_S = 4267e6 * 4


def kv_cache_bytes(
    n_layers: int,
    n_ctx: int,
    n_kv_heads: int,
    head_dim: int,
    cache_type: str = "f16",
) -> int:
    """Size of the K and V caches for a full context.

    Each layer stores one K and one V vector of n_kv_heads * head_dim values per token,
    hence the factor 2. Models with grouped-query attention have n_kv_heads < n_heads,
    which is why I take the KV head count from config.json and not the query head count.
    """
    for name, value in (("n_layers", n_layers), ("n_ctx", n_ctx),
                        ("n_kv_heads", n_kv_heads), ("head_dim", head_dim)):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    try:
        per_elem = KV_BYTES_PER_ELEMENT[cache_type]
    except KeyError:
        known = ", ".join(sorted(KV_BYTES_PER_ELEMENT))
        raise ValueError(f"unknown cache type {cache_type!r} (known: {known})") from None
    elements = 2 * n_layers * n_ctx * n_kv_heads * head_dim
    if cache_type.startswith("q") and (n_kv_heads * head_dim) % 32:
        raise ValueError("quantized KV cache needs rows that are a multiple of 32 values")
    total = elements * per_elem
    assert total.denominator == 1
    return int(total)


def decode_upper_bound_tps(
    model_bytes: float,
    bandwidth_bytes_per_s: float = PI5_PEAK_BANDWIDTH_BYTES_PER_S,
) -> float:
    """Best possible generation speed if every token has to read all weights once.

    In token generation the matrix-vector products touch each weight exactly once per
    token, so the run is memory-bound. A measurement above this ceiling means a bug
    (wrong model size, cached result, wrong unit), never a fast board.
    """
    if model_bytes <= 0 or bandwidth_bytes_per_s <= 0:
        raise ValueError("model size and bandwidth must be positive")
    return bandwidth_bytes_per_s / model_bytes


_MAX_RSS = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")


def parse_gnu_time_max_rss(text: str) -> int:
    """Peak RSS in bytes from the output of `/usr/bin/time -v`.

    GNU time reports kilobytes that are really KiB (it reads ru_maxrss), hence x 1024.
    """
    match = _MAX_RSS.search(text)
    if match is None:
        raise ValueError("no 'Maximum resident set size' line found; was /usr/bin/time -v used?")
    return int(match.group(1)) * 1024
