import pytest

from helpers import check
from quantmap.memory import (
    PI5_PEAK_BANDWIDTH_BYTES_PER_S,
    decode_upper_bound_tps,
    kv_cache_bytes,
    parse_gnu_time_max_rss,
)

# Shape of a 3B model with grouped-query attention, as listed in a typical config.json:
# 28 layers, 8 KV heads, head_dim = 3072 / 24 = 128.
LAYERS, KV_HEADS, HEAD_DIM = 28, 8, 128


def test_kv_cache_f16():
    # 2 (K and V) x 28 x 4096 x 8 x 128 = 234 881 024 values
    # x 2 bytes (f16) = 469 762 048 bytes = 448 MiB
    got = kv_cache_bytes(LAYERS, 4096, KV_HEADS, HEAD_DIM, "f16")
    check(got, 469_762_048, "KV cache f16 (octets)")


def test_kv_cache_q8_0():
    # same 234 881 024 values, q8_0 = 34 bytes per block of 32
    # 234 881 024 / 32 = 7 340 032 blocks x 34 = 249 561 088 bytes
    got = kv_cache_bytes(LAYERS, 4096, KV_HEADS, HEAD_DIM, "q8_0")
    check(got, 249_561_088, "KV cache q8_0 (octets)")


def test_kv_cache_rejects_unknown_type():
    with pytest.raises(ValueError):
        kv_cache_bytes(LAYERS, 4096, KV_HEADS, HEAD_DIM, "bf8")


def test_pi5_peak_bandwidth():
    # LPDDR4X-4267, 32-bit bus: 4267e6 x 4 bytes = 17 068 000 000 B/s
    check(PI5_PEAK_BANDWIDTH_BYTES_PER_S, 17.068e9, "bande passante crete du Pi 5")


def test_decode_upper_bound():
    # an 8B model in Q4_K_M weighs about 4.9 GB:
    # 17.068e9 / 4.9e9 = 3.48327 tokens/s at best
    got = decode_upper_bound_tps(4.9e9)
    check(got, 3.48327, "plafond de debit en generation", rel=1e-5)


def test_parse_gnu_time():
    # 123 456 KiB x 1024 = 126 418 944 bytes
    text = (
        "\tCommand being timed: \"llama-bench -m m.gguf\"\n"
        "\tMaximum resident set size (kbytes): 123456\n"
        "\tExit status: 0\n"
    )
    check(parse_gnu_time_max_rss(text), 126_418_944, "RSS max (octets)")


def test_parse_gnu_time_without_verbose_flag_fails():
    with pytest.raises(ValueError):
        parse_gnu_time_max_rss("0.52user 0.01system 0:00.53elapsed")
