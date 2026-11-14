import pytest

from helpers import check
from quantmap.throttle import decode_throttled


def test_nothing_set():
    check(decode_throttled("throttled=0x0"), set(), "drapeaux pour 0x0")


def test_undervoltage_and_throttling():
    # 0x50005 = 0101 0000 0000 0000 0101 in binary -> bits 0, 2, 16, 18
    expected = {"under_voltage_now", "throttled_now",
                "under_voltage_occurred", "throttled_occurred"}
    check(decode_throttled("throttled=0x50005"), expected, "drapeaux pour 0x50005")


def test_soft_temperature_limit():
    # 0x80008 -> bits 3 and 19
    expected = {"soft_temp_limit_now", "soft_temp_limit_occurred"}
    check(decode_throttled(0x80008), expected, "drapeaux pour 0x80008")


def test_unknown_bit_is_reported():
    # bit 5 (0x20) is not documented: it must show up, not disappear
    check(decode_throttled("0x20"), {"unknown_bits_0x20"}, "bit inconnu")


def test_garbage_is_rejected():
    with pytest.raises(ValueError):
        decode_throttled("throttled=hot")
