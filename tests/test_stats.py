import pytest

from helpers import check
from quantmap.stats import summarize, wilson_interval


def test_summary_mean_std_cv():
    # samples 10, 12, 14
    # mean = 36 / 3 = 12
    # std (ddof=1) = sqrt(((-2)^2 + 0^2 + 2^2) / (3 - 1)) = sqrt(8 / 2) = 2
    # cv = 2 / 12 = 0.1666...
    s = summarize([10.0, 12.0, 14.0])
    check(s.n, 3, "n")
    check(s.mean, 12.0, "moyenne")
    check(s.std, 2.0, "ecart-type")
    check(s.cv, 1 / 6, "coefficient de variation")


def test_summary_constant_samples_have_zero_spread():
    s = summarize([7.5] * 5)
    check(s.std, 0.0, "ecart-type d'echantillons identiques", abs_=1e-15)


def test_summary_rejects_single_sample():
    with pytest.raises(ValueError):
        summarize([3.0])


def test_wilson_reference_case():
    # n = 250, k = 150, z = 1.96 -> p = 0.6, z^2 = 3.8416
    # denom  = 1 + 3.8416/250                         = 1.0153664
    # centre = (0.6 + 3.8416/500) / 1.0153664         = 0.6076832 / 1.0153664 = 0.5984866
    # half   = 1.96*sqrt(0.6*0.4/250 + 3.8416/250000) / 1.0153664
    #        = 1.96*sqrt(0.0009753664) / 1.0153664
    #        = 1.96*0.03123086 / 1.0153664            = 0.06121248 / 1.0153664 = 0.0602861
    # (keep 7 digits: rounding the square root to 6 digits moves the bounds by ~1e-6)
    # -> [0.5382005, 0.6587727]
    low, high = wilson_interval(150, 250, z=1.96)
    check(low, 0.5382005, "borne basse Wilson", rel=0, abs_=1e-6)
    check(high, 0.6587727, "borne haute Wilson", rel=0, abs_=1e-6)


def test_wilson_zero_successes():
    # n = 10, k = 0, z = 1.96: p = 0, z^2/n = 0.38416
    # denom = 1.38416, centre = (0 + 3.8416/20) / 1.38416 = 0.19208 / 1.38416 = 0.138770
    # half  = 1.96*sqrt(0 + 3.8416/400) / 1.38416 = 1.96*0.098 / 1.38416 = 0.138770
    # -> lower bound exactly 0, upper bound 2 * 0.138770 = 0.277540
    low, high = wilson_interval(0, 10, z=1.96)
    check(low, 0.0, "borne basse pour k = 0", rel=0, abs_=1e-12)
    check(high, 0.277540, "borne haute pour k = 0", rel=0, abs_=1e-6)


@pytest.mark.parametrize("k,n", [(-1, 10), (11, 10), (0, 0)])
def test_wilson_rejects_impossible_counts(k, n):
    with pytest.raises(ValueError):
        wilson_interval(k, n)
