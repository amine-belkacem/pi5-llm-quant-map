"""Parser tests.

llama_bench_handmade.json is written by hand following the llama-bench JSON layout, with
round numbers so the expected values are obvious. A file produced by the real binary on the
Pi is added as a second fixture once the smoke test has run (J0).
"""

import json
from pathlib import Path

import pytest

from helpers import check
from quantmap.llama_bench import load_llama_bench, parse_llama_bench

DATA = Path(__file__).parent / "data"


def test_handmade_file():
    results = load_llama_bench(DATA / "llama_bench_handmade.json")
    check(len(results), 2, "nombre d'entrees")

    pp, tg = results
    check(pp.test_name, "pp512", "nom du test prefill")
    check(tg.test_name, "tg128 @ d4096", "nom du test decode a profondeur 4096")

    # samples 29, 30, 31 -> mean 30, std = sqrt((1 + 0 + 1) / 2) = 1
    check(pp.tokens_per_s.mean, 30.0, "moyenne pp512")
    check(pp.tokens_per_s.std, 1.0, "ecart-type pp512")
    # samples 5.5, 6.0, 6.5 -> mean 6, std = sqrt((0.25 + 0 + 0.25) / 2) = 0.5
    check(tg.tokens_per_s.mean, 6.0, "moyenne tg128")
    check(tg.tokens_per_s.std, 0.5, "ecart-type tg128")

    check(pp.model_size_bytes, 1_900_000_000, "taille du modele")
    check(pp.n_threads, 4, "threads")


def test_missing_depth_means_empty_context():
    entry = json.loads((DATA / "llama_bench_handmade.json").read_text())[0]
    del entry["n_depth"]
    (result,) = parse_llama_bench(json.dumps([entry]))
    check(result.n_depth, 0, "profondeur par defaut")


def test_missing_samples_is_an_error():
    entry = json.loads((DATA / "llama_bench_handmade.json").read_text())[0]
    del entry["samples_ts"]
    with pytest.raises(ValueError, match="samples_ts"):
        parse_llama_bench(json.dumps([entry]))


def test_not_a_list_is_an_error():
    with pytest.raises(ValueError):
        parse_llama_bench('{"model_filename": "x"}')
