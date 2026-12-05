"""Parser tests.

llama_bench_handmade.json is written by hand following the llama-bench JSON layout, with
round numbers so the expected values are obvious. llama_bench_pi5_smoke.json is the untouched
output of the J0 smoke run on the Pi 5 (llama.cpp b12387, Qwen2.5-0.5B Q4_0): it proves the
parser reads what the real binary writes, not what I think it writes.
"""

import json
from pathlib import Path

import pytest

from helpers import check
from quantmap.llama_bench import load_llama_bench, parse_llama_bench
from quantmap.memory import decode_upper_bound_tps

DATA = Path(__file__).parent / "data"


def test_real_pi5_output():
    pp, tg = load_llama_bench(DATA / "llama_bench_pi5_smoke.json")
    check(pp.test_name, "pp512", "nom du test prefill (fichier reel)")
    check(tg.test_name, "tg128", "nom du test decode (fichier reel)")
    check(pp.build_commit, "a956a852c", "commit llama.cpp")
    check(pp.model_size_bytes, 422_782_464, "taille du modele")

    # pp512 samples: 230.182 + 251.247 + 296.675 + 261.687 + 251.519 = 1291.310
    #                1291.310 / 5 = 258.262  (llama-bench's own avg_ts: 258.262227)
    check(pp.tokens_per_s.mean, 258.262, "moyenne pp512 recalculee", rel=1e-6)
    # tg128 samples: 27.8976 + 27.549 + 27.5529 + 27.471 + 27.4047 = 137.8752
    #                137.8752 / 5 = 27.57504  (llama-bench's own avg_ts: 27.575039)
    check(tg.tokens_per_s.mean, 27.57504, "moyenne tg128 recalculee", rel=1e-6)


def test_real_decode_stays_under_bandwidth_ceiling():
    # 17.068e9 B/s / 422 782 464 B = 40.37 tok/s at most; measured 27.6 tok/s
    _, tg = load_llama_bench(DATA / "llama_bench_pi5_smoke.json")
    ceiling = decode_upper_bound_tps(tg.model_size_bytes)
    check(round(ceiling, 2), 40.37, "plafond pour ce modele")
    assert tg.tokens_per_s.mean < ceiling, (
        f"ECHEC debit au-dessus du plafond physique : obtenu {tg.tokens_per_s.mean:.2f}, "
        f"attendu < {ceiling:.2f}"
    )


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
