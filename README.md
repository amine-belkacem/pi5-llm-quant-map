# pi5-llm-quant-map

What does quantization actually cost when you run a small language model fully offline on a
Raspberry Pi 5 (16 GB)? This repo measures it with llama.cpp: tokens per second (prompt
processing and generation, separately), real memory use, perplexity, accuracy on a technical
multiple-choice set, and how much throughput the board loses once it heats up.

**Status: work in progress (milestone J0, tooling and tests).** No results are published yet.
Every number that ends up here will come from a measurement in `results/`, with the script
that produced it.

- llama.cpp is pinned to the release in [`LLAMA_CPP_VERSION`](LLAMA_CPP_VERSION).
- Board setup: [`docs/setup.md`](docs/setup.md).
- Tests: `python -m pytest -v`
