# LLM-Perf Leaderboard — snapshot

Snapshot of the [LLM-Perf Leaderboard](https://huggingface.co/spaces/optimum/llm-perf-leaderboard)
by Hugging Face / Optimum, processed locally from the underlying dataset
[`optimum-benchmark/llm-perf-leaderboard`](https://huggingface.co/datasets/optimum-benchmark/llm-perf-leaderboard).

## Contents

| File | Hardware | Rows |
|---|---|---|
| `data/llm-perf-leaderboard-1xA10.csv` | NVIDIA A10 24 GB (150 W) | 1736 |
| `data/llm-perf-leaderboard-1xA100.csv` | NVIDIA A100 80 GB (275 W) | 287 |
| `data/llm-perf-leaderboard-1xT4.csv` | NVIDIA T4 16 GB (70 W) | 975 |
| `data/llm-perf-leaderboard-32vCPU-C7i.csv` | Intel Xeon SPR (AWS c7i, 32 vCPU, 385 W) | 297 |
| `data/_summary.csv` | summary index | — |

## Columns

`Experiment`, `Model`, `Prefill (s)`, `Per Token (s)`, `Decode (tokens/s)`,
`Energy (tokens/kWh)`, `Backend`, `Precision`, `Quantization`, `Attention`,
`Kernel`, `Architecture`, `End-to-End (s)`, `Open LLM Score (%)`, `Params (B)`,
`Memory (MB)`.

Sorted by `Open LLM Score (%)` ↓, `Decode (tokens/s)` ↑, `Prefill (s)` ↓
(matches the Space's default ordering).

## How this was produced

The HF Space [`optimum/llm-perf-leaderboard`](https://huggingface.co/spaces/optimum/llm-perf-leaderboard)
is a Gradio app that pulls the dataset above and merges it with the Open-LLM
benchmark scores (`llm-df.csv`). We replicated its processing pipeline locally:

1. `git clone https://huggingface.co/datasets/optimum-benchmark/llm-perf-leaderboard`
2. **`git lfs pull`** — the bigger CSVs (including all 1×A10 files) are stored
   via Git LFS; without this step they appear as 133-byte pointer stubs and the
   Space will silently show empty leaderboards for the affected machines.
3. For each `(machine, hardware_type, subsets, backends)` from the Space's
   `hardware.yaml`, concatenate matching `perf-df-*.csv` files and merge with
   `llm-df.csv` on `Model`.
4. Apply the same column renames, quantization/kernel labelling, sorting and
   rounding as in [`src/llm_perf.py`](https://huggingface.co/spaces/optimum/llm-perf-leaderboard/blob/main/src/llm_perf.py).

See `process_leaderboard.py` for the script.

## Snapshot date

Captured 2026-05-08 from an AWS EC2 t3.micro (Amazon Linux 2023, us-east-1).

## Citation

Please cite the original work, not this snapshot:

```bibtex
@misc{llm-perf-leaderboard,
  author = {Ilyas Moutawwakil, Régis Pierrard},
  title = {LLM-Perf Leaderboard},
  year = {2023},
  publisher = {Hugging Face},
  howpublished = "\url{https://huggingface.co/spaces/optimum/llm-perf-leaderboard}",
}

@software{optimum-benchmark,
  author = {Ilyas Moutawwakil, Régis Pierrard},
  publisher = {Hugging Face},
  title = {Optimum-Benchmark: A framework for benchmarking the performance of Transformers models with different hardwares, backends and optimizations.},
}
```
