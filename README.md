# blulama-bench-a2 — small-model triage: quantisation vs abstention

Reproducible harness behind Blulama's A2 experiment #1. Public data only; no proprietary tickets.

**Question:** does GGUF quantisation cost accuracy on support-ticket triage, and what actually does?

**Answer in one line:** quantisation (Q4_K_M / Q5_K_M / Q8_0 at 0.5B) was indistinguishable on accuracy;
model size was worth +40 points; and the failure that matters is abstention — the 1.5B model assigned 71% of
out-of-scope requests to a real queue, and grammar-constrained decoding made that 100%.

## Results

| Condition | in-scope acc | OOS false-accept | unparsed | wall median |
|---|---|---|---|---|
| 0.5B Q4_K_M, free-form | 44.4% | 23.3% | 37.8% | 108 ms |
| 0.5B Q4_K_M, grammar | 55.0% | 100% | 0% | 161 ms |
| 0.5B Q5_K_M, free-form | 43.9% | 4.4% | 57.8% | 193 ms |
| 0.5B Q5_K_M, grammar | 56.1% | 100% | 0% | 276 ms |
| 0.5B Q8_0, free-form | 46.7% | 11.1% | 51.5% | 150 ms |
| 0.5B Q8_0, grammar | 54.4% | 100% | 0% | 190 ms |
| 1.5B Q4_K_M, free-form | 84.4% | 71.1% | 11.5% | 476 ms |
| 1.5B Q4_K_M, grammar | 76.7% | 100% | 0% | 539 ms |

Throughput (`llama-bench`, 3 reps, 16 CPU threads, uncontended):

| Model | size | pp256 t/s | tg64 t/s |
|---|---|---|---|
| 0.5B Q4_K_M | 463 MiB | 152.4 ± 3.3 | 30.8 ± 0.2 |
| 0.5B Q5_K_M | 492 MiB | 97.7 ± 0.4 | 24.5 ± 5.2 |
| 0.5B Q8_0 | 639 MiB | 191.4 ± 1.0 | 28.1 ± 0.2 |
| 1.5B Q4_K_M | 1.04 GiB | 69.7 ± 0.5 | 14.8 ± 0.3 |

## Method

- **Data:** CLINC150, `clinc/oos-eval` → `data/data_full.json` (test + val; 15,000 train / 4,500 test /
  1,000 oos_test). Fetch:
  `curl -o data/data_full.json https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json`
- **Labels:** first 12 CLINC150 intents alphabetically (`accept_reservations … calculator`) + `other`.
  Balanced benchmark, so this is a neutral slice.
- **Samples:** 15 per intent (180) + 90 out-of-scope = 270, shuffled with seed 42.
- **Models:** `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (q4_k_m, q5_k_m, q8_0) and
  `Qwen/Qwen2.5-1.5B-Instruct-GGUF` (q4_k_m). Not committed here — fetch from Hugging Face:
  `https://huggingface.co/<repo>/resolve/main/<file>` (send a browser User-Agent; the default curl UA gets
  an HTML page instead of the model).
- **Runtime:** llama.cpp **b13357**, `llama-b13357-bin-ubuntu-x64.tar.gz` (CPU build). Needs `libgomp.so.1`;
  on a host without it, `apt-get download libgomp1` and extract, then set `LD_LIBRARY_PATH`.
- **Two conditions:** free-form output, and grammar-constrained (GBNF listing the 13 labels).
- **Decoding:** greedy (temperature 0, top_k 1), n_predict 6, `cache_prompt` on (the instruction prefix is
  cached, so ~14 new prompt tokens per sample).
- **Machine:** AMD Ryzen 7 PRO 5850U, 16 threads, 26 GB RAM, no GPU. `results/run.json` records it.

## Run it

```bash
python3 bench.py                  # all 8 conditions (~6 min), writes results/
python3 bench.py --limit 6 --only qwen2.5-0.5b-q4_k_m   # smoke test
python3 aggregate.py              # token/wall aggregates per condition
```

## Files

- `bench.py` — harness (llama-server + HTTP, per-sample JSONL, summary aggregates)
- `aggregate.py` — token and wall-time aggregates
- `results/summary.json` — the table above
- `results/<config>.jsonl` — every sample: text, gold, raw reply, parsed label, timings
- `results/llama-bench.md`, `results/run2.log`, `results/run.json` — raw evidence

## Limits

n = 270, one seed, one prompt template, CPU only, single backend, 12-label slice, clean synthetic-ish
queries. Enough to separate a 40-point gap; not enough to rank Q4 vs Q5. The OOS numbers should get worse on
real ticket traffic, not better.

## Licence

Code and results: MIT. CLINC150 is distributed under its own licence (research use) — check before
redistributing the data. Model weights: Apache-2.0 (Qwen2.5).
