# blulama-bench-a2 — small-model triage, two ways

[![reproduce](https://github.com/edlvnet/blulama-bench-a2/actions/workflows/reproduce.yml/badge.svg)](https://github.com/edlvnet/blulama-bench-a2/actions/workflows/reproduce.yml)

Reproducible harnesses behind Blulama's A2 experiments. Public data only; no proprietary tickets.

- **Experiment #1** (below): does GGUF quantisation cost accuracy on support-ticket triage, and what actually does?
- **Experiment #2** ([further down](#experiment-2--small-model--router-vs-one-large-model-banking77)):
  at a fixed compute budget, does routing between a small model and a large model beat running the large model?

**Experiment #1 answer in one line:** quantisation (Q4_K_M / Q5_K_M / Q8_0 at 0.5B) was indistinguishable on
accuracy; model size was worth +40 points; and the failure that matters is abstention — the 1.5B model assigned 71% of
out-of-scope requests to a real queue, and grammar-constrained decoding made that 100%.

## Experiment #1 — quantisation vs abstention (CLINC150)

### Results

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

### Method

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

### Run it (experiment #1)

```bash
python3 bench.py                  # all 8 conditions (~6 min), writes results/
python3 bench.py --limit 6 --only qwen2.5-0.5b-q4_k_m   # smoke test
python3 aggregate.py              # token/wall aggregates per condition
```

### Files (experiment #1)

- `bench.py` — harness (llama-server + HTTP, per-sample JSONL, summary aggregates)
- `aggregate.py` — token and wall-time aggregates
- `results/summary.json` — the table above
- `results/<config>.jsonl` — every sample: text, gold, raw reply, parsed label, timings
- `results/llama-bench.md`, `results/run2.log`, `results/run.json` — raw evidence

### Limits (experiment #1)

n = 270, one seed, one prompt template, CPU only, single backend, 12-label slice, clean synthetic-ish
queries. Enough to separate a 40-point gap; not enough to rank Q4 vs Q5. The OOS numbers should get worse on
real ticket traffic, not better.

## Experiment #2 — small model + router vs one large model (BANKING77)

**Question.** At a fixed compute budget, does routing between a small model and a large model beat simply running
the large model, on a 77-way intent-classification task?

**Claim being tested.** RouteLLM (`lm-sys/RouteLLM`, README on `main`, fetched 2026-12-17): "reduce costs by up to
85% while maintaining 95% GPT-4 performance on MT Bench." What we can and cannot test of that claim:

- **we test the mechanism** — confidence-gated escalation at a pre-registered escalation budget — not their number;
- **the cost ratio is ours, measured**: no GPT-4, no third-party billing, so the 9.09× here is the wall-clock ratio
  between a 0.5B and a 7B on one CPU host, not a list-price ratio;
- **no preference-trained router**: RouteLLM's `mf`/`bert` routers need Arena data and an embedding API, so our
  routers are a rule and a logistic regression — the cheap end of the spectrum.

### Results (experiment #2)

n = 1,000 BANKING77 test items, one seed, greedy decoding, CPU only. **Every number below is copied from
[`results/table.md`](results/table.md)**, which `analyze_router.py` generates; the per-item evidence is in
`results/frontier.json`.

| condition | n | accuracy (95% paired bootstrap CI) | escalation | cost vs large-only | gap closed |
|---|---|---|---|---|---|
| A · small only (0.5B q4_k_m) | 1,000 | 19.0% (16.6–21.4) | 0% | 0.11× | — |
| B · large only (7B q4_k_m) | 1,000 | 60.2% (57.1–63.3) | 100% | 1.00× | 100% |
| C · rule router @20% budget | 1,000 | 28.6% (25.8–31.4) | 20.3% | 0.31× | 23% |
| D · random control @20% | 1,000 | 26.3% (draw mean 27.4 ± 0.7) | 20.3% | 0.31× | 18% |
| C · rule router @50% budget | 1,000 | 42.0% (38.9–45.0) | 46.1% | 0.57× | 56% |
| D · random control @50% | 1,000 | 37.8% (draw mean 38.0 ± 0.8) | 46.1% | 0.57× | 46% |
| E · learned router @20% | 1,000 | 28.5% (25.7–31.3) | 19.5% | 0.31× | 23% |
| E · learned router @50% | 1,000 | 42.7% (39.6–45.8) | 46.7% | 0.58× | 58% |

**What the numbers say**

- **The measured cost ratio is 9.09×**: 296 ms/item for the 0.5B against 2,689 ms/item for the 7B, same runtime,
  same host, same grammar. The pilot said 8.0×; the real run says 9.09× and that is the number used everywhere below.
- **Cost crosses 1.0× large-only at 89.0% escalation** (= 1 − small/large). Below that line the router is cheaper
  than the large model; above it, you may as well just run the large model.
- **At the 50% budget the router recovers 56% of the small→large gap (95% CI 51–61%) for 57% of large-only
  compute.** That is the useful regime: +23 points over the small model for just over half the compute.
- **The confidence signal does real, small work.** Against a random router at exactly the same escalation rate:
  +1.2 points at 20% (exact McNemar p = 0.065 — *not* significant) and **+4.0 points at 50% (p = 0.007)**, with
  the rule router ahead of the random control in 485/500 draws at 20% and **500/500 at 50%**. It is a real edge,
  and it is smaller than the design's 5-point bar at both budgets.
- **It never reaches the large model.** On the descriptive 10–90% curve the best the router does is 57.7% at 87.6%
  escalation — 0.99× large-only cost — still 2.5 points short of the large model's 60.2%. At the top of the curve
  the router is strictly dominated, which is the finding rather than a footnote.
- **A learned router buys nothing over the rule.** The logistic regression on small-model-only features is within
  0.7 points of the rule at both budgets (p = 1.0 at 20%, p = 0.23 at 50%): the confidence signal is the whole
  story, and the extra features add no measurable accuracy.
- **The mechanism transfers in shape, not in magnitude.** RouteLLM's headline is a large cost cut at ~95% quality
  retention. At this 9.09× self-hosted ratio, quality retention is roughly proportional to spend: 20% of the budget
  gets 23% of the gap, 50% gets 56%, 88% gets 94%, and 100% of the large model's accuracy costs ≥1× the large
  model. On this task and this pair, routing is a dial, not a free lunch.
- **Validation and determinism.** The cost model was checked against a real two-server router pass at both budgets:
  +7.9% and +3.2% against the warm measured mean (design requires ≤10%), with **identical predictions** to the
  analytical arm (0 differences in 1,000). Greedy decoding is deterministic: **200/200 identical predictions** on
  the 200-item re-run of both arms.

### What we can and cannot conclude from it

- **H1 (≥50% of the gap at ≤70% of the compute, at the 50% budget) holds**: 56% of the gap at 0.57× cost.
- **H2 (≥5 points over the random control) fails as written**: +4.0 points at 50%, +1.2 at 20%. The signal is real
  (p = 0.007) but smaller than the bar the design set. Reported, not rounded up.
- **The design's falsifier "C within 3 points of D at 50% with p > 0.05" did not trigger** (4.0 points, p = 0.007),
  but it is close enough that the honest reading is "small real edge", not "routing works".
- **This says nothing about RouteLLM's 85%/95% number.** Their ratio is a third-party list-price ratio between
  GPT-4-class and Mixtral-class models; ours is 9.09× measured on one CPU host between a 7B and a 0.5B. What
  transfers is the mechanism (confidence-gated escalation at a target escalation rate) and the tension at the top
  of the curve.
- **The extraction is the experiment.** A naive probability extraction (no whitespace filter, last duplicate wins)
  changes `p_stem` on **992 of 1,000** items, because the grammar-forced spelling of the first token carries the
  mask's logprob (~1e-5) and lands last in the list. That is the difference between a 0.71-confidence-AUC signal and
  noise; `router_features.py` and `tests/` pin the correct version, and each `results/expt2/meta-*.json` records how
  often it actually mattered (508 of 1,000 items had colliding token variants on the large arm).

### Method (experiment #2)

- **Data:** BANKING77 (PolyAI-LDN), CC BY 4.0 — 10,003 train / 3,080 test rows, 77 intents, exactly 40 test rows per
  intent. `csv` module only: 4 test rows contain embedded newlines (`wc -l` says 3,085) and 373 contain commas.
- **Evaluation set:** n = 1,000 drawn uniformly without replacement from the official test split, seed 42.
- **Calibration set:** 400 train rows, stratified 5 per intent (385) + 15 fill, seed 7. `TAU` and arm E's threshold
  are read off this split only — never off test data. That is RouteLLM's own calibration idea ("threshold calibrated
  to a target % of strong-model calls"), done at two pre-registered budgets: 20% and 50%.
- **Models:** `Qwen/Qwen2.5-0.5B-Instruct-GGUF` q4_k_m (small) and `Qwen/Qwen2.5-7B-Instruct-GGUF` q4_k_m (large,
  2 shards). Both Apache-2.0, both ungated.
- **Runtime:** llama.cpp **b13357** `llama-server`, `-t 16 -c 4096 -b 512 --no-warmup`, CPU only; greedy
  (`temperature 0`, `top_k 1`, `repeat_penalty 1.0`), `n_predict 10`, `n_probs 100`, `cache_prompt true`, and a GBNF
  grammar over the 77 normalised labels, so a reply is always a valid label (0% unparsed). The longest label needs 9
  tokens, so `n_predict 10` never truncates.
- **Arms:** A small-only · B large-only · C rule router (escalate when `p_stem < TAU` or `n_tok > 40`) · D random
  router at exactly C's escalation rate (500 draws, seed 42 — the control that proves the confidence signal does
  work) · E L2 logistic regression on small-model-only features.
- **Confidence extraction (the part that decides whether the arm is signal or noise):** take
  `completion_probabilities[0].top_logprobs`, keep only entries whose raw token starts with a space, key on
  `token.strip()`, take the **max** over duplicate keys, and never use the emitted token's own logprob. Under the
  grammar that logprob measures the mask, not the model: measured −6.8 to −14.9 (≈1e-6) while the same label's
  natural spelling scored 0.94. A last-wins dict dropped confidence AUC 0.731 → 0.564 on the pilot items.
  `python3 -m unittest discover -s tests` pins all three rules against a saved real completion fixture.
- **Machine:** AMD Ryzen 7 PRO 5850U, 16 threads, 26 GB RAM, no GPU. `results/run-expt2.json` records it, the flags
  and the seeds.

### Run it (experiment #2)

```bash
./fetch.sh                 # BANKING77 CSVs + both GGUF repos + llama.cpp b13357 (size-checked)
python3 router_bench.py --arm small --limit 20   # smoke test, ~15 s
python3 -m unittest discover -s tests            # the extraction tests
./run_expt2.sh calib       # calibration arms + dev gate (AUC >= 0.60) + taus.json
./run_expt2.sh main        # test arms, determinism re-run, end-to-end router, table
```

`./run_expt2.sh main` stops before doing anything expensive if the calibration gate fails. Arm E needs
`scikit-learn`; if the import fails the arm is dropped and the table says so rather than substituting another model.

### Files (experiment #2)

- `router_bench.py` — one `llama-server` per arm; per-item JSONL (`text, gold, pred, correct, p_stem, p_second,
  mass, p_stem_missing, n_tok, wall_s, prompt_n, predicted_n, decode_tok_s`); end-to-end router pass; determinism re-run
- `router_features.py` — the §4.1 extraction and its helpers (AUC, quantile, Wilson)
- `analyze_router.py` — dev gate, taus, arms C/D/E, paired bootstrap, exact McNemar → `results/frontier.json`,
  `results/table.md`
- `fetch.sh` — data + weights + runtime, with expected byte sizes
- `run_expt2.sh` — the whole pipeline in the design's order
- `results/expt2/` — per-item evidence, calibration output, `gate.json`, `taus.json`, `summary.json`
- `results/fig1-accuracy.png`, `results/fig2-frontier.png` — the two figures in the post; `results/frontier.json`
  is the curve behind fig2, and `python3 make_fig1.py` regenerates fig1 from the recorded counts
- `results/run-expt2.json` — machine, build, flags, seeds, stage wall times
- `tests/` — extraction unit tests and the captured completion fixture

### Limits (experiment #2)

- **No frontier-scale strong model and no third-party billing.** Our "large" arm is a 7B at Q4; the 8× cost ratio is
  measured on one host. Nothing here reproduces RouteLLM's 85%/95%; it tests whether the mechanism survives a
  self-hosted pair and a cheap router.
- **No preference-trained router.** A rule and a logistic regression are not what RouteLLM ships.
- **Single-stream, uncontended CPU inference.** No batching, no concurrency, no p99 under load.
- **BANKING77 is clean, short (p95 124 characters), single-intent, and has no out-of-scope class.** This experiment
  is silent on abstention, multi-intent tickets, and non-English traffic.
- **One machine, one build, one quantisation.** No GPU, no second runtime, no cross-hardware claim.
- **77-way classification is not an agent task.** A router that works here is not evidence about routing multi-turn
  tool-use requests.

## Licence

Code and results: MIT. CLINC150 is distributed under its own licence (research use) — check before
redistributing the data. BANKING77 is CC BY 4.0 (PolyAI-LDN). Model weights: Apache-2.0 (Qwen2.5).
