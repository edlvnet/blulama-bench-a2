# A2 experiment #2 — frontier table

Generated 2026-12-17T10:05:09+00:00 · n = 1000 BANKING77 test items (seed 42) · CPU only, llama.cpp b13357 · Qwen2.5-0.5B vs 7B, both q4_k_m

Every number in this file is produced by `analyze_router.py`; the article copies from here and never retypes.

## Main table

| arm | n | accuracy (95% bootstrap CI) | gap closed | escalation | CPU-s / 1k | cost ×B | p50 / p95 ms |
|---|---|---|---|---|---|---|---|
| A | 1000 | 19.0% (16.6%–21.4%) | 0% | 0.0% | 295.8 | 0.11× | 277 / 441 |
| B | 1000 | 60.2% (57.1%–63.3%) | 100% | 100.0% | 2688.6 | 1.00× | 2516 / 4262 |
| C@0.20 | 1000 | 28.6% (25.8%–31.4%) | 23% | 20.3% | 841.6 | 0.31× | 305 / 3400 |
| D@0.20 | 1000 | 26.3% (23.6%–29.0%) | 18% | 20.3% | 841.6 | 0.31× | 305 / 3206 |
| C@0.50 | 1000 | 42.0% (38.9%–45.0%) | 56% | 46.1% | 1535.2 | 0.57× | 398 / 4332 |
| D@0.50 | 1000 | 37.8% (34.8%–40.8%) | 46% | 46.1% | 1535.2 | 0.57× | 399 / 3927 |
| E@0.20 | 1000 | 28.5% (25.7%–31.3%) | 23% | 19.5% | 820.0 | 0.31× | 303 / 3332 |
| E@0.50 | 1000 | 42.7% (39.6%–45.8%) | 58% | 46.7% | 1551.3 | 0.58× | 411 / 4265 |

Arm A = 0.5B only, B = 7B only, C = rule router (p_stem < tau or n_tok > 40), D = random router at exactly C's escalation rate, E = L2 logistic regression on small-model-only features. `@0.20` / `@0.50` are the two pre-registered escalation budgets; taus come from the 400-row calibration split (seed 7), never from test data.

## Exact McNemar

| comparison | b (first right, second wrong) | c | exact p |
|---|---|---|---|
| C@0.20 vs D@0.20 | 83 | 60 | 0.0654 |
| C@0.20 vs B | 18 | 334 | 1.59e-76 |
| E@0.20 vs C@0.20 | 29 | 30 | 1 |
| E@0.20 vs D@0.20 | 80 | 58 | 0.0735 |
| C@0.50 vs D@0.50 | 137 | 95 | 0.00698 |
| C@0.50 vs B | 16 | 198 | 4.3e-41 |
| E@0.50 vs C@0.50 | 16 | 9 | 0.23 |
| E@0.50 vs D@0.50 | 142 | 93 | 0.00168 |

## Economics

- measured small-model mean: **296 ms/item**; large: **2689 ms/item**; cost ratio large/small = **9.09×**
- cost crosses 1.0× large-only at escalation rate **89.0%** (= 1 − small/large on this host)
- at 20% escalation: accuracy **28.6%**, cost **0.31× large-only**, gap closed **23%**, +1.2 pts vs random control, +9.6 pts vs small-only
- at 50% escalation: accuracy **42.0%**, cost **0.57× large-only**, gap closed **56%**, +4.0 pts vs random control, +23.0 pts vs small-only
- the router never reaches large-only accuracy anywhere on the 0.10–0.90 curve

## Descriptive curve (not pre-registered)

| target escalation | realised | tau | accuracy | gap closed | cost ×B |
|---|---|---|---|---|---|
| 10% | 11.0% | 0.0193 | 24.2% | 13% | 0.22× |
| 20% | 20.3% | 0.0457 | 28.6% | 23% | 0.31× |
| 30% | 28.3% | 0.0914 | 33.2% | 34% | 0.39× |
| 40% | 35.8% | 0.1450 | 36.5% | 42% | 0.47× |
| 50% | 46.1% | 0.2144 | 42.0% | 56% | 0.57× |
| 60% | 56.3% | 0.3267 | 47.1% | 68% | 0.67× |
| 70% | 65.4% | 0.4383 | 51.1% | 78% | 0.76× |
| 80% | 78.2% | 0.6265 | 55.6% | 89% | 0.89× |
| 90% | 87.6% | 0.7732 | 57.7% | 94% | 0.99× |

## End-to-end router validation (design §5: cost model within 10%)

The cost model is `small_mean + rate x large_mean`. It is checked against a real two-server pass, comparing warm means (first 3 samples of each server start excluded, as everywhere else in this file); the all-samples mean is shown too, because it carries the one cold small call and one cold large call.

| budget | n | escalation (measured) | mean wall, warm | mean wall, all | cost model | rel. diff (warm) | accuracy measured vs model |
|---|---|---|---|---|---|---|---|
| 0.20 | 1000 | 20.3% | 908 ms | 940 ms | 842 ms | +7.9% (within 10%) | 28.6% vs 28.6% (+0.0000) |
| 0.50 | 1000 | 46.1% | 1584 ms | 1612 ms | 1535 ms | +3.2% (within 10%) | 42.0% vs 42.0% (+0.0000) |

## Determinism assertion (greedy decoding)

- small arm: 200/200 identical predictions on the 200-item re-run (100.0%)
- large arm: 200/200 identical predictions on the 200-item re-run (100.0%)

## Dev gate (calibration split, 400 train rows, seed 7)

- confidence AUC (p_stem → correct) = **0.712** (gate ≥ 0.60: PASS) · small-arm accuracy on calibration 18.0% · p_stem missing on 0.5% of items
- tau at 20% = 0.0457 (realised 20.0%), at 50% = 0.2144 (realised 50.0%)

## Notes on the arms

- D rows show draw #1 of 500 (seed 42); the draw-to-draw accuracy distribution is 27.4% ± 0.7% at 20% and 38.0% ± 0.8% at 50%. C beats D in 485/500 draws at 20% and 500/500 at 50%.
- E model: standardised coefficients {'p_stem': -0.751, 'p_second': -0.085, 'mass': -0.062, 'p_stem_missing': -0.474, 'n_tok': -0.326, 'n_chars': 0.47, 'n_words': -0.083}, intercept 1.704, calibration AUC 0.742 over features ['p_stem', 'p_second', 'mass', 'p_stem_missing', 'n_tok', 'n_chars', 'n_words'].
- bootstrap: 10000 paired resamples over items, seed 42, percentile intervals; the same resampled indices are used for every arm, so the CIs are comparable and the gap-closed CI is paired.

