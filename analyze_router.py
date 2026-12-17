#!/usr/bin/env python3
"""A2 experiment #2 — scoring (design §5). No prose scoring anywhere: numbers, then a table.

Reads the per-item JSONL written by router_bench.py and produces exactly two
deliverables at the repo root of results/:

    results/frontier.json   every item, every arm's prediction, all summary numbers
    results/table.md        the main table, copied into the article verbatim

Statistics, as pre-registered in the design:
  * accuracy = mean(pred == gold), exact string match after normalisation;
  * escalation rate = fraction of items sent to the 7B;
  * CPU-seconds per 1,000 = 1000 x mean per-sample wall for the calls an arm
    actually makes (for C/D/E: small_mean + rate x large_mean);
  * cost multiple = that / arm B's figure;
  * gap closed = (acc_C - acc_A) / (acc_B - acc_A);
  * latency p50/p95 from per-item wall, excluding the first 3 samples after each
    server start (cold prefix cache is ~8x slower — measured);
  * paired bootstrap over items, 10,000 resamples, seed 42, same resampled item
    indices for every arm;
  * exact two-sided McNemar (binomial on discordant pairs) for C vs D, C vs B, E vs C.

Phases
------
    python3 analyze_router.py --calibration   # dev gate (AUC >= 0.60) + taus.json
    python3 analyze_router.py                 # the full table (needs the test runs)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from fractions import Fraction

from router_features import auc, quantile, wilson

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results/expt2")
RESULTS = os.path.join(ROOT, "results")
BUDGETS = (0.20, 0.50)
CURVE = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
LENGTH_RULE = 40
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 42
RANDOM_DRAWS = 500
GATE_AUC_MIN = 0.60


# ----------------------------------------------------------------------- loading


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        raise SystemExit(f"missing {path} — run router_bench.py for that arm first")
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_json(path: str):
    with open(path) as fh:
        return json.load(fh)


def server_starts(tag: str) -> list[int]:
    path = os.path.join(RES, f"meta-{tag}.json")
    if not os.path.exists(path):
        return [1]
    return load_json(path).get("server_starts") or [1]


def warm_positions(tag: str, n: int, skip: int = 3) -> set[int]:
    """1-based positions excluded from latency stats: the first `skip` samples per server start."""
    bad = set()
    for start in server_starts(tag):
        for k in range(skip):
            if 1 <= start + k <= n:
                bad.add(start + k)
    return bad


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def pct(xs, q):
    return quantile(xs, q)


# ------------------------------------------------------------------ calibration


def solve_tau(p_stems: list[float], n_toks: list[int], target: float,
              length_rule: int = LENGTH_RULE) -> dict:
    """Empirical quantile of p_stem giving the target escalation rate on the calibration split.

    The rule is ``escalate = p_stem < tau or n_tok > length_rule``. Items already caught
    by the length rule escalate at any tau, so tau is read off the remaining items:
    ``F(tau) = (target - L) / (1 - L)`` with L the length-rule fraction. If the length
    rule alone already exceeds the budget, tau is 0 and the realised rate is L — reported,
    not hidden.
    """
    n = len(p_stems)
    flagged = [i for i in range(n) if n_toks[i] > length_rule]
    L = len(flagged) / n if n else 0.0
    rest = [p_stems[i] for i in range(n) if n_toks[i] <= length_rule]
    if target <= L or not rest:
        tau = 0.0
    else:
        f = (target - L) / (1.0 - L)
        tau = quantile(rest, min(1.0, max(0.0, f))) + 1e-12
    rate = sum(1 for i in range(n) if p_stems[i] < tau or n_toks[i] > length_rule) / n
    return {"tau": tau, "target": target, "realised_calibration_rate": rate,
            "length_rule_fraction": L}


def calibration_report() -> dict:
    small = load_jsonl(os.path.join(RES, "items-small-calib.jsonl"))
    pos = [r["p_stem"] for r in small if r["correct"]]
    neg = [r["p_stem"] for r in small if not r["correct"]]
    a = auc(pos, neg)
    report = {
        "n": len(small),
        "acc_small": mean([1.0 if r["correct"] else 0.0 for r in small]),
        "n_correct": len(pos), "n_wrong": len(neg),
        "auc_p_stem": a,
        "auc_gate_min": GATE_AUC_MIN,
        "gate_pass": bool(a is not None and a >= GATE_AUC_MIN),
        "p_stem_missing_rate": mean([1.0 if r["p_stem_missing"] else 0.0 for r in small]),
        "median_p_stem_correct": quantile(pos, 0.5) if pos else None,
        "median_p_stem_wrong": quantile(neg, 0.5) if neg else None,
    }
    p_stems = [r["p_stem"] for r in small]
    n_toks = [r["n_tok"] for r in small]
    taus = {}
    for b in BUDGETS:
        taus[f"{b:.2f}"] = solve_tau(p_stems, n_toks, b)
    # descriptive curve thresholds, same calibration, labelled descriptive only
    curve = {f"{b:.2f}": solve_tau(p_stems, n_toks, b) for b in CURVE if b not in BUDGETS}
    report["taus"] = taus
    report["curve_taus_descriptive"] = curve
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "gate.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    with open(os.path.join(RES, "taus.json"), "w") as fh:
        json.dump({**taus, **curve}, fh, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in
                      ("curve_taus_descriptive",)}, indent=1))
    print("curve taus (descriptive only):",
          {k: round(v["tau"], 4) for k, v in curve.items()})
    return report


# -------------------------------------------------------------------- features E


def features_e(row: dict) -> list[float]:
    """Decision-time features for arm E: the small model's own output plus cheap text shape.

    No large-model information is available at decision time, by construction.
    """
    text = row["text"]
    return [
        row["p_stem"],
        row["p_second"],
        row["mass"],
        1.0 if row["p_stem_missing"] else 0.0,
        float(row["n_tok"]),
        float(len(text)),
        float(len(text.split())),
    ]


FEATURE_NAMES = ["p_stem", "p_second", "mass", "p_stem_missing", "n_tok", "n_chars", "n_words"]


def fit_arm_e(calib_rows: list[dict]):
    """L2 logistic regression predicting 'the 0.5B is wrong', fit on the calibration split only.

    Returns (summary, predictor) where predictor maps a list of item rows to p(wrong).
    If scikit-learn is missing the arm is dropped and the reason is reported — never
    substituted with a different model.
    """
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
    except Exception as exc:  # noqa: BLE001 - reported, never silently substituted
        print(f"!! arm E dropped: scikit-learn unavailable ({exc})", file=sys.stderr)
        return {"available": False, "error": str(exc)}, None

    X = [features_e(r) for r in calib_rows]
    y = [0 if r["correct"] else 1 for r in calib_rows]
    if len(set(y)) < 2:
        return {"available": False, "error": "calibration split has a single class"}, None
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(scaler.transform(X), y)
    p_wrong_calib = [float(p) for p in clf.predict_proba(scaler.transform(X))[:, 1]]
    summary = {
        "available": True,
        "coef_standardised": {name: round(float(c), 3) for name, c in zip(FEATURE_NAMES, clf.coef_[0])},
        "intercept": round(float(clf.intercept_[0]), 3),
        "features": FEATURE_NAMES, "n_train": len(X),
        "calib_auc": auc([p for p, yy in zip(p_wrong_calib, y) if yy == 1],
                         [p for p, yy in zip(p_wrong_calib, y) if yy == 0]),
        "calib_escalation_note": "threshold read off these same calibration probabilities",
    }

    def predict(rows: list[dict]) -> list[float]:
        Xr = [features_e(r) for r in rows]
        return [float(p) for p in clf.predict_proba(scaler.transform(Xr))[:, 1]]

    return summary, (predict, p_wrong_calib)


# ----------------------------------------------------------------------- testing


def exact_mcnemar(pred_x: list[bool], pred_y: list[bool]) -> dict:
    """Exact two-sided McNemar: binomial test on the discordant pairs, no chi-square approximation."""
    b = sum(1 for x, y in zip(pred_x, pred_y) if x and not y)   # x right, y wrong
    c = sum(1 for x, y in zip(pred_x, pred_y) if y and not x)   # x wrong, y right
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "p_exact": 1.0}
    k = min(b, c)
    tail = Fraction(sum(math.comb(n, i) for i in range(k + 1)), 2 ** n)
    p = min(Fraction(1), 2 * tail)
    return {"b": b, "c": c, "p_exact": float(p)}


def bootstrap_ci(vectors: dict[str, list[float]], gap: tuple[str, str, str] | None = None,
                 draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED) -> dict:
    """Paired bootstrap over items: identical resampled indices for every arm."""
    import random
    rng = random.Random(seed)
    names = list(vectors)
    n = len(vectors[names[0]])
    idx = list(range(n))
    accs = {k: [] for k in names}
    gaps = []
    for _ in range(draws):
        sample = rng.choices(idx, k=n)
        for k in names:
            v = vectors[k]
            accs[k].append(sum(map(v.__getitem__, sample)) / n)
        if gap:
            x, y, z = gap
            ax = sum(map(vectors[x].__getitem__, sample)) / n
            ay = sum(map(vectors[y].__getitem__, sample)) / n
            az = sum(map(vectors[z].__getitem__, sample)) / n
            denom = az - ay
            gaps.append((ax - ay) / denom if denom else 0.0)
    out = {k: {"lo": quantile(v, 0.025), "hi": quantile(v, 0.975)} for k, v in accs.items()}
    if gap:
        out["gap_closed"] = {"lo": quantile(gaps, 0.025), "hi": quantile(gaps, 0.975)}
    return out


def join_items(items: list[dict], small: list[dict], large: list[dict]) -> list[dict]:
    by_small = {r["text"]: r for r in small}
    by_large = {r["text"]: r for r in large}
    rows = []
    for it in items:
        s = by_small.get(it["text"])
        l = by_large.get(it["text"])
        if s is None or l is None:
            raise SystemExit(f"item not found in both arms: {it['text'][:60]!r}")
        rows.append({"i": it["i"], "text": it["text"], "gold": it["gold"], "small": s, "large": l})
    if len(rows) != len(items):
        raise SystemExit("duplicate item texts in the joined set")
    return rows


def latency_stats(small_rows, large_rows, small_tag, large_tag) -> dict:
    """p50/p95 per arm, excluding the first 3 samples after each server start."""
    def stats(rows, tag):
        bad = warm_positions(tag, len(rows))
        walls = [r["wall_s"] for pos, r in enumerate(rows, 1) if pos not in bad]
        return {"p50": pct(walls, 0.5), "p95": pct(walls, 0.95), "mean": mean(walls),
                "n": len(walls), "excluded": len(rows) - len(walls)}
    return {"small": stats(small_rows, small_tag), "large": stats(large_rows, large_tag)}


def arm_latency(rows_walls: list[float]) -> dict:
    return {"p50": pct(rows_walls, 0.5), "p95": pct(rows_walls, 0.95), "mean": mean(rows_walls)}


def evaluate(limit: int | None = None, small_tag: str = "small", large_tag: str = "large",
             write: bool = True) -> dict:
    items = load_json(os.path.join(RES, "items-test.json"))
    small = load_jsonl(os.path.join(RES, f"items-{small_tag}.jsonl"))
    large = load_jsonl(os.path.join(RES, f"items-{large_tag}.jsonl"))
    n = min(len(items), len(small), len(large))
    items = items[:n]
    small, large = small[:n], large[:n]
    joined = join_items(items, small, large)
    n = len(joined)

    gate = load_json(os.path.join(RES, "gate.json"))
    taus = load_json(os.path.join(RES, "taus.json"))

    lat = latency_stats(small, large, small_tag, large_tag)
    small_mean, large_mean = lat["small"]["mean"], lat["large"]["mean"]
    ratio = large_mean / small_mean

    gold = [r["gold"] for r in joined]
    pred_a = [r["small"]["pred"] for r in joined]
    pred_b = [r["large"]["pred"] for r in joined]
    corr_a = [1.0 if p == g else 0.0 for p, g in zip(pred_a, gold)]
    corr_b = [1.0 if p == g else 0.0 for p, g in zip(pred_b, gold)]
    acc_a, acc_b = mean(corr_a), mean(corr_b)

    # ---- arm E, fit on the calibration split only (no test data touches the fit)
    calib_rows = load_jsonl(os.path.join(RES, "items-small-calib.jsonl"))
    model_e, e_pred = fit_arm_e(calib_rows)
    p_wrong_calib = e_pred[1] if e_pred else None
    arms: dict[str, dict] = {}
    vectors: dict[str, list[float]] = {"A": corr_a, "B": corr_b}

    def add_arm(name, preds, esc_flags, extra_latency=None):
        corr = [1.0 if p == g else 0.0 for p, g in zip(preds, gold)]
        rate = mean([1.0 if e else 0.0 for e in esc_flags])
        cost = (small_mean + rate * large_mean) * 1000
        walls = extra_latency if extra_latency is not None else [
            r["small"]["wall_s"] + (r["large"]["wall_s"] if e else 0.0)
            for r, e in zip(joined, esc_flags)]
        arms[name] = {
            "n": n, "accuracy": mean(corr), "escalation_rate": rate,
            "cpu_s_per_1k": cost, "cost_multiple": cost / (large_mean * 1000),
            "gap_closed": (mean(corr) - acc_a) / (acc_b - acc_a) if acc_b != acc_a else None,
            "latency_ms": {k: v * 1000 for k, v in arm_latency(walls).items()},
            "correct": corr,
        }
        vectors[name] = corr

    # A and B: pure arms
    for name, corr in (("A", corr_a), ("B", corr_b)):
        cost = small_mean * 1000 if name == "A" else large_mean * 1000
        walls = [r["small"]["wall_s"] if name == "A" else r["large"]["wall_s"] for r in joined]
        arms[name] = {
            "n": n, "accuracy": mean(corr), "escalation_rate": 0.0 if name == "A" else 1.0,
            "cpu_s_per_1k": cost, "cost_multiple": cost / (large_mean * 1000),
            "gap_closed": (mean(corr) - acc_a) / (acc_b - acc_a) if acc_b != acc_a else None,
            "latency_ms": {k: v * 1000 for k, v in arm_latency(walls).items()},
            "correct": corr,
        }

    # C at the pre-registered budgets
    for b in BUDGETS:
        tau = taus[f"{b:.2f}"]["tau"]
        esc = [(r["small"]["p_stem"] < tau) or (r["small"]["n_tok"] > LENGTH_RULE) for r in joined]
        preds = [r["large"]["pred"] if e else r["small"]["pred"] for r, e in zip(joined, esc)]
        add_arm(f"C@{b:.2f}", preds, esc)

    # D: random control at exactly C's escalation rate, 500 draws
    import random
    rng = random.Random(BOOTSTRAP_SEED)
    for b in BUDGETS:
        cesc = [e for e in ([
            (r["small"]["p_stem"] < taus[f"{b:.2f}"]["tau"]) or (r["small"]["n_tok"] > LENGTH_RULE)
            for r in joined])]
        k = sum(1 for e in cesc if e)
        draws, accs = [], []
        for _ in range(RANDOM_DRAWS):
            picks = set(rng.sample(range(n), k))
            preds = [r["large"]["pred"] if i in picks else r["small"]["pred"] for i, r in enumerate(joined)]
            corr = [1.0 if p == g else 0.0 for p, g in zip(preds, gold)]
            draws.append((preds, corr, [i in picks for i in range(n)]))
            accs.append(mean(corr))
        primary = draws[0]
        add_arm(f"D@{b:.2f}", primary[0], primary[2])
        arms[f"D@{b:.2f}"]["draw_mean_accuracy"] = mean(accs)
        arms[f"D@{b:.2f}"]["draw_sd_accuracy"] = (sum((x - mean(accs)) ** 2 for x in accs) / len(accs)) ** 0.5
        arms[f"D@{b:.2f}"]["draw_note"] = (f"{RANDOM_DRAWS} draws, seed {BOOTSTRAP_SEED}; row shows draw #1 "
                                           f"(the paired McNemar partner), draw distribution reported "
                                           f"separately")
        arms[f"D@{b:.2f}"]["n_draws_below_C"] = sum(
            1 for a in accs if a < arms[f"C@{b:.2f}"]["accuracy"])

    # E at the same budgets, threshold from the calibration split
    if model_e.get("available"):
        p_wrong_test = e_pred[0]([r["small"] for r in joined])
        for b in BUDGETS:
            tau_e = quantile(p_wrong_calib, 1.0 - b) + 1e-12
            esc = [p > tau_e for p in p_wrong_test]
            preds = [r["large"]["pred"] if e else r["small"]["pred"] for r, e in zip(joined, esc)]
            add_arm(f"E@{b:.2f}", preds, esc)
            arms[f"E@{b:.2f}"]["tau_p_wrong"] = tau_e
        arms["E_model"] = {"available": True, **{k: v for k, v in model_e.items() if k != "available"}}
    else:
        arms["E_model"] = {"available": False, "error": model_e.get("error")}

    # ---- bootstrap CIs (paired, same resampled indices for every arm)
    ordered = ["A", "B"] + [f"{x}@{b:.2f}" for b in BUDGETS for x in ("C", "D")]
    if model_e.get("available"):
        ordered += [f"E@{b:.2f}" for b in BUDGETS]
    ci = bootstrap_ci({k: vectors[k] for k in ordered}, gap=("C@0.50", "A", "B"))
    for k in ordered:
        arms[k]["ci95"] = [ci[k]["lo"], ci[k]["hi"]]
        arms[k]["wilson95"] = list(wilson(arms[k]["accuracy"], n))
    gap_ci95 = [ci["gap_closed"]["lo"], ci["gap_closed"]["hi"]]

    # ---- exact McNemar: C vs D, C vs B, E vs C
    mcnemar = {}
    for b in BUDGETS:
        ck, dk = f"C@{b:.2f}", f"D@{b:.2f}"
        mcnemar[f"{ck} vs {dk}"] = exact_mcnemar(
            [bool(x) for x in vectors[ck]], [bool(x) for x in vectors[dk]])
        mcnemar[f"{ck} vs B"] = exact_mcnemar([bool(x) for x in vectors[ck]], [bool(x) for x in corr_b])
        if model_e.get("available"):
            ek = f"E@{b:.2f}"
            mcnemar[f"{ek} vs {ck}"] = exact_mcnemar(
                [bool(x) for x in vectors[ek]], [bool(x) for x in vectors[ck]])
            mcnemar[f"{ek} vs {dk}"] = exact_mcnemar(
                [bool(x) for x in vectors[ek]], [bool(x) for x in vectors[dk]])

    # ---- descriptive curve (labelled descriptive: only 0.20 and 0.50 were pre-registered)
    curve = []
    for b in CURVE:
        tau = taus[f"{b:.2f}"]["tau"]
        esc = [(r["small"]["p_stem"] < tau) or (r["small"]["n_tok"] > LENGTH_RULE) for r in joined]
        preds = [r["large"]["pred"] if e else r["small"]["pred"] for r, e in zip(joined, esc)]
        acc = mean([1.0 if p == g else 0.0 for p, g in zip(preds, gold)])
        rate = mean([1.0 if e else 0.0 for e in esc])
        curve.append({"target": b, "tau": tau, "escalation_rate": rate, "accuracy": acc,
                      "cost_multiple": (small_mean + rate * large_mean) / large_mean,
                      "gap_closed": (acc - acc_a) / (acc_b - acc_a) if acc_b != acc_a else None})

    # ---- end-to-end router validation vs the cost model (design §5: within 10%)
    # The cost model is built from warm per-item means (first 3 samples of each server start
    # excluded, per §5), so the e2e pass is compared the same way: the raw mean includes one
    # cold small call and one cold large call and would double-count model load.
    e2e = {}
    for b in BUDGETS:
        path = os.path.join(RES, f"meta-router{int(b*100)}.json")
        if not os.path.exists(path):
            continue
        m = load_json(path)
        trace_name = m.get("trace") or f"items-router{int(b*100)}-trace.jsonl"
        trace_path = os.path.join(RES, trace_name)
        warm = None
        if os.path.exists(trace_path):
            walls = [r["wall_small_s"] + r["wall_large_s"] for r in load_jsonl(trace_path)]
            warm = walls[3:] if len(walls) > 3 else walls
        predicted = small_mean + m["escalation_rate"] * large_mean
        measured_raw = m["mean_wall_s"]
        measured = mean(warm) if warm else measured_raw
        e2e[f"{b:.2f}"] = {
            "n": m["n"], "escalation_rate_measured": m["escalation_rate"],
            "mean_wall_measured_s": measured, "mean_wall_measured_raw_s": measured_raw,
            "mean_wall_predicted_s": predicted,
            "rel_diff": (measured - predicted) / predicted if predicted else None,
            "rel_diff_raw": (measured_raw - predicted) / predicted if predicted else None,
            "within_10pct": abs(measured - predicted) <= 0.10 * predicted,
            "warm_n": len(warm) if warm else None,
            "accuracy_measured": m["acc"], "model_accuracy": arms[f"C@{b:.2f}"]["accuracy"],
            "acc_diff": m["acc"] - arms[f"C@{b:.2f}"]["accuracy"],
        }

    # ---- determinism: 200-row re-run of both arms vs the main run
    det = {}
    for arm_name, main_rows in (("small", small), ("large", large)):
        det_path = os.path.join(RES, f"items-{arm_name}-det.jsonl")
        if not os.path.exists(det_path):
            continue
        det_rows = load_jsonl(det_path)
        k = min(len(det_rows), len(main_rows))
        same = sum(1 for i in range(k) if det_rows[i]["pred"] == main_rows[i]["pred"])
        det[arm_name] = {"n": k, "identical": same, "agree_rate": same / k if k else None,
                         "mismatches": [
                             {"text": det_rows[i]["text"], "main": main_rows[i]["pred"],
                              "rerun": det_rows[i]["pred"]}
                             for i in range(k) if det_rows[i]["pred"] != main_rows[i]["pred"]][:5]}

    # ---- headline economics
    crossover_rate = 1.0 - small_mean / large_mean
    at_b: list[dict] = []
    for b in BUDGETS:
        c = arms[f"C@{b:.2f}"]
        at_b.append({"budget": b, "accuracy": c["accuracy"], "escalation": c["escalation_rate"],
                     "cost_multiple": c["cost_multiple"], "gap_closed": c["gap_closed"],
                     "delta_vs_D_pts": 100 * (c["accuracy"] - arms[f"D@{b:.2f}"]["draw_mean_accuracy"]),
                     "delta_vs_A_pts": 100 * (c["accuracy"] - acc_a)})
    reach = next((row for row in curve if row["accuracy"] >= acc_b), None)
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n": n,
        "small_arm": small_tag, "large_arm": large_tag,
        "cost": {"small_mean_s": small_mean, "large_mean_s": large_mean, "ratio_large_over_small": ratio,
                 "crossover_escalation_rate": crossover_rate,
                 "note": "cost model: small_mean + rate x large_mean; validated against a measured "
                         "end-to-end pass in `e2e`"},
        "latency_excluded_cold_samples": {k: lat[k]["excluded"] for k in lat},
        "arms": {k: {kk: vv for kk, vv in v.items() if kk != "correct"} for k, v in arms.items()},
        "mcnemar": mcnemar,
        "gap_closed_ci95": gap_ci95,
        "at_budget": at_b,
        "curve_descriptive": curve,
        "reaches_large_accuracy_at": reach,
        "e2e_validation": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                               for kk, vv in v.items()} for k, v in e2e.items()},
        "determinism": det,
        "gate": {k: v for k, v in gate.items() if k != "curve_taus_descriptive"},
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "method": "paired percentile"},
        "mcnemar_note": "exact two-sided binomial on discordant pairs; b = first arm right & second wrong",
    }

    if write:
        os.makedirs(RESULTS, exist_ok=True)
        item_rows = []
        for pos, r in enumerate(joined):
            rec = {
                "i": r["i"], "text": r["text"], "gold": r["gold"],
                "small_pred": r["small"]["pred"], "large_pred": r["large"]["pred"],
                "correct_A": bool(corr_a[pos]), "correct_B": bool(corr_b[pos]),
                "p_stem": r["small"]["p_stem"], "p_second": r["small"]["p_second"],
                "mass": r["small"]["mass"], "p_stem_missing": r["small"]["p_stem_missing"],
                "n_tok": r["small"]["n_tok"],
                "wall_small_s": r["small"]["wall_s"], "wall_large_s": r["large"]["wall_s"],
            }
            for b in BUDGETS:
                key = f"{b:.2f}".replace(".", "")
                esc = (r["small"]["p_stem"] < taus[f"{b:.2f}"]["tau"]) or (r["small"]["n_tok"] > LENGTH_RULE)
                rec[f"esc_{key}"] = bool(esc)
                rec[f"correct_C_{key}"] = bool(vectors[f"C@{b:.2f}"][pos])
                if model_e.get("available"):
                    rec[f"correct_E_{key}"] = bool(vectors[f"E@{b:.2f}"][pos])
            item_rows.append(rec)
        frontier = {"meta": summary, "items": item_rows}
        with open(os.path.join(RESULTS, "frontier.json"), "w") as fh:
            json.dump(frontier, fh, indent=1)
        with open(os.path.join(RESULTS, "table.md"), "w") as fh:
            fh.write(render_table(summary, arms, ordered))
        with open(os.path.join(RES, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=1)
        write_run_json(summary)
    return summary


def write_run_json(summary: dict) -> None:
    """results/run-expt2.json — machine, build, flags, seed, stage wall times (same shape as #1).

    Experiment #1 owns results/run.json; this writes a sibling file so the published
    first piece keeps the exact evidence it cites.
    """
    from router_bench import DECODE, MODELS, SERVER_FLAGS, host_info

    def meta(tag):
        path = os.path.join(RES, f"meta-{tag}.json")
        return load_json(path) if os.path.exists(path) else {}

    stages = {}
    for tag in ("small-calib", "large-calib", "small", "large", "small-det", "large-det",
                "router20", "router50"):
        m = meta(tag)
        if m.get("wall_s"):
            stages[tag] = round(m["wall_s"] / 60, 2)

    pkgs = {}
    for name in ("sklearn", "numpy", "scipy"):
        try:
            mod = __import__(name)
            pkgs[name] = getattr(mod, "__version__", "?")
        except Exception:  # noqa: BLE001
            pkgs[name] = None

    base = meta("small") or meta("small-calib") or {}
    run = {
        "experiment": "A2 #2 — small model + router vs one large model (BANKING77, CPU)",
        "generated_utc": summary["generated_utc"],
        "machine": host_info(),
        "llama_cpp": "b13357 (CPU build)",
        "models": MODELS,
        "server_flags": SERVER_FLAGS,
        "decode": DECODE,
        "grammar": "GBNF over the 77 normalised BANKING77 labels (0% unparsed)",
        "prompt": base.get("prompt_template"),
        "dataset": {
            "name": "BANKING77 (PolyAI-LDN)", "licence": "CC BY 4.0",
            "rows": "10,003 train / 3,080 test / 77 intents",
            "urls": [
                "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
                "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
            ],
        },
        "seeds": {"test_sample": 42, "calibration_split": 7, "bootstrap": BOOTSTRAP_SEED,
                  "random_control": BOOTSTRAP_SEED},
        "n": {"test": summary["n"], "calibration": summary["gate"]["n"],
              "determinism_rerun": 200, "random_control_draws": RANDOM_DRAWS,
              "bootstrap_resamples": BOOTSTRAP_DRAWS},
        "length_rule_n_tok_gt": LENGTH_RULE,
        "budgets_preregistered": list(BUDGETS),
        "stage_wall_minutes": stages,
        "total_wall_minutes": round(sum(stages.values()), 1),
        "python": {"version": sys.version.split()[0], "packages": pkgs},
        "cost_usd": 0.0,
        "cost_note": "own hardware, no rental; timings measured on the host above",
    }
    with open(os.path.join(RESULTS, "run-expt2.json"), "w") as fh:
        json.dump(run, fh, indent=1)


# ------------------------------------------------------------------------ output


def fmt_pct(x, nd=1):
    if abs(x) < 1e-12:
        x = 0.0
    return f"{100*x:.{nd}f}%"


def render_table(s: dict, arms: dict, ordered: list[str]) -> str:
    cost = s["cost"]
    L = []
    L.append("# A2 experiment #2 — frontier table\n")
    L.append(f"Generated {s['generated_utc']} · n = {s['n']} BANKING77 test items (seed 42) · "
             f"CPU only, llama.cpp b13357 · Qwen2.5-0.5B vs 7B, both q4_k_m\n")
    L.append("Every number in this file is produced by `analyze_router.py`; the article copies "
             "from here and never retypes.\n")
    L.append("## Main table\n")
    L.append("| arm | n | accuracy (95% bootstrap CI) | gap closed | escalation | CPU-s / 1k | cost ×B | p50 / p95 ms |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k in ordered:
        a = arms[k]
        ci = a.get("ci95") or [a["accuracy"], a["accuracy"]]
        gc = "—" if a.get("gap_closed") is None else fmt_pct(a["gap_closed"], 0)
        lat = a["latency_ms"]
        L.append(f"| {k} | {a['n']} | {fmt_pct(a['accuracy'])} "
                 f"({fmt_pct(ci[0])}–{fmt_pct(ci[1])}) | {gc} | {fmt_pct(a['escalation_rate'])} | "
                 f"{a['cpu_s_per_1k']:.1f} | {a['cost_multiple']:.2f}× | "
                 f"{lat['p50']:.0f} / {lat['p95']:.0f} |")
    L.append("")
    L.append("Arm A = 0.5B only, B = 7B only, C = rule router (p_stem < tau or n_tok > 40), "
             "D = random router at exactly C's escalation rate, E = L2 logistic regression on "
             "small-model-only features. `@0.20` / `@0.50` are the two pre-registered escalation "
             "budgets; taus come from the 400-row calibration split (seed 7), never from test data.")
    L.append("")
    L.append("## Exact McNemar\n")
    L.append("| comparison | b (first right, second wrong) | c | exact p |")
    L.append("|---|---|---|---|")
    for k, v in s["mcnemar"].items():
        L.append(f"| {k} | {v['b']} | {v['c']} | {v['p_exact']:.3g} |")
    L.append("")
    L.append("## Economics\n")
    L.append(f"- measured small-model mean: **{cost['small_mean_s']*1000:.0f} ms/item**; "
             f"large: **{cost['large_mean_s']*1000:.0f} ms/item**; "
             f"cost ratio large/small = **{cost['ratio_large_over_small']:.2f}×**")
    L.append(f"- cost crosses 1.0× large-only at escalation rate **{fmt_pct(cost['crossover_escalation_rate'])}** "
             f"(= 1 − small/large on this host)")
    for row in s["at_budget"]:
        L.append(f"- at {fmt_pct(row['budget'],0)} escalation: accuracy **{fmt_pct(row['accuracy'])}**, "
                 f"cost **{row['cost_multiple']:.2f}× large-only**, gap closed "
                 f"**{fmt_pct(row['gap_closed'],0)}**, {row['delta_vs_D_pts']:+.1f} pts vs random control, "
                 f"{row['delta_vs_A_pts']:+.1f} pts vs small-only")
    if s["reaches_large_accuracy_at"]:
        r = s["reaches_large_accuracy_at"]
        L.append(f"- the router first reaches large-only accuracy at "
                 f"**{fmt_pct(r['escalation_rate'])} escalation = {r['cost_multiple']:.2f}× large-only cost**")
    else:
        L.append("- the router never reaches large-only accuracy anywhere on the 0.10–0.90 curve")
    L.append("")
    L.append("## Descriptive curve (not pre-registered)\n")
    L.append("| target escalation | realised | tau | accuracy | gap closed | cost ×B |")
    L.append("|---|---|---|---|---|---|")
    for r in s["curve_descriptive"]:
        gc = "—" if r["gap_closed"] is None else fmt_pct(r["gap_closed"], 0)
        L.append(f"| {fmt_pct(r['target'],0)} | {fmt_pct(r['escalation_rate'])} | {r['tau']:.4f} | "
                 f"{fmt_pct(r['accuracy'])} | {gc} | {r['cost_multiple']:.2f}× |")
    L.append("")
    if s["e2e_validation"]:
        L.append("## End-to-end router validation (design §5: cost model within 10%)\n")
        L.append("The cost model is `small_mean + rate x large_mean`. It is checked against a real "
                 "two-server pass, comparing warm means (first 3 samples of each server start excluded, "
                 "as everywhere else in this file); the all-samples mean is shown too, because it carries "
                 "the one cold small call and one cold large call.\n")
        L.append("| budget | n | escalation (measured) | mean wall, warm | mean wall, all | cost model | rel. diff (warm) | accuracy measured vs model |")
        L.append("|---|---|---|---|---|---|---|---|")
        for b, v in s["e2e_validation"].items():
            L.append(f"| {b} | {v['n']} | {fmt_pct(v['escalation_rate_measured'])} | "
                     f"{v['mean_wall_measured_s']*1000:.0f} ms | "
                     f"{v.get('mean_wall_measured_raw_s', v['mean_wall_measured_s'])*1000:.0f} ms | "
                     f"{v['mean_wall_predicted_s']*1000:.0f} ms | "
                     f"{100*v['rel_diff']:+.1f}% {'(within 10%)' if v['within_10pct'] else '(OUTSIDE 10%)'} | "
                     f"{fmt_pct(v['accuracy_measured'])} vs "
                     f"{fmt_pct(v['model_accuracy'])} ({v['acc_diff']:+.4f}) |")
        L.append("")
    if s["determinism"]:
        L.append("## Determinism assertion (greedy decoding)\n")
        for arm_name, d in s["determinism"].items():
            L.append(f"- {arm_name} arm: {d['identical']}/{d['n']} identical predictions on the "
                     f"200-item re-run ({fmt_pct(d['agree_rate'],1)})")
        L.append("")
    g = s["gate"]
    L.append(f"## Dev gate (calibration split, {g['n']} train rows, seed 7)\n")
    L.append(f"- confidence AUC (p_stem → correct) = **{g['auc_p_stem']:.3f}** "
             f"(gate ≥ {g['auc_gate_min']:.2f}: {'PASS' if g['gate_pass'] else 'FAIL'}) · "
             f"small-arm accuracy on calibration {fmt_pct(g['acc_small'])} · "
             f"p_stem missing on {fmt_pct(g['p_stem_missing_rate'])} of items")
    L.append(f"- tau at 20% = {s['gate']['taus']['0.20']['tau']:.4f} "
             f"(realised {fmt_pct(s['gate']['taus']['0.20']['realised_calibration_rate'])}), "
             f"at 50% = {s['gate']['taus']['0.50']['tau']:.4f} "
             f"(realised {fmt_pct(s['gate']['taus']['0.50']['realised_calibration_rate'])})")
    L.append("")
    L.append("## Notes on the arms\n")
    d20 = arms["D@0.20"]
    d50 = arms["D@0.50"]
    L.append(f"- D rows show draw #1 of {RANDOM_DRAWS} (seed {BOOTSTRAP_SEED}); the draw-to-draw accuracy "
             f"distribution is {fmt_pct(d20['draw_mean_accuracy'])} ± {fmt_pct(d20['draw_sd_accuracy'])} at 20% "
             f"and {fmt_pct(d50['draw_mean_accuracy'])} ± {fmt_pct(d50['draw_sd_accuracy'])} at 50%. "
             f"C beats D in {d20['n_draws_below_C']}/{RANDOM_DRAWS} draws at 20% and "
             f"{d50['n_draws_below_C']}/{RANDOM_DRAWS} at 50%.")
    if arms.get("E_model", {}).get("available"):
        e = arms["E_model"]
        L.append(f"- E model: standardised coefficients {e['coef_standardised']}, intercept "
                 f"{e['intercept']}, calibration AUC {e['calib_auc']:.3f} over features {e['features']}.")
    else:
        L.append(f"- E arm dropped: {arms['E_model'].get('error')}")
    L.append(f"- bootstrap: {s['bootstrap']['draws']} paired resamples over items, seed "
             f"{s['bootstrap']['seed']}, percentile intervals; the same resampled indices are used for "
             f"every arm, so the CIs are comparable and the gap-closed CI is paired.")
    L.append("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="A2 experiment #2 scoring")
    ap.add_argument("--calibration", action="store_true",
                    help="only the dev gate + taus (needs the calibration runs)")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--res-dir", default=None, help="override results/expt2 (for testing on a subset)")
    ap.add_argument("--results-dir", default=None, help="override results/ (where the table is written)")
    args = ap.parse_args(argv)
    if args.res_dir:
        global RES
        RES = os.path.abspath(args.res_dir)
    if args.results_dir:
        global RESULTS
        RESULTS = os.path.abspath(args.results_dir)
    os.makedirs(RES, exist_ok=True)
    gate = calibration_report()
    if not gate["gate_pass"]:
        print("\n!! DEV GATE FAILED: confidence AUC below 0.60. Arm C is untestable as specified; "
              "do not proceed to the main run without saying so.", file=sys.stderr)
        if args.calibration:
            return 2
    if args.calibration:
        return 0 if gate["gate_pass"] else 2
    s = evaluate(write=not args.no_write)
    print(f"\nn={s['n']}  small {s['cost']['small_mean_s']*1000:.0f} ms  "
          f"large {s['cost']['large_mean_s']*1000:.0f} ms  ratio {s['cost']['ratio_large_over_small']:.2f}x")
    for b in BUDGETS:
        a = s["arms"][f"C@{b:.2f}"]
        print(f"  C@{b:.2f}: acc {a['accuracy']:.3f} esc {a['escalation_rate']:.1%} "
              f"cost {a['cost_multiple']:.2f}x gap {a['gap_closed']:.1%}")
    print("wrote results/frontier.json + results/table.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
