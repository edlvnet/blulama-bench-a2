#!/usr/bin/env python3
"""Confidence extraction for A2 experiment #2 — design §4.1, implemented literally.

The router needs one number from the small model: how much probability it put on
the label it just emitted. llama-server (b13357) reports per-step top logprobs in
``completion_probabilities``, but three things about that data will silently
destroy the signal if handled the obvious way. All three were measured on this
host on 2026-12-17 (design t_cec73263); each rule below exists because of one:

1. **Only entries whose raw token starts with a space are label candidates.**
   The grammar forces a *non-natural* spelling of the first token (the emitted
   token under GBNF is a bare ``card``), while the natural continuation form is
   `` card``. The bare form's logprob is a masking artefact between -6.8 and
   -14.9 (exp() ≈ 1e-6) even when the model is nearly certain; the same label's
   spaced spelling scored 0.94 on identical items.

2. **``key = token.strip()``, and duplicate keys take the MAX, never last-wins.**
   Token variants (`` card``, ``card ``, `` Card``) collide on text once
   stripped. A last-wins dict keeps whichever variant llama.cpp happened to list
   last, which is frequently a low-probability one: measured effect was confidence
   AUC 0.731 (max) vs 0.564 (last-wins) on the same 60 items.

3. **Never use ``completion_probabilities[0].logprob``** (the emitted token's own
   logprob). It is the same artefact as (1): it measures the grammar mask, not
   the model's belief.

Public API::

    probs  = top_token_probs(completion)          # {token.strip(): p}, space-prefixed only
    feats  = extract_features(completion, pred, stems=LABEL_STEMS)

``extract_features`` returns ``p_stem`` (p of the predicted label's first token
segment), ``p_second`` (best other label-start token), ``mass`` (total probability
mass on label-start tokens) and ``p_stem_missing`` (the predicted stem was not in
the top-K list at all — ~3% of items, and such items are escalated by construction).
"""

from __future__ import annotations

import math
import re

_NORM_RE = re.compile(r"[^a-z0-9]+")


def norm_label(s: str) -> str:
    """BANKING77 label normalisation: lowercase, runs of non-alnum -> ``_``, strip ``_``.

    Two of the 77 official labels need this: ``Refund_not_showing_up`` and
    ``reverted_card_payment?``. Gold labels use the same function so predicted and
    gold strings are directly comparable.
    """
    return _NORM_RE.sub("_", (s or "").strip().lower()).strip("_")


def label_stems(labels) -> set[str]:
    """First token segment of every normalised label (e.g. ``card_arrival`` -> ``card``)."""
    return {lab.split("_")[0] for lab in labels if lab}


def first_step_probs(completion: dict) -> dict[str, float]:
    """All space-prefixed top_logprobs of completion step 0, as {token.strip(): p}.

    Rule 2/3 of the module docstring: space-prefixed only, max over duplicate keys.
    Returns an empty dict when the server reported no probabilities.
    """
    cp = (completion or {}).get("completion_probabilities") or []
    if not cp:
        return {}
    out: dict[str, float] = {}
    for entry in cp[0].get("top_logprobs") or []:
        raw = entry.get("token") or ""
        if not raw.startswith(" "):
            continue
        key = raw.strip()
        if not key:
            continue
        try:
            val = math.exp(float(entry["logprob"]))
        except (KeyError, TypeError, ValueError):
            continue
        prev = out.get(key)
        out[key] = val if prev is None else max(prev, val)
    return out


# Kept under the name the design uses, so code reads like the spec.
top_token_probs = first_step_probs


def naive_last_wins(completion: dict) -> dict[str, float]:
    """The WRONG extraction, kept only so the unit test can measure the artefact.

    Last duplicate wins (plain dict assignment, no space filter). Never call this
    from the harness: it is the implementation that cost 0.731 -> 0.564 AUC.
    """
    cp = (completion or {}).get("completion_probabilities") or []
    if not cp:
        return {}
    out: dict[str, float] = {}
    for entry in cp[0].get("top_logprobs") or []:
        key = (entry.get("token") or "").strip()
        if key:
            out[key] = math.exp(float(entry["logprob"]))
    return out


def emitted_logprob(completion: dict) -> float | None:
    """The logprob of the token the grammar forced out. Diagnostic only — never a feature."""
    cp = (completion or {}).get("completion_probabilities") or []
    if not cp:
        return None
    return cp[0].get("logprob")


def extract_features(completion: dict, pred: str, stems: set[str] | None = None) -> dict:
    """Design §4.1 features for one completion.

    ``stems`` is the set of label-start tokens (``label_stems(labels)``). When it is
    given, ``mass`` and ``p_second`` are restricted to real label candidates;
    when it is None, every space-prefixed token is treated as a candidate.
    """
    tp = first_step_probs(completion)
    stem = (pred or "").split("_")[0]
    p_stem_raw = tp.get(stem)
    missing = p_stem_raw is None

    if stems is None:
        cands = dict(tp)
    else:
        cands = {k: v for k, v in tp.items() if k in stems}

    second_pool = {k: v for k, v in cands.items() if k != stem}
    p_second = max(second_pool.values()) if second_pool else 0.0
    mass = sum(cands.values())

    return {
        "p_stem": 0.0 if missing else p_stem_raw,
        "p_second": p_second,
        "mass": mass,
        "p_stem_missing": missing,
    }


def auc(pos, neg) -> float | None:
    """Mann-Whitney AUC: P(score of a positive > score of a negative), ties = 0.5.

    Higher score should mean "belongs to the first group". None if either side is empty.
    """
    pos, neg = list(pos), list(neg)
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for q in neg:
            wins += 1.0 if p > q else (0.5 if p == q else 0.0)
    return wins / (len(pos) * len(neg))


def quantile(xs, q: float) -> float:
    """Empirical quantile, linear interpolation between order statistics (q in [0,1])."""
    xs = sorted(xs)
    if not xs:
        raise ValueError("quantile of empty sequence")
    if len(xs) == 1:
        return xs[0]
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (reported for reference next to bootstrap CIs)."""
    if n == 0:
        return (0.0, 0.0)
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
