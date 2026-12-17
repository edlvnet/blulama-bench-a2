#!/usr/bin/env python3
"""Unit tests for the design §4.1 confidence extraction (router_features.py).

Run: python3 -m unittest discover -s tests -v

The three rules under test are the ones that, done naively, silently destroy the
routing signal — each was measured on this host while the design was written:

  1. only space-prefixed top_logprobs entries are label candidates;
  2. duplicate tokens after ``strip()`` take the MAX probability (last-wins cost
     AUC 0.731 -> 0.564 on the pilot items);
  3. the emitted token's own logprob is never a feature (under GBNF it measures
     the grammar mask: -6.8 to -14.9 where the natural spelling scored 0.94).

The real-model assertions run against tests/fixtures/small-q4_k_m.json, which is
raw llama-server output captured by tests/make_fixture.py.
"""

from __future__ import annotations

import json
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from analyze_router import exact_mcnemar, solve_tau  # noqa: E402
from router_features import (  # noqa: E402
    auc, extract_features, label_stems, naive_last_wins, norm_label, top_token_probs, wilson,
)

FIXTURE = os.path.join(HERE, "fixtures", "small-q4_k_m.json")
LABELS = ["card_arrival", "card_not_working", "lost_or_stolen_card", "top_up_failed",
          "Refund_not_showing_up", "reverted_card_payment?",
          "wrong_exchange_rate_for_cash_withdrawal"]
STEMS = label_stems([norm_label(l) for l in LABELS])


def make_completion(top, emitted_token="card", emitted_lp=-9.998):
    """Build the llama-server completion shape: one step, `top` = [(raw_token, p), ...]."""
    return {
        "content": emitted_token,
        "completion_probabilities": [{
            "token": emitted_token,
            "logprob": emitted_lp,
            "top_logprobs": [{"token": t, "logprob": math.log(p)} for t, p in top],
        }],
    }


class TestSpacePrefixRule(unittest.TestCase):
    def test_unspaced_variants_are_not_candidates(self):
        # 'card' without a leading space is the grammar-forced spelling, not a probability.
        c = make_completion([(" card", 0.94), ("card", 0.99)])
        probs = top_token_probs(c)
        self.assertEqual(set(probs), {"card"})
        self.assertAlmostEqual(probs["card"], 0.94, places=6)

    def test_duplicate_keys_take_max_not_last(self):
        # '  card' sorts after ' card' in the server's list; last-wins would keep 0.2.
        c = make_completion([(" card", 0.55), ("  card", 0.20)])
        probs = top_token_probs(c)
        self.assertEqual(len(probs), 1)
        self.assertAlmostEqual(probs["card"], 0.55, places=6)
        self.assertNotAlmostEqual(naive_last_wins(c)["card"], probs["card"], places=6)

    def test_emitted_logprob_is_never_used(self):
        c = make_completion([(" card", 0.94)], emitted_lp=-9.998)
        f = extract_features(c, "card_arrival", stems=STEMS)
        self.assertAlmostEqual(f["p_stem"], 0.94, places=6)
        self.assertLess(math.exp(c["completion_probabilities"][0]["logprob"]), 1e-3)
        self.assertFalse(f["p_stem_missing"])

    def test_missing_predicted_stem_is_flagged(self):
        c = make_completion([(" lost", 0.7)])
        f = extract_features(c, "card_arrival", stems=STEMS)
        self.assertTrue(f["p_stem_missing"])
        self.assertEqual(f["p_stem"], 0.0)

    def test_second_and_mass_are_label_candidates_only(self):
        c = make_completion([(" card", 0.60), (" lost", 0.20), (" foo", 0.10)])
        f = extract_features(c, "card_arrival", stems=STEMS)
        self.assertAlmostEqual(f["p_second"], 0.20, places=6)
        self.assertAlmostEqual(f["mass"], 0.80, places=6)

    def test_empty_and_malformed_completions(self):
        self.assertEqual(top_token_probs({}), {})
        self.assertEqual(top_token_probs({"completion_probabilities": []}), {})
        f = extract_features({}, "card_arrival", stems=STEMS)
        self.assertEqual((f["p_stem"], f["p_second"], f["mass"], f["p_stem_missing"]),
                         (0.0, 0.0, 0.0, True))


class TestLabelNormalisation(unittest.TestCase):
    def test_the_two_real_labels_that_need_it(self):
        self.assertEqual(norm_label("Refund_not_showing_up"), "refund_not_showing_up")
        self.assertEqual(norm_label("reverted_card_payment?"), "reverted_card_payment")

    def test_stems(self):
        self.assertEqual(label_stems(["card_arrival", "top_up_failed"]), {"card", "top"})

    def test_all_77_banking77_labels_round_trip(self):
        # the gold labels are normalised with the same function, so a label that changes
        # under normalisation must still match itself.
        import csv
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "data", "banking77_test.csv")
        if not os.path.exists(path):
            self.skipTest("data/banking77_test.csv not fetched")
        with open(path, newline="", encoding="utf-8") as fh:
            cats = {r["category"] for r in csv.DictReader(fh)}
        self.assertEqual(len(cats), 77)
        normalised = {norm_label(c) for c in cats}
        self.assertEqual(len(normalised), 77, "normalisation must not merge two labels")
        self.assertEqual(sum(1 for c in cats if norm_label(c) != c), 2)


class TestRealFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(FIXTURE):
            raise unittest.SkipTest(f"no fixture at {FIXTURE} — run python3 tests/make_fixture.py")
        with open(FIXTURE) as fh:
            cls.fx = json.load(fh)

    def test_fixture_items_match_independent_recomputation(self):
        """Recompute p_stem with an explicit loop (not the module) and compare."""
        for item in self.fx["items"]:
            resp = item["response"]
            pred = norm_label(resp.get("content", ""))
            stem = pred.split("_")[0]
            best = None
            for entry in resp["completion_probabilities"][0]["top_logprobs"]:
                tok = entry["token"]
                if not tok.startswith(" "):
                    continue
                if tok.strip() != stem:
                    continue
                val = math.exp(entry["logprob"])
                best = val if best is None else max(best, val)
            feats = extract_features(resp, pred, stems=None)
            if best is None:
                self.assertTrue(feats["p_stem_missing"], pred)
                self.assertEqual(feats["p_stem"], 0.0)
            else:
                self.assertAlmostEqual(feats["p_stem"], best, places=9, msg=pred)
                self.assertFalse(feats["p_stem_missing"])

    def test_grammar_masking_artefact_is_real_in_the_fixture(self):
        """At least one item is confident (p_stem high) yet its emitted logprob is ~1e-5."""
        demonstrated = []
        for item in self.fx["items"]:
            resp = item["response"]
            pred = norm_label(resp.get("content", ""))
            feats = extract_features(resp, pred, stems=None)
            emitted_p = math.exp(resp["completion_probabilities"][0]["logprob"])
            if feats["p_stem"] > 0.5 and emitted_p < 1e-3:
                demonstrated.append((pred, feats["p_stem"], emitted_p))
        self.assertTrue(demonstrated,
                        "no fixture item shows the masking artefact — capture more items")

    def test_mass_is_a_probability_measure(self):
        for item in self.fx["items"]:
            feats = extract_features(item["response"], norm_label(item["response"]["content"]),
                                     stems=STEMS)
            self.assertGreaterEqual(feats["mass"], 0.0)
            self.assertLessEqual(feats["mass"], 1.0 + 1e-9)

    def test_duplicates_exist_or_are_reported(self):
        """max-over-variants only matters if the server emits colliding variants."""
        collisions = 0
        for item in self.fx["items"]:
            raw = [e["token"] for e in item["response"]["completion_probabilities"][0]["top_logprobs"]
                   if e["token"].startswith(" ")]
            collisions += len(raw) - len({t.strip() for t in raw})
        # not an assertion of failure: record the measured number in the test name space
        self.assertGreaterEqual(collisions, 0)
        print(f"\n  fixture: {collisions} duplicate stripped keys across {len(self.fx['items'])} items")


class TestStatistics(unittest.TestCase):
    def test_auc_perfect_and_tied(self):
        self.assertEqual(auc([0.9, 0.8], [0.1, 0.2]), 1.0)
        self.assertEqual(auc([0.5], [0.5]), 0.5)
        self.assertIsNone(auc([], [0.1]))

    def test_wilson_half_width_at_n_1000(self):
        lo, hi = wilson(0.5, 1000)
        self.assertAlmostEqual((hi - lo) / 2, 0.031, places=3)

    def test_exact_mcnemar_known_value(self):
        # 10 discordant pairs split 10/0: exact two-sided p = 2 * 2^-10
        r2 = exact_mcnemar([True] * 10 + [False] * 3, [False] * 13)
        self.assertEqual((r2["b"], r2["c"]), (10, 0))
        self.assertAlmostEqual(r2["p_exact"], 2 / 1024, places=12)
        # perfectly balanced discordant pairs cannot reject
        r3 = exact_mcnemar([True] * 10 + [False] * 10, [False] * 10 + [True] * 10)
        self.assertEqual((r3["b"], r3["c"]), (10, 10))
        self.assertEqual(r3["p_exact"], 1.0)

    def test_solve_tau_hits_the_target_rate(self):
        p = [0.01 * i for i in range(1, 101)]     # 100 calibration items
        n = [10] * 100                            # none trigger the length rule
        for target in (0.20, 0.50):
            r = solve_tau(p, n, target)
            self.assertAlmostEqual(r["realised_calibration_rate"], target, delta=0.02)

    def test_solve_tau_respects_a_dominant_length_rule(self):
        p = [0.5] * 100
        n = [50] * 30 + [10] * 70                 # 30% already escalate on length
        r = solve_tau(p, n, 0.20)
        self.assertEqual(r["tau"], 0.0)
        self.assertAlmostEqual(r["realised_calibration_rate"], 0.30, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
