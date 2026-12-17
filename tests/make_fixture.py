#!/usr/bin/env python3
"""Capture a real llama-server completion fixture for the extraction unit test.

The extraction rules in ``router_features.py`` exist because of three measured
artefacts (whitespace variants, duplicate keys, the grammar-masked emitted token).
Unit-testing them on hand-written JSON would only test my assumptions, so this
script records the actual responses and ``tests/test_router_features.py`` runs
against them.

    python3 tests/make_fixture.py            # writes tests/fixtures/small-q4_k_m.json
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from router_bench import (  # noqa: E402
    DECODE, MODELS, ROOT, SERVER_FLAGS, LlamaServer, grammar_for, labels_of, load_items, prompt_for,
)

FIXTURE = os.path.join(HERE, "fixtures", "small-q4_k_m.json")
PORT = 8109  # away from the arm ports, so a fixture capture never collides with a run


def main(n_items: int = 3) -> int:
    items = load_items("test")[:n_items]
    labels = labels_of(items, "test")
    grammar = grammar_for(labels)
    os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
    out = {
        "note": "raw llama-server /completion responses, captured for the extraction unit test",
        "model": MODELS["small"], "server_flags": SERVER_FLAGS, "decode": DECODE,
        "labels_file": "the 77 normalised BANKING77 labels (see results/expt2/items-test.json)",
        "items": [],
    }
    with LlamaServer(os.path.join(ROOT, MODELS["small"]), PORT) as srv:
        for item in items:
            resp, wall = srv.complete(prompt_for(item["text"], labels), grammar)
            out["items"].append({"text": item["text"], "gold": item["gold"],
                                 "n_tok": len(srv.tokenize(item["text"])),
                                 "wall_s": round(wall, 4), "response": resp})
            print(f"  captured {item['text'][:50]!r} -> {resp.get('content')!r}", flush=True)
    with open(FIXTURE, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {FIXTURE} ({os.path.getsize(FIXTURE)} bytes, {len(out['items'])} items)")
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3))
