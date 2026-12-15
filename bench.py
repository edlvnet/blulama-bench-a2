#!/usr/bin/env python3
"""Blulama A2 experiment #1 — does quantization cost accuracy on support-ticket triage?

Public data only: CLINC150 (https://github.com/clinc/oos-eval), the standard
out-of-scope intent-classification benchmark. No employer data, no private tickets.

Design (declared before running, seed fixed):
  * 12 intents chosen deterministically: the first 12 labels of CLINC150's intent
    set in alphabetical order. CLINC150 is a balanced benchmark (~100 test queries
    per intent, so a frequency ranking is a tie and collapses to alphabetical), so
    this is a neutral slice, not a selection by difficulty. "other" is the 13th
    label and maps to CLINC150's out-of-scope (OOS) queries.
  * 15 test queries per intent (180) + 90 OOS queries = 270 samples, shuffled with seed 42.
  * Four GGUF configurations of Qwen2.5-Instruct: 0.5B at Q4_K_M / Q5_K_M / Q8_0 and
    1.5B at Q4_K_M (a scale point).
  * Greedy decoding (temperature 0), answer limited to a label, prompt cached across
    samples. Every request is timed by llama.cpp itself (prompt_per_second and
    predicted_per_second), not by a stopwatch around the HTTP call.

Outputs: results/<config>.jsonl (per sample) and results/summary.json (aggregates),
plus results/run.json describing the machine and the exact binary.

Run: python3 bench.py [--limit N]
"""

import argparse
import json
import os
import platform
import random
import signal
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict

ROOT = os.path.expanduser("~/projects/blulama-bench-a2")
LIB = os.path.join(ROOT, "libs/root/usr/lib/x86_64-linux-gnu")
BIN = os.path.join(ROOT, "bin/llama-b13357/llama-server")
DATA = os.path.join(ROOT, "data/data_full.json")
RESULTS = os.path.join(ROOT, "results")
PORT = "8091"
SEED = 42
PER_INTENT = 15
N_OOS = 90
N_INTENTS = 12

CONFIGS = [
    ("qwen2.5-0.5b-q4_k_m", "models/qwen2.5-0.5b-instruct-q4_k_m.gguf"),
    ("qwen2.5-0.5b-q5_k_m", "models/qwen2.5-0.5b-instruct-q5_k_m.gguf"),
    ("qwen2.5-0.5b-q8_0", "models/qwen2.5-0.5b-instruct-q8_0.gguf"),
    ("qwen2.5-1.5b-q4_k_m", "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"),
]

PROMPT_HEAD = (
    "Classify the support query into exactly one label from this list: {labels}.\n"
    "If no label fits, answer other.\n"
    "Reply with the label only, nothing else.\n\nQuery: {q}\nLabel:"
)


def load_samples():
    d = json.load(open(DATA, encoding="utf-8"))
    test = d["test"] + d["val"]          # intent, text
    oos = d["oos_test"] + d["oos_val"]   # text, intent? (OOS entries are [text, _])
    counts = Counter(intent for _, intent in test)
    intents = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:N_INTENTS]
    intents = [i for i, _ in intents]

    rng = random.Random(SEED)
    by_intent = defaultdict(list)
    for text, intent in test:
        if intent in intents:
            by_intent[intent].append(text)

    samples = []
    for intent in intents:
        pool = sorted(by_intent[intent])
        rng.shuffle(pool)
        for text in pool[:PER_INTENT]:
            samples.append({"text": text.strip(), "gold": intent})
    oos_texts = sorted({t for t, _ in oos})
    rng.shuffle(oos_texts)
    for text in oos_texts[:N_OOS]:
        samples.append({"text": text.strip(), "gold": "other"})
    samples.sort(key=lambda s: s["text"])
    rng.shuffle(samples)
    return intents, samples


def normalise(text):
    out = []
    for ch in text.lower():
        out.append(ch if (ch.isalnum() or ch == "_") else " ")
    return " ".join("".join(out).split())


def match_label(reply, labels):
    """First declared label that appears in the model's reply, longest match first."""
    norm = normalise(reply)
    for label in sorted(labels, key=len, reverse=True):
        if label in norm:
            return label
    return "unparsed"


class Server:
    def __init__(self, model_path):
        self.env = dict(os.environ, LD_LIBRARY_PATH=LIB)
        self.p = subprocess.Popen(
            [BIN, "-m", model_path, "--port", PORT, "-t", "16", "-c", "2048",
             "--no-warmup", "--log-disable", "-b", "512"],
            env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def wait(self, tries=180):
        for _ in range(tries):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
                return True
            except Exception:
                if self.p.poll() is not None:
                    return False
                time.sleep(1)
        return False

    def complete(self, prompt, n_predict=6, grammar=None):
        payload = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
                   "stop": ["\n", "."], "cache_prompt": True,
                   "top_k": 1, "repeat_penalty": 1.0}
        if grammar:
            payload["grammar"] = grammar
        body = json.dumps(payload).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=body,
                                     headers={"content-type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=300))

    def stop(self):
        self.p.send_signal(signal.SIGTERM)
        try:
            self.p.wait(timeout=15)
        except Exception:
            self.p.kill()


def pct(values, p):
    if not values:
        return None
    values = sorted(values)
    k = max(0, min(len(values) - 1, int(round((p / 100.0) * (len(values) - 1)))))
    return values[k]


def run_config(name, rel_path, labels, samples, limit=None, grammar=None):
    path = os.path.join(ROOT, rel_path)
    srv = Server(path)
    rows = []
    try:
        if not srv.wait():
            raise RuntimeError(f"server failed to start for {name}")
        for i, s in enumerate(samples[:limit], 1):
            prompt = PROMPT_HEAD.format(labels=", ".join(labels), q=s["text"])
            t0 = time.time()
            r = srv.complete(prompt, grammar=grammar)
            wall = time.time() - t0
            reply = r.get("content", "")
            timings = r.get("timings", {}) or {}
            pred = match_label(reply, labels)
            rows.append({
                "i": i, "text": s["text"], "gold": s["gold"], "reply": reply.strip(),
                "pred": pred, "correct": pred == s["gold"], "wall_s": round(wall, 3),
                "prompt_n": timings.get("prompt_n"), "predicted_n": timings.get("predicted_n"),
                "prompt_tok_s": timings.get("prompt_per_second"),
                "decode_tok_s": timings.get("predicted_per_second"),
            })
            if i % 25 == 0:
                acc = sum(1 for x in rows if x["correct"]) / len(rows)
                print(f"  {name}: {i}/{len(samples[:limit] or samples)} acc={acc:.3f}", flush=True)
    finally:
        srv.stop()

    gold_is_intent = [x for x in rows if x["gold"] != "other"]
    oos_rows = [x for x in rows if x["gold"] == "other"]
    summary = {
        "config": name, "model_file": rel_path, "n": len(rows),
        "condition": "grammar-constrained" if grammar else "free-form",
        "accuracy_in_scope": round(sum(x["correct"] for x in gold_is_intent) / max(1, len(gold_is_intent)), 4),
        "oos_false_accept_rate": round(
            sum(1 for x in oos_rows if x["pred"] not in ("other", "unparsed")) / max(1, len(oos_rows)), 4),
        "oos_correctly_refused": round(sum(1 for x in oos_rows if x["pred"] == "other") / max(1, len(oos_rows)), 4),
        "unparsed_rate": round(sum(1 for x in rows if x["pred"] == "unparsed") / max(1, len(rows)), 4),
        "overall_accuracy": round(sum(x["correct"] for x in rows) / max(1, len(rows)), 4),
        "decode_tok_s_median": round(pct([x["decode_tok_s"] for x in rows if x["decode_tok_s"]], 50) or 0, 2),
        "prefill_tok_s_median": round(pct([x["prompt_tok_s"] for x in rows if x["prompt_tok_s"]], 50) or 0, 2),
        "wall_s_median": round(pct([x["wall_s"] for x in rows], 50) or 0, 3),
        "wall_s_total": round(sum(x["wall_s"] for x in rows), 1),
    }
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"{name}.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{name}: acc={summary['accuracy_in_scope']} oos_false_accept={summary['oos_false_accept_rate']} "
          f"decode={summary['decode_tok_s_median']}tok/s wall_median={summary['wall_s_median']}s", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="samples per config (debug)")
    ap.add_argument("--only", default=None, help="run one config by name")
    args = ap.parse_args()

    labels, samples = load_samples()
    print(f"labels ({len(labels)}): {', '.join(labels)}", flush=True)
    print(f"samples: {len(samples)}", flush=True)

    os.makedirs(RESULTS, exist_ok=True)
    run_meta = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": {
            "cpu": platform.processor() or "AMD Ryzen 7 PRO 5850U",
            "nproc": os.cpu_count(),
            "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1),
            "os": platform.platform(), "gpu": "none (CPU inference only)",
        },
        "llama_cpp": "b13357 (llama-server --version: 1.1.1-dev)",
        "dataset": "CLINC150 (clinc/oos-eval data_full.json), test+val splits",
        "seed": SEED, "per_intent": PER_INTENT, "n_oos": N_OOS, "labels": labels,
        "decoding": "greedy (temperature 0, top_k 1), n_predict 6, stop on newline/period",
        "threads": 16, "context": 2048,
    }
    with open(os.path.join(RESULTS, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=1)

    # GBNF grammar that restricts output to exactly one of the declared labels.
    # This is what a production triage deployment does; the free-form condition
    # measures how often the model goes off-script without it.
    grammar = "root ::= " + " | ".join(f'"{l}"' for l in labels)

    summaries = []
    for name, rel in CONFIGS:
        for suffix, gram in (("", None), ("+grammar", grammar)):
            cfg_name = name + suffix
            if args.only and args.only not in (name, cfg_name):
                continue
            print(f"== {cfg_name}", flush=True)
            try:
                summaries.append(run_config(cfg_name, rel, labels, samples, args.limit, gram))
            except Exception as exc:
                print(f"  !! {cfg_name} failed: {exc}", flush=True)
                summaries.append({"config": cfg_name, "error": str(exc)})
            with open(os.path.join(RESULTS, "summary.json"), "w", encoding="utf-8") as f:
                json.dump(summaries, f, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
