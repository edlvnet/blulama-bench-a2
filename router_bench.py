#!/usr/bin/env python3
"""A2 experiment #2 — small model vs large model vs routers on BANKING77 (CPU only).

Arms (design §4, frozen): A small-only, B large-only, C rule router, D random
router, E learned router. This file produces the per-item evidence for A and B,
the end-to-end router validation pass, and the determinism re-run.
``analyze_router.py`` turns those JSONL files into results/frontier.json and
results/table.md.

Public data only (BANKING77, CC BY 4.0). Every arm is local inference over a
downloaded CSV; the only network traffic is the two dataset URLs in fetch.sh and
llama-server on 127.0.0.1.

Typical use
-----------
    python3 router_bench.py --arm small --limit 20         # smoke test (~15 s)
    python3 router_bench.py --arm small                    # 1,000 test items
    python3 router_bench.py --arm large                    # 1,000 test items
    python3 router_bench.py --items calib --arm small       # 400 train rows
    python3 router_bench.py --items calib --arm large
    python3 analyze_router.py --calibration                 # dev gate + taus.json
    python3 router_bench.py --arm router --budget 0.20      # end-to-end check
    python3 router_bench.py --arm router --budget 0.50
    python3 router_bench.py --arm small --determinism 200   # re-run for determinism
    python3 analyze_router.py                               # table + frontier

Per-item JSONL schema (fixed by the design, one row per item)::

    text, gold, pred, correct, p_stem, p_second, mass, p_stem_missing,
    n_tok, wall_s, prompt_n, predicted_n, decode_tok_s

``n_tok`` is the query's own token count from POST /tokenize (the length rule in
arm C uses it); ``prompt_n`` is the full prompt's token count reported by
llama.cpp (416 cold, 14 warm once the instruction prefix is cached).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from router_features import extract_features, label_stems, naive_last_wins, norm_label

ROOT = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(ROOT, "libs/root/usr/lib/x86_64-linux-gnu")
BIN = os.path.join(ROOT, "bin/llama-b13357/llama-server")
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results/expt2")

MODELS = {
    "small": "models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "large": "models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
}
PORTS = {"small": 8100, "large": 8101, "router-small": 8102, "router-large": 8103}

# Runtime flags: identical for every arm (design §4).
SERVER_FLAGS = ["-t", "16", "-c", "4096", "-b", "512", "--no-warmup", "--log-disable"]
DECODE = {
    "n_predict": 10,
    "temperature": 0.0,
    "top_k": 1,
    "repeat_penalty": 1.0,
    "stop": ["\n"],
    "cache_prompt": True,
    "n_probs": 100,
}
N_TEST = 1000
SEED_TEST = 42
N_CALIB = 400
SEED_CALIB = 7
LENGTH_RULE = 40  # n_tok > 40 escalates (design §4.1)

PROMPT_HEAD = (
    "Classify the support query into exactly one of the {n} labels below.\n"
    "Labels: {labels}\n"
    "Reply with one label from the list, exactly as written, nothing else.\n\n"
    "Query: {q}\nLabel:"
)


# --------------------------------------------------------------------------- data


def load_split(kind: str) -> list[dict]:
    """Read a BANKING77 CSV into [{text, gold}]. csv module only — 4 test rows have embedded newlines."""
    path = os.path.join(DATA, f"banking77_{kind}.csv")
    if not os.path.exists(path):
        raise SystemExit(f"missing {path} — run ./fetch.sh first")
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({"text": r["text"].strip(), "gold": norm_label(r["category"])})
    return rows


def build_items(kind: str) -> list[dict]:
    """The frozen item list for a split. Written once to results/expt2/items-<kind>.json.

    test : n=1,000 uniform without replacement from the 3,080-row test split, seed 42.
    calib: 400 train rows, stratified 5 per intent (385) + 15 fill, seed 7.
    """
    if kind == "test":
        rows = load_split("test")
        rng = random.Random(SEED_TEST)
        sample = rng.sample(rows, N_TEST)
        items = [{"i": i, "text": r["text"], "gold": r["gold"]} for i, r in enumerate(sample, 1)]
    elif kind == "calib":
        rows = load_split("train")
        rng = random.Random(SEED_CALIB)
        by_intent: dict[str, list[dict]] = {}
        for r in rows:
            by_intent.setdefault(r["gold"], []).append(r)
        picked: list[dict] = []
        for lab in sorted(by_intent):
            picked.extend(rng.sample(by_intent[lab], 5))
        chosen = {r["text"] for r in picked}
        rest = [r for r in rows if r["text"] not in chosen]
        rng.shuffle(rest)
        picked.extend(rest[: N_CALIB - len(picked)])
        items = [{"i": i, "text": r["text"], "gold": r["gold"]} for i, r in enumerate(picked, 1)]
    else:
        raise SystemExit(f"unknown items kind: {kind}")

    if len(items) != (N_TEST if kind == "test" else N_CALIB):
        raise SystemExit(f"item build produced {len(items)} rows for {kind}")
    return items


def load_items(kind: str) -> list[dict]:
    """Cached item list, so both arms and the analyser provably see the same rows."""
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, f"items-{kind}.json")
    fresh = build_items(kind)
    if os.path.exists(path):
        with open(path) as fh:
            cached = json.load(fh)
        if [c["text"] for c in cached] != [f["text"] for f in fresh]:
            raise SystemExit(f"{path} disagrees with the deterministic build — delete it to rebuild")
        return cached
    with open(path, "w") as fh:
        json.dump(fresh, fh, indent=1)
    return fresh


def labels_of(items: list[dict], kind: str) -> list[str]:
    """The 77 normalised labels. Always taken from the full split, never from the sample."""
    split = "test" if kind == "test" else "train"
    return sorted({r["gold"] for r in load_split(split)})


# ------------------------------------------------------------------------- server


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


class LlamaServer:
    """One llama-server process, one port, CPU only."""

    def __init__(self, model: str, port: int, log_path: str | None = None):
        self.model = model
        self.port = port
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self.started_at: str | None = None

    def __enter__(self):
        if not os.path.exists(self.model):
            raise SystemExit(f"missing model {self.model} — run ./fetch.sh")
        if not _port_free(self.port):
            raise SystemExit(f"port {self.port} is already in use")
        env = dict(os.environ, LD_LIBRARY_PATH=LIB)
        out = open(self.log_path, "wb") if self.log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(
            [BIN, "-m", self.model, "--host", "127.0.0.1", "--port", str(self.port)] + SERVER_FLAGS,
            env=env, stdout=out, stderr=subprocess.STDOUT if self.log_path else subprocess.DEVNULL,
        )
        self.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._wait_ready()
        return self

    def __exit__(self, *exc):
        if self.proc:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def _wait_ready(self, tries: int = 600) -> None:
        deadline = time.time() + tries
        while time.time() < deadline:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2)
                return
            except Exception:
                if self.proc and self.proc.poll() is not None:
                    raise SystemExit(f"llama-server on {self.port} died during start-up")
                time.sleep(0.5)
        raise SystemExit(f"llama-server on {self.port} never became healthy")

    def _post(self, path: str, body: dict, timeout: int = 900):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        return json.load(urllib.request.urlopen(req, timeout=timeout))

    def tokenize(self, text: str) -> list[int]:
        return self._post("/tokenize", {"content": text}).get("tokens") or []

    def complete(self, prompt: str, grammar: str) -> tuple[dict, float]:
        body = {"prompt": prompt, "grammar": grammar, **DECODE}
        t0 = time.time()
        r = self._post("/completion", body)
        return r, time.time() - t0


# --------------------------------------------------------------------------- run


def prompt_for(text: str, labels: list[str]) -> str:
    return PROMPT_HEAD.format(n=len(labels), labels=", ".join(labels), q=text)


def grammar_for(labels: list[str]) -> str:
    return "root ::= " + " | ".join(f'"{lab}"' for lab in labels)


def row_from(resp: dict, item: dict, wall: float, n_tok: int, stems: set[str]) -> dict:
    pred = norm_label(resp.get("content", ""))
    t = resp.get("timings") or {}
    feats = extract_features(resp, pred, stems=stems)
    return {
        "text": item["text"],
        "gold": item["gold"],
        "pred": pred,
        "correct": pred == item["gold"],
        "p_stem": round(feats["p_stem"], 6),
        "p_second": round(feats["p_second"], 6),
        "mass": round(feats["mass"], 6),
        "p_stem_missing": feats["p_stem_missing"],
        "n_tok": n_tok,
        "wall_s": round(wall, 4),
        "prompt_n": t.get("prompt_n"),
        "predicted_n": t.get("predicted_n"),
        "decode_tok_s": round(t["predicted_per_second"], 3) if t.get("predicted_per_second") else None,
    }


def run_arm(arm: str, items: list[dict], labels: list[str], tag: str, out_path: str,
            meta_path: str, limit: int | None = None, resume: bool = False) -> dict:
    """One arm, one server, one JSONL. `arm` is 'small' or 'large'."""
    stems = label_stems(labels)
    grammar = grammar_for(labels)
    items = items[: limit or len(items)]

    done = 0
    if resume and os.path.exists(out_path):
        with open(out_path) as fh:
            done = sum(1 for line in fh if line.strip())
        print(f"[{tag}] resume: {done} rows already present", flush=True)

    model_path = os.path.join(ROOT, MODELS[arm])
    meta = {
        "run": tag, "arm": arm, "model": MODELS[arm],
        "model_bytes": os.path.getsize(model_path) if os.path.exists(model_path) else None,
        "items_kind": "test" if len(items) == N_TEST else None,
        "n_requested": len(items), "n_done_before": done,
        "server_flags": SERVER_FLAGS, "decode": DECODE, "grammar": "GBNF over the 77 normalised labels",
        "prompt_template": PROMPT_HEAD, "n_labels": len(labels),
        "labels": labels, "length_rule_n_tok_gt": LENGTH_RULE,
        "host": host_info(), "llama_cpp": "b13357", "server_starts": [done + 1],
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    t_start = time.time()
    acc_n = acc_hit = 0
    diag = {"items_with_dup_stripped_keys": 0, "dup_stripped_keys": 0,
            "p_stem_missing": 0, "naive_last_wins_differs": 0,
            "note": "measured on this run: how often §4.1's max-over-variants rule actually "
                    "changes the extraction versus the naive last-wins dict"}
    with LlamaServer(model_path, PORTS[arm], os.path.join(RES, f"server-{tag}.log")) as srv:
        meta["model_load_s"] = round(time.time() - t_start, 2)
        # Query token counts come from /tokenize, outside the timed window.
        n_toks = {}
        for item in items[done:]:
            n_toks[item["i"]] = len(srv.tokenize(item["text"]))
        mode = "a" if resume else "w"
        with open(out_path, mode, encoding="utf-8") as out:
            for pos, item in enumerate(items[done:], start=done + 1):
                resp, wall = srv.complete(prompt_for(item["text"], labels), grammar)
                row = row_from(resp, item, wall, n_toks[item["i"]], stems)
                cp0 = (resp.get("completion_probabilities") or [{}])[0]
                spaced = [(e.get("token") or "") for e in (cp0.get("top_logprobs") or [])
                          if (e.get("token") or "").startswith(" ")]
                dup = len(spaced) - len({t.strip() for t in spaced})
                if dup:
                    diag["items_with_dup_stripped_keys"] += 1
                    diag["dup_stripped_keys"] += dup
                if row["p_stem_missing"]:
                    diag["p_stem_missing"] += 1
                stem = row["pred"].split("_")[0]
                if abs(naive_last_wins(resp).get(stem, 0.0) - row["p_stem"]) > 1e-9:
                    diag["naive_last_wins_differs"] += 1
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                acc_n += 1
                acc_hit += row["correct"]
                if pos % 50 == 0 or pos == len(items):
                    el = time.time() - t_start
                    rate = el / max(1, acc_n)
                    print(f"[{tag}] {pos}/{len(items)} acc={acc_hit/max(1,acc_n):.3f} "
                          f"{rate*1000:.0f} ms/item eta {rate*(len(items)-pos)/60:.1f} min", flush=True)
    meta["ended_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta["wall_s"] = round(time.time() - t_start, 2)
    meta["n_new"] = acc_n
    meta["acc_new"] = round(acc_hit / acc_n, 4) if acc_n else None
    meta["diagnostics"] = diag
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"[{tag}] done: n={acc_n} acc={meta['acc_new']} wall={meta['wall_s']/60:.1f} min", flush=True)
    return meta


def run_router(items: list[dict], labels: list[str], budget: float, taus: dict,
               out_path: str, meta_path: str, limit: int | None = None) -> dict:
    """End-to-end arm C: one small call per item, escalate per rule, measured as a real pass.

    Both servers run at once on separate ports, so this measures the cost model that
    analyze_router.py only predicts (design §5 requires agreement within 10%).
    """
    stems = label_stems(labels)
    grammar = grammar_for(labels)
    items = items[: limit or len(items)]
    tau = taus[f"{budget:.2f}"]["tau"]
    trace_path = out_path.replace(".jsonl", "-trace.jsonl")
    meta = {
        "run": f"router-{budget:.2f}", "arm": "router", "budget": budget, "tau": tau,
        "length_rule_n_tok_gt": LENGTH_RULE, "n_requested": len(items),
        "server_flags": SERVER_FLAGS, "decode": DECODE, "host": host_info(),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    t_start = time.time()
    n_esc = 0
    hit = 0
    tot_small = tot_large = 0.0
    with LlamaServer(os.path.join(ROOT, MODELS["small"]), PORTS["router-small"],
                     os.path.join(RES, "server-router-small.log")) as small_srv, \
         LlamaServer(os.path.join(ROOT, MODELS["large"]), PORTS["router-large"],
                     os.path.join(RES, "server-router-large.log")) as large_srv:
        meta["model_load_s"] = round(time.time() - t_start, 2)
        n_toks = {it["i"]: len(small_srv.tokenize(it["text"])) for it in items}
        with open(out_path, "w", encoding="utf-8") as out, open(trace_path, "w", encoding="utf-8") as tr:
            for pos, item in enumerate(items, 1):
                resp_s, wall_s = small_srv.complete(prompt_for(item["text"], labels), grammar)
                feats = extract_features(resp_s, norm_label(resp_s.get("content", "")), stems=stems)
                n_tok = n_toks[item["i"]]
                escalate = (feats["p_stem"] < tau) or (n_tok > LENGTH_RULE)
                wall_total = wall_s
                if escalate:
                    resp_f, wall_l = large_srv.complete(prompt_for(item["text"], labels), grammar)
                    wall_total += wall_l
                    n_esc += 1
                    tot_large += wall_l
                else:
                    resp_f = resp_s
                tot_small += wall_s
                final = norm_label(resp_f.get("content", ""))
                row = {
                    "text": item["text"], "gold": item["gold"], "pred": final,
                    "correct": final == item["gold"],
                    "p_stem": round(feats["p_stem"], 6), "p_second": round(feats["p_second"], 6),
                    "mass": round(feats["mass"], 6), "p_stem_missing": feats["p_stem_missing"],
                    "n_tok": n_tok, "wall_s": round(wall_total, 4),
                    "prompt_n": (resp_s.get("timings") or {}).get("prompt_n"),
                    "predicted_n": (resp_s.get("timings") or {}).get("predicted_n"),
                    "decode_tok_s": round((resp_s.get("timings") or {}).get("predicted_per_second") or 0, 3) or None,
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                tr.write(json.dumps({"text": item["text"], "escalated": escalate,
                                     "wall_small_s": round(wall_s, 4),
                                     "wall_large_s": round(wall_l, 4) if escalate else 0.0}) + "\n")
                tr.flush()
                hit += row["correct"]
                if pos % 50 == 0 or pos == len(items):
                    print(f"[router {budget:.2f}] {pos}/{len(items)} esc={n_esc/pos:.1%} "
                          f"acc={hit/pos:.3f}", flush=True)
    meta.update({
        "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "wall_s": round(time.time() - t_start, 2),
        "n": len(items), "escalation_rate": round(n_esc / len(items), 4),
        "acc": round(hit / len(items), 4),
        "sum_small_s": round(tot_small, 2), "sum_large_s": round(tot_large, 2),
        "mean_wall_s": round((tot_small + tot_large) / len(items), 4),
        "trace": os.path.basename(trace_path),
    })
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"[router {budget:.2f}] done n={len(items)} esc={meta['escalation_rate']:.1%} "
          f"acc={meta['acc']:.3f} mean_wall={meta['mean_wall_s']*1000:.0f} ms", flush=True)
    return meta


def host_info() -> dict:
    cpu = ""
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    ram = None
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal"):
                    ram = round(int(line.split()[1]) / 1024 / 1024, 1)
                    break
    except OSError:
        pass
    return {"cpu": cpu or platform.processor(), "nproc": os.cpu_count(), "ram_gb": ram,
            "os": platform.platform(), "gpu": "none (CPU inference only)"}


def check_labels(labels: list[str]) -> dict:
    """Tokenise the 77 labels with the model's tokenizer: how many tokens each label needs.

    n_predict is 10 (design §4). If any label needs more tokens than that, greedy
    decoding would truncate it, so this is measured rather than assumed.
    """
    with LlamaServer(os.path.join(ROOT, MODELS["small"]), PORTS["small"],
                     os.path.join(RES, "server-labelcheck.log")) as srv:
        counts = {lab: len(srv.tokenize(lab)) for lab in labels}
    over = {k: v for k, v in counts.items() if v > DECODE["n_predict"]}
    out = {"max_tokens": max(counts.values()), "mean_tokens": sum(counts.values()) / len(counts),
           "n_predict": DECODE["n_predict"], "labels_over_n_predict": over}
    print(json.dumps(out, indent=1))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="A2 experiment #2 arms A/B/router (CPU, llama-server)")
    ap.add_argument("--arm", choices=["small", "large", "router", "check-labels"], required=True)
    ap.add_argument("--items", choices=["test", "calib"], default="test")
    ap.add_argument("--limit", type=int, default=None, help="first N items (smoke test)")
    ap.add_argument("--budget", type=float, default=None, help="escalation budget for --arm router")
    ap.add_argument("--tau-file", default=None, help="path to taus.json from analyze_router.py")
    ap.add_argument("--determinism", type=int, default=None,
                    help="re-run the first N items as a determinism assertion (tag -det)")
    ap.add_argument("--tag", default=None, help="override the output tag")
    ap.add_argument("--resume", action="store_true", help="append to an existing JSONL")
    args = ap.parse_args(argv)

    os.makedirs(RES, exist_ok=True)
    kind = "test" if args.determinism else args.items
    items = load_items(kind)
    labels = labels_of(items, kind)

    if args.arm == "check-labels":
        check_labels(labels)
        return 0

    if args.arm == "router":
        if args.budget is None:
            raise SystemExit("--arm router needs --budget 0.20 / 0.50")
        tau_path = args.tau_file or os.path.join(RES, "taus.json")
        if not os.path.exists(tau_path):
            raise SystemExit(f"missing {tau_path} — run: python3 analyze_router.py --calibration")
        with open(tau_path) as fh:
            taus = json.load(fh)
        budget = f"{args.budget:.2f}"
        if budget not in taus:
            raise SystemExit(f"no tau for budget {budget} in {tau_path}")
        tag = args.tag or f"router{int(args.budget*100)}"
        run_router(items, labels, args.budget, taus,
                   os.path.join(RES, f"items-{tag}.jsonl"),
                   os.path.join(RES, f"meta-{tag}.json"))
        return 0

    if args.limit:
        tag = args.tag or f"{args.arm}-limit{args.limit}"
        n = args.limit
    elif args.determinism:
        n = args.determinism
        tag = args.tag or f"{args.arm}-det"
    elif kind == "calib":
        tag = args.tag or f"{args.arm}-calib"
        n = None
    else:
        tag = args.tag or f"{args.arm}"
        n = None
    run_arm(args.arm, items, labels, tag,
            os.path.join(RES, f"items-{tag}.jsonl"),
            os.path.join(RES, f"meta-{tag}.json"), limit=n, resume=args.resume)
    return 0


if __name__ == "__main__":
    sys.exit(main())
