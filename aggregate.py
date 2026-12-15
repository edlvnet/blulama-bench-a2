#!/usr/bin/env python3
"""Aggregate harness results: tokens per sample, wall time, implied throughput."""
import json
import os
import statistics as st

R = os.path.expanduser("~/projects/blulama-bench-a2/results")
CFGS = [
    "qwen2.5-0.5b-q4_k_m", "qwen2.5-0.5b-q4_k_m+grammar",
    "qwen2.5-0.5b-q5_k_m", "qwen2.5-0.5b-q5_k_m+grammar",
    "qwen2.5-0.5b-q8_0", "qwen2.5-0.5b-q8_0+grammar",
    "qwen2.5-1.5b-q4_k_m", "qwen2.5-1.5b-q4_k_m+grammar",
]
print(f"{'config':34s}{'prompt_n':>9s}{'pred_n':>8s}{'wall_med_ms':>12s}{'cls/hour':>10s}")
for cfg in CFGS:
    path = os.path.join(R, f"{cfg}.jsonl")
    if not os.path.exists(path):
        continue
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    pn = [r["prompt_n"] for r in rows if r.get("prompt_n")]
    dn = [r["predicted_n"] for r in rows if r.get("predicted_n")]
    wall = [r["wall_s"] for r in rows]
    per_hour = 3600 / st.mean(wall) if wall else 0
    print(f"{cfg:34s}{st.mean(pn):9.0f}{st.mean(dn):8.1f}{st.median(wall)*1000:12.0f}{per_hour:10,.0f}")
