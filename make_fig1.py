#!/usr/bin/env python3
"""Figure for Blulama A2 #1 — two panels: in-scope accuracy (with 95% Wilson CIs) and
out-of-scope false-accept rate. Same grouping, so the story reads left to right."""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# every output path is relative to this file, so `python3 make_fig1.py` works
# from a fresh clone in any working directory
REPO = Path(__file__).resolve().parent
OUT = REPO / "results" / "fig1-accuracy.png"

# config -> condition -> (correct, n)
ACC = {
    "0.5B Q4_K_M": {"free": (80, 180), "grammar": (99, 180)},
    "0.5B Q5_K_M": {"free": (79, 180), "grammar": (101, 180)},
    "0.5B Q8_0":   {"free": (84, 180), "grammar": (98, 180)},
    "1.5B Q4_K_M": {"free": (152, 180), "grammar": (138, 180)},
}
OOS = {
    "0.5B Q4_K_M": {"free": (21, 90), "grammar": (90, 90)},
    "0.5B Q5_K_M": {"free": (4, 90),  "grammar": (90, 90)},
    "0.5B Q8_0":   {"free": (10, 90), "grammar": (90, 90)},
    "1.5B Q4_K_M": {"free": (64, 90), "grammar": (90, 90)},
}


def wilson(k, n, z=1.96):
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # Clamp to the point estimate: at p=1 or p=0 the closed form can invert the bound.
    return p, min(max(0.0, centre - half), p), max(min(1.0, centre + half), p)


labels = list(ACC)
x = np.arange(len(labels))
w = 0.36
series = (("free", "#2563eb", "free-form output"),
          ("grammar", "#f59e0b", "grammar-constrained (GBNF)"))

fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8), dpi=170, sharex=True)
panels = (
    (axes[0], ACC, "In-scope accuracy (%), 180 queries", "(a) accuracy — quantisation is not the lever"),
    (axes[1], OOS, "Out-of-scope queries assigned to a real queue (%), 90", "(b) abstention — the output constraint is"),
)

for ax, data, ylabel, title in panels:
    for offset, cond, colour, name in ((-w / 2, *series[0]), (w / 2, *series[1])):
        heights, errs = [], []
        for lab in labels:
            k, n = data[lab][cond]
            p, lo, hi = wilson(k, n)
            heights.append(p * 100)
            errs.append([(p - lo) * 100, (hi - p) * 100])
        ax.bar(x + offset, heights, w, label=name, color=colour,
               yerr=np.array(errs).T, capsize=4, error_kw={"lw": 1.2, "ecolor": "#111827"})
        for i, h in enumerate(heights):
            ax.annotate(f"{h:.0f}%", (x[i] + offset, h), textcoords="offset points",
                        xytext=(0, 11), ha="center", fontsize=9.5, fontweight="bold", color="#111827")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=14, loc="left")
    ax.grid(axis="y", color="#e5e7eb", lw=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

axes[0].legend(loc="upper left", frameon=False, fontsize=9)
fig.suptitle("Quantisation barely moves triage accuracy — the output constraint moves abstention",
             fontsize=13.5, fontweight="bold", y=1.02)
fig.text(0.008, -0.02,
         "CLINC150 (12 intents + out-of-scope), 270 queries, seed 42, greedy decoding, llama.cpp b13357 on a "
         "16-thread CPU, n=180 in-scope / 90 out-of-scope.\nError bars: 95% Wilson interval. "
         "Data, harness and per-sample results: github.com/edlvnet/blulama-bench-a2",
         fontsize=7.4, color="#4b5563")

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor="white", bbox_inches="tight")
print(f"wrote {OUT.relative_to(REPO)}")
