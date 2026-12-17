#!/usr/bin/env bash
# A2 experiment #2 — the whole CPU pipeline, in order, with the dev gate where the
# design puts it (before the main run, not after).
#
#   ./fetch.sh              # once: data + weights + llama.cpp b13357
#   ./run_expt2.sh calib    # calibration arms + dev gate (AUC >= 0.60) + taus.json   ~18 min
#   ./run_expt2.sh main     # test arms, determinism re-run, end-to-end router, table    ~95 min
#   ./run_expt2.sh all      # both, in order
#
# Everything is CPU-only and single-stream: no GPU, no concurrency, no network except
# llama-server on 127.0.0.1. $0.00. Logs land in results/expt2/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results/expt2
LOG=results/expt2/run.log

stage() { echo "=== $(date -u +%H:%M:%SZ) $* ===" | tee -a "$LOG"; }

calib() {
  stage "calibration: small arm on 400 train rows (seed 7)"
  python3 router_bench.py --items calib --arm small 2>&1 | tee -a "$LOG"
  stage "calibration: large arm on 400 train rows (seed 7)"
  python3 router_bench.py --items calib --arm large 2>&1 | tee -a "$LOG"
  stage "dev gate: confidence AUC on the calibration split must be >= 0.60"
  if python3 analyze_router.py --calibration 2>&1 | tee -a "$LOG"; then
    stage "gate PASSED — arm C is testable as specified"
  else
    stage "gate FAILED — stopping. Arm C is untestable as specified; report it, do not swap metrics."
    exit 2
  fi
}

main_run() {
  [ -f results/expt2/taus.json ] || { echo "run './run_expt2.sh calib' first" >&2; exit 1; }
  stage "arm A: small model on 1,000 test items"
  python3 router_bench.py --arm small 2>&1 | tee -a "$LOG"
  stage "arm B: large model on 1,000 test items"
  python3 router_bench.py --arm large 2>&1 | tee -a "$LOG"
  stage "determinism assertion: 200 items re-run on both arms"
  python3 router_bench.py --arm small --determinism 200 2>&1 | tee -a "$LOG"
  python3 router_bench.py --arm large --determinism 200 2>&1 | tee -a "$LOG"
  stage "end-to-end router validation @20% escalation"
  python3 router_bench.py --arm router --budget 0.20 2>&1 | tee -a "$LOG"
  stage "end-to-end router validation @50% escalation"
  python3 router_bench.py --arm router --budget 0.50 2>&1 | tee -a "$LOG"
  stage "scoring: bootstrap, exact McNemar, frontier"
  python3 analyze_router.py 2>&1 | tee -a "$LOG"
  stage "done — results/frontier.json + results/table.md"
}

case "${1:-all}" in
  calib) calib ;;
  main)  main_run ;;
  all)   calib; main_run ;;
  *)     echo "usage: $0 [all|calib|main]" >&2; exit 1 ;;
esac
