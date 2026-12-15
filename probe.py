
#!/usr/bin/env python3
"""Speed probe: one prompt through llama-server, read llama.cpp's own timings."""
import json, subprocess, sys, time, urllib.request, os, signal

ROOT = os.path.expanduser("~/projects/blulama-bench-a2")
LIB = os.path.join(ROOT, "libs/root/usr/lib/x86_64-linux-gnu")
BIN = os.path.join(ROOT, "bin/llama-b13357/llama-server")
MODEL = os.path.join(ROOT, "models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
PORT = "8089"

env = dict(os.environ, LD_LIBRARY_PATH=LIB)
p = subprocess.Popen([BIN, "-m", MODEL, "--port", PORT, "-t", "16", "-c", "2048",
                      "--no-warmup", "--log-disable"],
                     env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
def wait():
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); return True
        except Exception: time.sleep(1)
    return False
try:
    if not wait(): print("server did not start"); sys.exit(1)
    prompt = ("Classify the support query into exactly one label from this list: "
              "card_arrival, card_lost, card_not_working, change_pin, edit_account, exchange_rate, "
              "lost_or_stolen_phone, order_status, refund_not_received, top_up_failed, "
              "transfer_not_received, verify_identity, other.\n"
              "Reply with the label only.\n\nQuery: my new card never arrived\nLabel:")
    body = json.dumps({"prompt": prompt, "n_predict": 6, "temperature": 0.0,
                       "stop": ["\n"], "cache_prompt": True}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=body,
                                 headers={"content-type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=300))
    dt = time.time() - t0
    print("reply:", repr(r.get("content")))
    print("wall_s: %.2f" % dt)
    print("timings:", json.dumps(r.get("timings"), indent=1))
finally:
    p.send_signal(signal.SIGTERM)
    try: p.wait(timeout=10)
    except Exception: p.kill()
