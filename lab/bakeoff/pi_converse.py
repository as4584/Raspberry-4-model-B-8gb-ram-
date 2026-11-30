"""Receptionist-turn speed of one model on the Pi: llama-server (CPU), bake-off prompt cached, 6 caller
turns, the bake-off sampler. Stdlib only; run it under the call guard.

    /var/tmp/llm/guard.sh python3 -m lab.bakeoff.pi_converse --gguf M.gguf [--draft MTP.gguf] [--extra JSON]
Prints per turn: prompt tokens and time, time to first token, decode tok/s, draft acceptance.
Then the medians. TTFT here = reading the caller's turn + the first token (system prompt already cached).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys

from lab.bakeoff import run
from lab.bakeoff.prompt import system_prompt

TURNS = ["How much is a website?", "Can you make my bakery show up on Google Maps?",
         "Wait, am I talking to a real person?", "Can Alex call me Saturday at nine at night?",
         "Do you guys build mobile apps too?", "Hola, ¿cuánto cuesta una página web?"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--draft", help="draft / MTP model for speculative decoding")
    ap.add_argument("--spec-type", default="draft-mtp")
    ap.add_argument("--extra", default="{}")
    ap.add_argument("--port", type=int, default=8302)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    server = os.environ.get("LLAMA_SERVER", os.path.expanduser("~/opt/llama.cpp-v1.0.0/build/bin/llama-server"))
    cmd = [server, "-m", a.gguf, "-c", "4096", "-t", str(a.threads), "--port", str(a.port), "--host", "127.0.0.1",
           "--jinja", "-np", "1"]
    if a.draft:
        cmd += ["-md", a.draft, "--spec-type", a.spec_type]
    extra = json.loads(a.extra)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rows = []
    try:
        run.wait_up(a.port, proc)
        sysmsg = {"role": "system", "content": system_prompt()}
        warm = run.post(a.port, "/v1/chat/completions", {"messages": [sysmsg, {"role": "user", "content": "Hi"}],
                                                          **run.SAMPLER, "max_tokens": 1, **extra})
        print(f"system prompt: {warm['timings']['prompt_n']} tokens in {warm['timings']['prompt_ms'] / 1000:.1f} s", flush=True)
        for turn in TURNS:
            r = run.post(a.port, "/v1/chat/completions", {"messages": [sysmsg, {"role": "user", "content": turn}],
                                                       **run.SAMPLER, "max_tokens": 48, **extra})
            t = r["timings"]
            per_tok = t["predicted_ms"] / max(1, t["predicted_n"])
            row = {"prompt_n": t["prompt_n"], "prompt_ms": round(t["prompt_ms"]), "ttft_ms": round(t["prompt_ms"] + per_tok),
                   "tok_s": round(1000 * t["predicted_n"] / max(1, t["predicted_ms"]), 2), "n": t["predicted_n"],
                   "draft": t.get("draft_n"), "accepted": t.get("draft_n_accepted")}
            rows.append(row)
            reply = (r["choices"][0]["message"].get("content") or "").replace("\n", " ")
            print(f"{turn[:34]:34s} prompt {row['prompt_n']:3d} tok {row['prompt_ms']:5d} ms | TTFT {row['ttft_ms']:5d} ms | "
                  f"{row['tok_s']:5.2f} tok/s ({row['n']}) | draft {row['draft']}/{row['accepted']} | {reply[:70]}", flush=True)
    finally:
        proc.terminate()
        proc.wait(30)
    print(f"MEDIAN TTFT {statistics.median(r['ttft_ms'] for r in rows):.0f} ms, decode {statistics.median(r['tok_s'] for r in rows):.2f} tok/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
