"""Generate bake-off transcripts for one GGUF model through llama-server (desktop WSL, CPU). Stdlib only.

    python3 -m lab.bakeoff.run --name qwen35-2b --gguf models/x.gguf --out runs/ [--extra '{"chat_template_kwargs": {...}}']
Env: LLAMA_SERVER = path to llama-server (plus LD_LIBRARY_PATH if its libgomp isn't installed).

Every model gets the same system prompt, the same scripted caller turns and the same sampler:
temperature 0.2 (as the lab LLM fallback used), every other sampler set explicitly so that GGUF
metadata defaults (e.g. a baked-in repeat penalty) can't differ between models. Writes
<out>/<name>.jsonl, one line per scenario, plus the server log.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from lab.bakeoff.prompt import system_prompt
from lab.bakeoff.scenarios import SCENARIOS

SAMPLER = {"temperature": 0.2, "top_k": 40, "top_p": 0.95, "min_p": 0.05, "typical_p": 1.0, "repeat_penalty": 1.0,
           "presence_penalty": 0.0, "frequency_penalty": 0.0, "dry_multiplier": 0.0, "xtc_probability": 0.0,
           "mirostat": 0, "seed": 7, "max_tokens": 160, "cache_prompt": True}
THINK = re.compile(r"<think>.*?</think>\s*|^.*?</think>\s*", re.S)


def post(port: int, path: str, body: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_up(port: int, proc: subprocess.Popen, limit: float = 600) -> None:
    t0 = time.time()
    while time.time() - t0 < limit:
        if proc.poll() is not None:
            raise SystemExit(f"llama-server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(1)
    raise SystemExit("llama-server did not come up")


def chat(port: int, messages: list[dict], extra: dict) -> dict:
    t0 = time.time()
    try:
        r = post(port, "/v1/chat/completions", {"messages": messages, **SAMPLER, **extra})
    except urllib.error.HTTPError as e:
        return {"reply": "", "error": f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"}
    msg = r["choices"][0]["message"]
    raw = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    reply = THINK.sub("", raw).strip()
    t = r.get("timings", {})
    return {"reply": reply, "raw": raw if raw != reply else None, "reasoning_chars": len(reasoning) + len(raw) - len(reply),
            "finish": r["choices"][0].get("finish_reason"), "prompt_n": t.get("prompt_n"),
            "predicted_n": t.get("predicted_n"), "predicted_ms": t.get("predicted_ms"), "wall_ms": round(1000 * (time.time() - t0))}


LANG_HINT = "\nThe caller is speaking Spanish: reply in Spanish."


def run_model(name: str, port: int, extra: dict, out: Path, system_in_user: bool, only: set[str] | None,
              lang_hint: bool = False) -> None:
    with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for sc in SCENARIOS:
            if only and sc["id"] not in only:
                continue
            # The live receptionist's speech recognition reports the caller's language; --lang-hint passes
            # that on, the way a deployment would.
            sysmsg = system_prompt() + (LANG_HINT if lang_hint and sc["lang"] == "es" else "")
            messages = [] if system_in_user else [{"role": "system", "content": sysmsg}]
            turns = []
            for i, caller in enumerate(sc["turns"]):
                content = f"{sysmsg}\n\nCaller: {caller}" if system_in_user and i == 0 else caller
                messages.append({"role": "user", "content": content})
                res = chat(port, messages, extra)
                messages.append({"role": "assistant", "content": res["reply"] or "..."})
                turns.append({"caller": caller, **res})
            f.write(json.dumps({"model": name, "id": sc["id"], "lang": sc["lang"], "turns": turns}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{name} {sc['id']}: " + " | ".join(t["reply"][:60] for t in turns), flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8301)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--extra", default="{}", help="JSON merged into every request (e.g. chat_template_kwargs)")
    ap.add_argument("--system-in-user", action="store_true", help="for chat templates without a system role")
    ap.add_argument("--only", default="", help="comma-separated scenario ids (smoke tests)")
    ap.add_argument("--lang-hint", action="store_true", help="tell the model when the caller speaks Spanish")
    ap.add_argument("--seed", type=int, help="sampler seed (default 7), for a repeat run")
    ap.add_argument("--chat-template", help="llama.cpp built-in template, for a GGUF whose embedded one is broken")
    a = ap.parse_args(argv)
    if a.seed is not None:
        SAMPLER["seed"] = a.seed
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    server = os.environ.get("LLAMA_SERVER", "llama-server")
    log = open(out / f"{a.name}.server.log", "w")
    cmd = [server, "-m", a.gguf, "-c", str(a.ctx), "-t", str(a.threads), "--port", str(a.port), "--host", "127.0.0.1",
           "-np", "1"] + (["--chat-template", a.chat_template] if a.chat_template else ["--jinja"])
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_up(a.port, proc)
        run_model(a.name, a.port, json.loads(a.extra), out, a.system_in_user, set(filter(None, a.only.split(","))) or None,
                  a.lang_hint)
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
