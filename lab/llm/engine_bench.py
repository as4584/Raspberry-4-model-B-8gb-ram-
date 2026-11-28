"""Head-to-head: pigpt (Pi GPU engine) vs llama-server (llama.cpp CPU) on receptionist turns.

Same GGUF, same prompts, greedy decoding, prompt cache on. For each off-script caller question
the business facts are the (cached) system prompt, so time-to-first-token is what a caller waits
in silence after they stop talking (minus speech recognition).

  python3 engine_bench.py pigpt     /path/model.gguf
  python3 engine_bench.py llama     /path/model.gguf
Prints per-question TTFT / total / decode speed and the answer, then p50s.
Run it niced under the call guard on the live Pi: it never touches the receptionist service.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

FACTS = ("You are the phone receptionist for LexMakesIt, a small business in Paterson, New Jersey, run by Alex. "
         "Facts: websites start at one thousand dollars plus ten dollars a month for management. 50 percent deposit, "
         "no payment plans. No contract, cancel anytime, site turns off at month end, no refunds. Client owns the "
         "domain; Alex owns the code, which can be bought. A simple site takes about 24 hours, bigger ones up to a "
         "month. Alex builds software and hardware. No portfolio is shared. Any business can buy an AI receptionist "
         "like you; price is flexible by business size. Rules: answer in one or two short, warm sentences for a "
         "phone call. Only use the facts. If the facts do not answer it, say Alex can answer that on a free call. "
         "Never invent prices, dates or promises.")
QS = ["Do you guys build mobile apps too?", "Can you make my bakery show up on Google Maps?",
      "My nephew says websites are free now with AI, why pay you?", "Is Alex nice to work with?",
      "Can you fix my existing WordPress site?", "Do you work with businesses in New York?",
      "What happens if my site gets hacked?", "Can you put my menu online?"]

PORT = 8189
HERE = os.path.dirname(os.path.abspath(__file__))
PIGPT = os.environ.get("PIGPT", "/var/tmp/llm/build/llm/pigpt")
LLAMA = os.environ.get("LLAMA_SERVER", "/home/prototype/opt/llama.cpp-v1.0.0/build/bin/llama-server")


def prompt_for(q):
    return f"<|im_start|>system\n{FACTS}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"


def ask(q, n_predict=48):
    body = {"prompt": prompt_for(q), "n_predict": n_predict, "temperature": 0, "cache_prompt": True,
            "stop": ["<|im_end|>"], "stream": True}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    text = []
    final = {}
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            ev = json.loads(line[6:])
            if ev.get("content"):
                if first is None:
                    first = time.time()
                text.append(ev["content"])
            if ev.get("stop"):
                final = ev
    t1 = time.time()
    n = final.get("tokens_predicted") or len(text)
    return {"ttft": (first or t1) - t0, "total": t1 - t0, "n": n, "text": "".join(text).strip(),
            "timings": final.get("timings", {})}


def wait_up(proc):
    for _ in range(240):
        if proc.poll() is not None:
            raise SystemExit(f"server exited with {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1)
            return
        except Exception:
            time.sleep(0.5)
    raise SystemExit("server did not come up")


def main():
    engine, model = sys.argv[1], sys.argv[2]
    if engine == "pigpt":
        cmd = [PIGPT, "-m", model, "--serve", "--port", str(PORT), "--ctx", "2048"]
    else:
        cmd = [LLAMA, "-m", model, "-t", "4", "-c", "2048", "--port", str(PORT), "--host", "127.0.0.1"]
    log = open(os.environ.get("BENCH_LOG", os.devnull), "w")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log)
    try:
        wait_up(proc)
        ask("Hi", 4)  # warm: system prompt into the cache
        rows = []
        for q in QS:
            r = ask(q)
            rows.append(r)
            dec = (r["n"] - 1) / max(r["total"] - r["ttft"], 1e-6) if r["n"] > 1 else 0
            print(f"ttft {r['ttft']*1000:6.0f} ms  total {r['total']:5.2f} s  {r['n']:2d} tok  {dec:5.1f} tok/s | "
                  f"{q} -> {r['text']}", flush=True)
        tt = sorted(r["ttft"] for r in rows)
        tot = sorted(r["total"] for r in rows)
        decs = sorted((r["n"] - 1) / max(r["total"] - r["ttft"], 1e-6) for r in rows if r["n"] > 1)
        print(f"== {engine}: TTFT p50 {tt[len(tt)//2]*1000:.0f} ms (max {tt[-1]*1000:.0f}), total p50 "
              f"{tot[len(tot)//2]:.2f} s (max {tot[-1]:.2f}), decode p50 {decs[len(decs)//2]:.1f} tok/s")
    finally:
        proc.terminate()
        proc.wait()


if __name__ == "__main__":
    main()
