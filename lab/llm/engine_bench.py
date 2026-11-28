"""Head-to-head: pigpt (Pi GPU engine) vs llama-server (llama.cpp CPU) on receptionist turns.

Same GGUF, same prompts, greedy decoding, prompt cache on. For each off-script caller question
the business facts are the (cached) system prompt, so time-to-first-token is what a caller waits
in silence after they stop talking (minus speech recognition).

  python3 engine_bench.py pigpt     /path/model.gguf
  python3 engine_bench.py llama     /path/model.gguf
  python3 engine_bench.py agree     /path/model.gguf
  python3 engine_bench.py fidelity  /path/model-Q4_0.gguf /path/model-Q8_0.gguf
  python3 engine_bench.py forced    refs.json /path/model-Q4_0.gguf [pigpt args...]
Prints per-question TTFT / total / decode speed and the answer, then p50s. `agree` takes llama.cpp's
greedy answers and replays them through pigpt (--force): how often pigpt's own pick is the token
llama.cpp chose, and the exact logits of both where they differ (a near-tie flips greedy output).
`fidelity` takes llama.cpp's greedy answers from the (near-lossless) Q8_0 file and replays them
teacher-forced through BOTH Q4_0 engines - pigpt via --force, llama.cpp one token per request over
its prompt cache - so each engine's agreement with the higher-precision model is measured the same way.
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
# llama-server takes sampling defaults from the GGUF (this fine-tune: general.sampling.penalty_repeat
# 1.1), so its "temperature 0" is greedy after a repetition penalty. PURE turns that off so both
# engines do plain greedy; set PURE=0 to keep llama-server's defaults.
PURE = {"repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "dry_multiplier": 0.0} \
    if os.environ.get("PURE", "1") == "1" else {}
HERE = os.path.dirname(os.path.abspath(__file__))
PIGPT = os.environ.get("PIGPT", "/var/tmp/llm/build/llm/pigpt")
LLAMA = os.environ.get("LLAMA_SERVER", "/home/prototype/opt/llama.cpp-v1.0.0/build/bin/llama-server")


def prompt_for(q):
    return f"<|im_start|>system\n{FACTS}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"


def ask(q, n_predict=48):
    body = {"prompt": prompt_for(q), "n_predict": n_predict, "temperature": 0, "cache_prompt": True,
            "stop": ["<|im_end|>"], "stream": True, **PURE}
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
            "raw": "".join(text), "final": final, "timings": final.get("timings", {})}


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


def agree(model):
    cmd = [LLAMA, "-m", model, "-t", "4", "-c", "2048", "--port", str(PORT), "--host", "127.0.0.1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    answers = []
    try:
        wait_up(proc)
        for q in QS:
            r = ask(q)
            f = r["final"]
            eos = bool(f.get("stopped_eos")) or f.get("stop_type") == "eos"
            answers.append((q, r["raw"], eos))
    finally:
        proc.terminate()
        proc.wait()
    same = total = 0
    for q, raw, eos in answers:
        cont = raw + ("<|im_end|>" if eos else "")
        out = subprocess.run([PIGPT, "-m", model, "-q", "-p", prompt_for(q), "--force", cont],
                             capture_output=True, text=True).stdout
        line = [x for x in out.splitlines() if x.startswith("forced agreement")]
        a, b = (int(v) for v in line[-1].split()[-1].split("/")) if line else (0, 0)
        same, total = same + a, total + b
        print(f"{a:3d}/{b:<3d} {q} -> {raw.strip()[:70]}{' <eos>' if eos else ''}", flush=True)
        for x in out.splitlines():
            if x.startswith("  pos"):
                print("        " + x.strip(), flush=True)
    print(f"== pigpt vs llama.cpp greedy, teacher-forced: {same}/{total} tokens "
          f"({100.0 * same / max(total, 1):.1f}%) are pigpt's own top-1")


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def llama_up(model):
    cmd = [LLAMA, "-m", model, "-t", "4", "-c", "2048", "--port", str(PORT), "--host", "127.0.0.1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wait_up(proc)
    return proc


def tokenize(text):
    return post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]


def fidelity(q4, q8):
    proc = llama_up(q8)  # 1. reference answers: llama.cpp greedy on the Q8_0 file
    refs = []
    try:
        for q in QS:
            r = ask(q)
            f = r["final"]
            eos = bool(f.get("stopped_eos")) or f.get("stop_type") == "eos"
            cont = r["raw"] + ("<|im_end|>" if eos else "")
            refs.append((q, cont, tokenize(prompt_for(q)), tokenize(cont)))
    finally:
        proc.terminate()
        proc.wait()
    with open(os.environ.get("REFS", "/var/tmp/llm/refs_q8.json"), "w") as f:
        json.dump([{"q": q, "cont": c} for q, c, _, _ in refs], f)
    proc = llama_up(q4)  # 2. llama.cpp Q4_0, teacher-forced one token per request
    lsame = ltotal = 0
    try:
        for q, cont, pt, ct in refs:
            same = 0
            for i, want in enumerate(ct):
                body = {"prompt": pt + ct[:i], "n_predict": 1, "temperature": 0, "cache_prompt": True,
                        "n_probs": 1, "return_tokens": True, **PURE}
                r = post("/completion", body)
                got = (r.get("tokens") or [None])[0]
                if got is None:  # older servers: the generated token's id in the probabilities
                    cp = (r.get("completion_probabilities") or [{}])[0]
                    got = cp.get("id")
                same += got == want
            lsame, ltotal = lsame + same, ltotal + len(ct)
            print(f"llama.cpp Q4_0 {same:3d}/{len(ct):<3d} {q}", flush=True)
    finally:
        proc.terminate()
        proc.wait()
    psame, ptotal = pigpt_forced([(q, c) for q, c, _, _ in refs], q4, [])  # 3. pigpt Q4_0, teacher-forced
    print(f"== teacher-forced top-1 agreement with llama.cpp's Q8_0 greedy answers ({ltotal} tokens): "
          f"llama.cpp Q4_0 {100.0 * lsame / max(ltotal, 1):.1f}%, pigpt Q4_0 {100.0 * psame / max(ptotal, 1):.1f}%")


def pigpt_forced(refs, q4, extra):
    psame = ptotal = 0
    for q, cont in refs:
        out = subprocess.run([PIGPT, "-m", q4, "-q", "-p", prompt_for(q), "--force", cont] + extra,
                             capture_output=True, text=True).stdout
        line = [x for x in out.splitlines() if x.startswith("forced agreement")]
        a, b = (int(v) for v in line[-1].split()[-1].split("/")) if line else (0, 0)
        psame, ptotal = psame + a, ptotal + b
        print(f"pigpt     Q4_0 {a:3d}/{b:<3d} {q}", flush=True)
    return psame, ptotal


def main():
    engine, model = sys.argv[1], sys.argv[2]
    if engine == "fidelity":
        return fidelity(model, sys.argv[3])
    if engine == "forced":  # model = refs.json from `fidelity`, then the Q4_0 file and pigpt args
        refs = [(r["q"], r["cont"]) for r in json.load(open(model))]
        a, b = pigpt_forced(refs, sys.argv[3], sys.argv[4:])
        print(f"== pigpt {' '.join(sys.argv[4:]) or '(defaults)'}: {a}/{b} = {100.0 * a / max(b, 1):.1f}%")
        return None
    if engine == "agree":
        return agree(model)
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
