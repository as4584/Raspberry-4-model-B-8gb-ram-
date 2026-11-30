"""llama-server's top-5 next-token distribution on the receptionist prompt (evidence section 3).

    guard.sh python3 lab/llm/dist_llama.py MODEL.gguf     # compare with lab/llm/dist_pigpt.py
"""
import json, math, pathlib, subprocess, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import engine_bench as eb
eb.PORT = 8191
proc = subprocess.Popen([eb.LLAMA, "-m", sys.argv[1], "-t", "2", "-c", "1024", "--port", "8191", "--host", "127.0.0.1"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    eb.wait_up(proc)
    for cont in ("", "Yes, we"):
        toks = eb.tokenize(eb.prompt_for(eb.QS[0]) + cont)
        r = eb.post("/completion", {"prompt": toks, "n_predict": 1, "temperature": 0, "n_probs": 5, "cache_prompt": False})
        cp = r["completion_probabilities"][0]
        tops = cp.get("top_logprobs") or cp.get("probs")
        print(f"== llama.cpp, prompt + {cont!r} ({len(toks)} tokens): " + " | ".join(
            f"{t.get('id')}:{json.dumps(t.get('token'))} {math.exp(t['logprob']):.4f}" for t in tops[:5]))
finally:
    proc.terminate(); proc.wait()
