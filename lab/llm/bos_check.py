"""Tokenizer parity probe: does llama-server add a BOS token for this model, for text and token-array prompts?
Both engines must see the same token sequence before their outputs can be compared.

    guard.sh python3 lab/llm/bos_check.py MODEL.gguf
"""
import json, pathlib, subprocess, sys, time, urllib.request
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import engine_bench as eb
eb.PORT = 8191
proc = subprocess.Popen([eb.LLAMA, "-m", sys.argv[1], "-t", "2", "-c", "1024", "--port", "8191", "--host", "127.0.0.1"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    eb.wait_up(proc)
    for sp in (True, False):
        t = eb.post("/tokenize", {"content": "Hello", "add_special": sp, "parse_special": True})["tokens"]
        print("tokenize add_special=%s ->" % sp, t)
    r = eb.post("/completion", {"prompt": "Hello", "n_predict": 1, "temperature": 0})
    print("text prompt 'Hello': tokens_evaluated", r.get("tokens_evaluated"), "prompt_n", r.get("timings", {}).get("prompt_n"))
    r = eb.post("/completion", {"prompt": [9707], "n_predict": 1, "temperature": 0, "cache_prompt": False})
    print("token-array prompt [9707]: tokens_evaluated", r.get("tokens_evaluated"), "prompt_n", r.get("timings", {}).get("prompt_n"))
    props = eb.post("/tokenize", {"content": "<|endoftext|>", "add_special": False, "parse_special": True})["tokens"]
    print("<|endoftext|> id:", props)
finally:
    proc.terminate(); proc.wait()
