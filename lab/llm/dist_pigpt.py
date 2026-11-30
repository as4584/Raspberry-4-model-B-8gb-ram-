"""pigpt's exact top-5 next-token distribution (engine and float reference) on the receptionist prompt.

    guard.sh python3 lab/llm/dist_pigpt.py MODEL.gguf path/to/pigpt     # compare with dist_llama.py
"""
import pathlib, subprocess, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import engine_bench as eb
model, binary = sys.argv[1], sys.argv[2]
p = eb.prompt_for(eb.QS[0])
for extra, label in (([], "engine"), (["--ref"], "float reference")):
    for cont in ("", "Yes, we"):
        out = subprocess.run([binary, "-m", model, "-q", "-p", p + cont, "--top", "5"] + extra,
                             capture_output=True, text=True).stdout
        print(f"== pigpt {label}, prompt + {cont!r}:")
        print(out.rstrip())
