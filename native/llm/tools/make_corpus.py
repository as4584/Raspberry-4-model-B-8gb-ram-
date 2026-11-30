"""Collect English/Spanish receptionist text (string literals, JSON values) for vocab analysis.

    python native/llm/tools/make_corpus.py corpus.txt
    ./pigpt -m $M --vocab-report corpus.txt     # are all the tokens it uses inside the Latin-script lm_head?

Derived from the repo, so the corpus itself is not committed.
"""
import glob
import pathlib
import re
import sys

root = pathlib.Path(__file__).resolve().parents[3]
files = [root / "receptionist" / "brain.py", root / "deploy" / "knowledge.json", root / "deploy" / "business_profile.json"]
files += [pathlib.Path(p) for p in glob.glob(str(root / "tests" / "test_*.py"))]
files += [pathlib.Path(p) for p in glob.glob(str(root / "lab" / "sim" / "*.py"))]
pat = re.compile(r'"([^"\\\n]{3,})"|' + r"'([^'\\\n]{3,})'")
out = []
for f in files:
    t = f.read_text(encoding="utf-8", errors="replace")
    for a, b in pat.findall(t):
        s = a or b
        if re.search(r"[A-Za-z]{3}", s) and not re.fullmatch(r"[\w.]+", s):
            out.append(s)
txt = "\n".join(out)
dst = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "corpus.txt")
dst.write_text(txt, encoding="utf-8")
print(len(out), "strings,", len(txt), "chars ->", dst)
