"""Run every downloaded candidate through the bake-off (desktop WSL), one llama-server at a time,
skipping models whose transcripts are already complete.

    python3 -m lab.bakeoff.runall --manifest manifest.json --out runs/ [--only a,b] [--scenarios id1,id2]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lab.bakeoff import run
from lab.bakeoff.scenarios import SCENARIOS

HERE = Path(__file__).resolve().parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--scenarios", default="")
    ap.add_argument("--threads", default="8")
    a = ap.parse_args(argv)
    only = set(filter(None, a.only.split(",")))
    man = json.load(open(a.manifest, encoding="utf-8"))
    for c in json.load(open(HERE / "candidates.json", encoding="utf-8")):
        if only and c["name"] not in only:
            continue
        e = man.get(c["name"])
        if not e:
            print(f"{c['name']}: not downloaded, skipped", flush=True)
            continue
        out = Path(a.out) / f"{c['name']}.jsonl"
        if not a.scenarios and out.exists() and sum(1 for _ in open(out, encoding="utf-8")) >= len(SCENARIOS):
            continue
        args = ["--name", c["name"], "--gguf", e["path"], "--out", a.out, "--threads", a.threads,
                "--extra", json.dumps(c.get("extra", {}))]
        if c.get("system_in_user"):
            args.append("--system-in-user")
        if c.get("chat_template"):
            args += ["--chat-template", c["chat_template"]]
        if a.scenarios:
            args += ["--only", a.scenarios]
        try:
            run.main(args)
        except SystemExit as ex:  # a model that won't load or serve is reported, not fatal
            print(f"{c['name']}: FAILED {ex}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
