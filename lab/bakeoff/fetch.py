"""Download each candidate's GGUF at a pinned revision and record provenance (desktop WSL lab venv).

    $LAB/venv/bin/python -m lab.bakeoff.fetch --models $LAB/bakeoff/models --out manifest.json [--only a,b]
Public, ungated repos only; no token is read or needed. Picks the repo's *.gguf whose name contains
the candidate's quant tag (skipping mmproj/mtp side files).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    only = set(filter(None, a.only.split(",")))
    cands = json.load(open(HERE / "candidates.json", encoding="utf-8"))
    out_path = Path(a.out)
    manifest = json.load(open(out_path, encoding="utf-8")) if out_path.exists() else {}
    api = HfApi()
    for c in cands:
        if only and c["name"] not in only:
            continue
        if c.get("local"):
            p = Path(os.path.expanduser(c["local"]))
            manifest[c["name"]] = {"path": str(p), "repo": None, "revision": None, "sha256": sha256(p), "bytes": p.stat().st_size}
        else:
            info = api.model_info(c["repo"])
            if info.gated:
                print(f"{c['name']}: gated, skipped (needs the owner's licence acceptance)")
                continue
            files = [s.rfilename for s in info.siblings if s.rfilename.endswith(".gguf")
                     and c["quant"].lower() in s.rfilename.lower() and not re.search(r"mmproj|mtp", s.rfilename, re.I)]
            if not files:
                print(f"{c['name']}: no {c['quant']} file in {c['repo']}")
                continue
            f = sorted(files, key=len)[0]
            p = Path(hf_hub_download(c["repo"], f, revision=info.sha, local_dir=Path(a.models) / c["name"]))
            manifest[c["name"]] = {"path": str(p), "repo": c["repo"], "file": f, "revision": info.sha,
                                   "sha256": sha256(p), "bytes": p.stat().st_size}
        print(f"{c['name']}: {manifest[c['name']]['bytes'] / 1e9:.2f} GB {manifest[c['name']]['sha256'][:16]}", flush=True)
        json.dump(manifest, open(out_path, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
