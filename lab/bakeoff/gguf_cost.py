"""Weight bytes read per generated token, from a GGUF's tensor table. Decode on the Pi is memory-bound,
so this number sets its speed. Embedding lookups read one row and are skipped (a tied embedding counts
once, as the output head); Gemma's per-layer embedding tables are lookups too; mixture-of-experts expert
tensors count only the experts used per token.

    PYTHONPATH=$LAB/llama.cpp/gguf-py $LAB/venv/bin/python -m lab.bakeoff.gguf_cost --manifest manifest.json
Adds bytes_per_token to each manifest entry.
"""
from __future__ import annotations

import argparse
import json

from gguf import GGUFReader, GGUFValueType


def _field(r: GGUFReader, key: str):
    f = r.fields.get(key)
    if f is None:
        return None
    v = f.parts[f.data[0]]
    return bytes(v).decode() if f.types[0] == GGUFValueType.STRING else v.tolist()[0]


def cost(path: str) -> dict:
    r = GGUFReader(path)
    arch = _field(r, "general.architecture")
    n_exp, n_used = _field(r, f"{arch}.expert_count"), _field(r, f"{arch}.expert_used_count")
    names = {t.name for t in r.tensors}
    head_name = "output.weight" if "output.weight" in names else "token_embd.weight"
    total = head = 0.0
    for t in r.tensors:
        b = float(t.n_bytes)
        if t.name == "token_embd.weight" and head_name == "output.weight":
            continue
        if "per_layer_token_embd" in t.name:
            continue
        if "_exps" in t.name and n_exp:
            b *= n_used / n_exp
        total += b
        if t.name == head_name:
            head = b
    return {"arch": arch, "bytes_per_token": round(total), "head_bytes": round(head),
            "experts": [n_used, n_exp] if n_exp else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    a = ap.parse_args(argv)
    m = json.load(open(a.manifest, encoding="utf-8"))
    for name, e in m.items():
        e.update(cost(e["path"]))
        print(f"{name:20s} {e['arch']:16s} {e['bytes_per_token'] / 1e6:7.0f} MB/token (output head {e['head_bytes'] / 1e6:4.0f})"
              f"  file {e['bytes'] / 1e9:.2f} GB  experts {e['experts']}")
    json.dump(m, open(a.manifest, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
