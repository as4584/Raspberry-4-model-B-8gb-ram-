"""Understander S2: train the student (desktop GPU) and export the Pi bundle.

MiniLM-L6 (Apache-2.0, the encoder she already runs) reads "<asked>: <her words>" [SEP] "<what whisper heard>"
and predicts (1) every act the caller performed (multi-label) and (2) slot tags on the heard words
(name / day / time / digits). One forward pass, int8 ONNX, same size class as today's intent model.

    python -m lab.understand.train_student --labeled s1_labeled.jsonl --heard heard.jsonl \
        --eval lab/understand/eval_ctx.jsonl --out /mnt/c/Users/AlexS/understander-v1
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from lab.understand.dataset import ACT_LIST, TAGS, bio, build, context_text

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LEN = 96


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


class Student(torch.nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.acts = torch.nn.Linear(384, len(ACT_LIST))
        self.tags = torch.nn.Linear(384, len(TAGS))

    def forward(self, input_ids, attention_mask, token_type_ids):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1)
        return self.acts(pooled), self.tags(h)


def encode(tok, rows, dev):
    b = tok([r["context"].split() for r in rows], [r["words"] for r in rows], is_split_into_words=True,
            padding=True, truncation="only_first", max_length=MAX_LEN, return_tensors="pt")
    tag_y = torch.full(b["input_ids"].shape, -100, dtype=torch.long)
    for i, r in enumerate(rows):
        prev = None
        for j, (s, w) in enumerate(zip(b.sequence_ids(i), b.word_ids(i))):
            if s == 1 and w is not None and w != prev and "tags" in r:
                tag_y[i, j] = TAGS.index(r["tags"][w])
            prev = w if s == 1 else None
    act_y = torch.zeros(len(rows), len(ACT_LIST))
    for i, r in enumerate(rows):
        for a in r.get("acts", []):
            act_y[i, ACT_LIST.index(a)] = 1
    return {k: v.to(dev) for k, v in b.items()}, act_y.to(dev), tag_y.to(dev), b


def predict(model, tok, rows, dev):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 128):
            chunk = rows[i:i + 128]
            x, _, _, b = encode(tok, chunk, dev)
            al, tl = model(**x)
            ap = torch.sigmoid(al).cpu().numpy()
            tp = tl.argmax(-1).cpu().numpy()
            for k, r in enumerate(chunk):
                tags, prev = ["O"] * len(r["words"]), None
                for j, (s, w) in enumerate(zip(b.sequence_ids(k), b.word_ids(k))):
                    if s == 1 and w is not None and w != prev:
                        tags[w] = TAGS[tp[k, j]]
                    prev = w if s == 1 else None
                out.append({"probs": ap[k], "tags": tags})
    return out


def metrics(rows, preds):
    top = sum(ACT_LIST[int(p["probs"].argmax())] == r["acts"][0] for r, p in zip(rows, preds))
    inset = sum(r["acts"][0] in {ACT_LIST[i] for i in np.where(p["probs"] > 0.5)[0]} | {ACT_LIST[int(p["probs"].argmax())]}
                for r, p in zip(rows, preds))
    want = [(r, p) for r, p in zip(rows, preds) if any(t.endswith("name") for t in r.get("tags", []))]
    name_ok = sum([t.endswith("name") for t in r["tags"]] == [t.endswith("name") for t in p["tags"]] for r, p in want)
    return {"n": len(rows), "top_act": round(top / len(rows), 3), "act_found": round(inset / len(rows), 3),
            "name_span": f"{name_ok}/{len(want)}"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", nargs="+", required=True)
    ap.add_argument("--heard", nargs="+", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    a = ap.parse_args(argv)
    torch.manual_seed(0); random.seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ENCODER)
    ev = load(a.eval)
    for r in ev:
        r["context"] = context_text(r["asked"], r["she_said"])
        r["words"], r["tags"] = bio(r["heard"], r.get("slots", {}))
    labeled = [r for p in a.labeled for r in load(p)]
    heard = [r for p in a.heard for r in load(p)]
    train, dv = build(labeled, heard, eval_lines={r["heard"].lower().strip() for r in ev})
    print(f"train {len(train)} dev {len(dv)} eval {len(ev)}", flush=True)

    model = Student(AutoModel.from_pretrained(ENCODER)).to(dev)
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": 5e-5},
                             {"params": list(model.acts.parameters()) + list(model.tags.parameters()), "lr": 1e-3}],
                            weight_decay=0.01)
    bce, ce = torch.nn.BCEWithLogitsLoss(), torch.nn.CrossEntropyLoss(ignore_index=-100)
    best, best_state = -1.0, None
    for ep in range(a.epochs):
        model.train()
        random.shuffle(train)
        for i in range(0, len(train), 32):
            x, ay, ty, _ = encode(tok, train[i:i + 32], dev)
            al, tl = model(**x)
            loss = bce(al, ay) + ce(tl.reshape(-1, len(TAGS)), ty.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        m_dev, m_ev = metrics(dv, predict(model, tok, dv, dev)), metrics(ev, predict(model, tok, ev, dev))
        print(f"epoch {ep}: dev {m_dev} eval {m_ev}", flush=True)
        if m_dev["top_act"] > best:
            best, best_state = m_dev["top_act"], {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    preds = predict(model, tok, ev, dev)
    wrong = [{"id": r["id"], "asked": r["asked"], "heard": r["heard"], "want": r["acts"][0],
              "got": ACT_LIST[int(p["probs"].argmax())], "p": round(float(p["probs"].max()), 2)}
             for r, p in zip(ev, preds) if ACT_LIST[int(p["probs"].argmax())] != r["acts"][0]]
    final = {"dev": metrics(dv, predict(model, tok, dv, dev)), "eval": metrics(ev, preds),
             "eval_fresh": metrics([r for r in ev if r["source"] == "fresh"],
                                   [p for r, p in zip(ev, preds) if r["source"] == "fresh"])}
    print("final", json.dumps(final), flush=True)
    export(model, tok, Path(a.out), final, wrong, len(train))


def export(model, tok, out, final, wrong, n_train):
    shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    tok.save_pretrained(out / "tokenizer")
    model = model.cpu().eval()
    ex = tok(["confirm:", "Want", "me", "to", "book", "it?"], ["yeah", "do", "it"], is_split_into_words=True, return_tensors="pt")
    torch.onnx.export(model, (ex["input_ids"], ex["attention_mask"], ex["token_type_ids"]), str(out / "understander.onnx"),
                      input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["act_logits", "tag_logits"],
                      dynamic_axes={n: {0: "b", 1: "t"} for n in ("input_ids", "attention_mask", "token_type_ids", "tag_logits")}
                      | {"act_logits": {0: "b"}}, opset_version=17, dynamo=False)
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(out / "understander.onnx"), str(out / "understander.int8.onnx"), weight_type=QuantType.QInt8)
    (out / "understander.onnx").unlink()
    meta = {"encoder": ENCODER, "license": "Apache-2.0", "acts": ACT_LIST, "tags": TAGS, "max_len": MAX_LEN,
            "train_size": n_train, "scores": final, "eval_wrong": wrong}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("exported", out, flush=True)


if __name__ == "__main__":
    main()
