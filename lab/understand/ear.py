"""Understander S1 ear: what would she actually hear? Each teacher line is spoken by a Piper caller voice (not
hers), squeezed through the phone line (8 kHz u-law, optional hiss), brought back to 16 kHz exactly like
receptionist.audio, and transcribed by the live model (ggml-base.en-q5_1) with the live daemon's settings:
greedy, no temperature fallback, no context, audio_ctx_for(seconds), max_tokens = ceil(8/s) + 10.

Desktop only (pywhispercpp + piper-tts in ~/pi-model-lab/ear-venv; voices and model copied from the Pi):
    python -m lab.understand.ear --inp s1_text.jsonl --out s1_heard.jsonl --voices DIR --model FILE --jobs 6
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import zlib
from pathlib import Path

from receptionist.audio import audio_ctx_for, clean_whisper_output, mulaw_from_pcm16, pcm16_from_mulaw, resample_pcm16

VOICES = ["en_US-ryan-medium", "en_US-amy-medium", "en_GB-alan-medium", "en_US-john-medium",
          "en_US-kristin-medium", "en_US-norman-medium"]
NOISE = [0.0, 0.0, 0.003, 0.006, 0.012]


def condition(text: str, seed: int) -> dict:
    rng = random.Random(zlib.crc32(f"{seed}:{text}".encode()))
    return {"voice": rng.choice(VOICES), "rate": round(rng.uniform(0.85, 1.25), 2), "noise": rng.choice(NOISE)}


def phone_line(pcm: bytes, sr: int, noise: float, rng: random.Random) -> bytes:
    """Caller audio -> 8 kHz (+ hiss) -> u-law -> what the Pi decodes -> 16 kHz PCM for whisper."""
    import array
    line = resample_pcm16(pcm, sr, 8000)
    if noise > 0:
        a = array.array("h", line)
        amp = 32767 * noise
        for i in range(len(a)):
            a[i] = max(-32768, min(32767, int(a[i] + rng.gauss(0, amp))))
        line = a.tobytes()
    return resample_pcm16(pcm16_from_mulaw(mulaw_from_pcm16(line)), 8000, 16000)


def decode_budget(seconds: float) -> tuple[int, int]:
    return audio_ctx_for(seconds), math.ceil(seconds * 8) + 10


_W = {}


def _init(voices: str, model: str) -> None:
    from piper import PiperVoice
    _W["voices"] = {v: PiperVoice.load(str(Path(voices) / f"{v}.onnx")) for v in VOICES}
    _W["model"] = model


def _asr():
    # A fresh decoder per line, as native/whisper_daemon.cpp does: pywhispercpp reuses one whisper state, and a
    # reused state with a changing audio_ctx decodes the same audio differently (desktop check, 2026-12-04).
    from pywhispercpp.model import Model
    return Model(_W["model"], n_threads=2, print_realtime=False, print_progress=False, redirect_whispercpp_logs_to=None)


def _speak(voice, text: str, rate: float) -> tuple[bytes, int]:
    from piper import SynthesisConfig
    cfg = SynthesisConfig(length_scale=1 / rate, noise_scale=0.75, noise_w_scale=0.9)
    chunks = list(voice.synthesize(text, syn_config=cfg))
    return b"".join(c.audio_int16_bytes for c in chunks), chunks[0].sample_rate


def transcribe(pcm16: bytes) -> str:
    """16 kHz PCM -> text, with the live daemon's budget and the live server's cleanup."""
    import numpy as np
    ctx, cap = decode_budget(len(pcm16) / 2 / 16000)
    audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
    segs = _asr().transcribe(audio, language="en", no_context=True, temperature=0.0, temperature_inc=0.0,
                             audio_ctx=ctx, max_tokens=cap)
    text = clean_whisper_output("\n".join(s.text for s in segs))
    return re.sub(r"\s*[\[(][^\])]{1,20}[\])]\s*", " ", text).strip()


def hear(row: dict) -> dict:
    c = condition(row["text"], row.get("seed", 0))
    pcm, sr = _speak(_W["voices"][c["voice"]], row["text"], c["rate"])
    pcm16 = phone_line(pcm, sr, c["noise"], random.Random(zlib.crc32(row["text"].encode())))
    return {**row, "heard": transcribe(pcm16), **c, "seconds": round(len(pcm16) / 2 / 16000, 2)}


def main() -> None:
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voices", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    done = set()
    if Path(a.out).exists():
        done = {(r["asked"], r["text"]) for r in map(json.loads, open(a.out, encoding="utf-8")) if r}
    rows = [r for r in map(json.loads, open(a.inp, encoding="utf-8")) if (r["asked"], r["text"]) not in done]
    rows = rows[:a.limit] if a.limit else rows
    with Pool(a.jobs, _init, (a.voices, a.model)) as pool, open(a.out, "a", encoding="utf-8") as f:
        for i, r in enumerate(pool.imap_unordered(hear, rows, chunksize=8)):
            f.write(json.dumps(r) + "\n")
            if i % 500 == 0:
                f.flush(); print(i, len(rows), flush=True)


if __name__ == "__main__":
    main()
