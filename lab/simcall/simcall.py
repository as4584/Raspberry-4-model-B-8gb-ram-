"""Simulated phone calls against a LAB receptionist on the Pi, over the real voice path.

A caller line (typed by Claude in a session, or by a local model overnight) is spoken by a Piper voice that
is not hers, degraded to a phone line (8 kHz u-law, optional noise, speed), streamed in real time over the
same media WebSocket the phone path uses, heard by her real ASR (resident whisper, as the service), answered
by the brain, and the reply returned with what she heard. At the end: the lab DB's bookings and messages and
the owner alerts she fired. Nothing touches the live service: own process, own port, throwaway DB, review
and alerts captured in a lab folder; the caller ID is the owner-approved test number.

    guard.sh python3 simcall.py --code /var/tmp/lab/gaps --port 8097      # on the Pi, binds 127.0.0.1
    python3 simcall.py client start [voice] [rate] [noise]                # -> call id
    echo "caller words" | python3 simcall.py client say CALL
    python3 simcall.py client end CALL
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import random
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CALLER = "+15550001000"                       # owner-approved test number (review mode is on for it only)
SPEECH = "/opt/pi-receptionist/speech"
VOICES = Path.home() / "models"
SILENCE = bytes([0xFF]) * 160
PI_ENV = {                                    # the live service's voice settings (paths only, no secrets)
    "VOICE_BACKEND": "local", "WHISPER_CLI": f"{SPEECH}/whisper/whisper-cli",
    "WHISPER_DAEMON": f"{SPEECH}/whisper/whisper-daemon", "WHISPER_MODEL": f"{SPEECH}/models/ggml-base.en-q5_1.bin",
    "PIPER_RESIDENT": "1", "PIPER_CLI": f"{SPEECH}/piper/piper", "PIPER_MODEL": f"{SPEECH}/models/en_US-lessac-medium.onnx",
    "PIPER_NOISE_SCALE": "0.8", "PIPER_NOISE_W": "0.9", "PIPER_LENGTH_SCALE": "0.95",
    "BRAIN_DIR": f"{SPEECH}/brain", "REQUIRE_CALLER_ID": "1",
    # Claude composes each caller line between turns; that pause is not a silent caller. Lab only.
    "IDLE_HANGUP_S": "300",
}


def voice_path(name: str) -> str:
    for d in ("piper-callers", "piper-cand", "es", "piper"):
        p = VOICES / d / f"{name}.onnx"
        if p.is_file():
            return str(p)
    raise SystemExit(f"no caller voice {name}")


# ---- caller audio --------------------------------------------------------------------------------------
def caller_audio(text: str, voice: str, rate: float, noise: float, rng: random.Random) -> bytes:
    """Piper (not her voice) -> 8 kHz u-law with optional line hiss. rate > 1 talks faster."""
    sys.path.insert(0, ARGS.code)
    from receptionist.audio import mulaw_from_pcm16, resample_pcm16
    with tempfile.TemporaryDirectory(prefix="simcall-") as d:
        out = Path(d) / "c.wav"
        subprocess.run([PI_ENV["PIPER_CLI"], "--model", voice_path(voice), "--output_file", str(out),
                        "--length_scale", f"{1 / max(0.5, rate):.2f}", "--noise_scale", "0.75", "--noise_w", "0.9"],
                       input=(" ".join(text.split()) + "\n").encode(), capture_output=True, timeout=60, check=True)
        with wave.open(str(out), "rb") as f:
            raw, sr = f.readframes(f.getnframes()), f.getframerate()
    pcm = resample_pcm16(raw, sr, 8000)
    if noise > 0:
        import array
        a = array.array("h", pcm)
        amp = 32767 * noise
        for i in range(len(a)):
            a[i] = max(-32768, min(32767, int(a[i] + rng.gauss(0, amp))))
        pcm = a.tobytes()
    return mulaw_from_pcm16(pcm)


# ---- lab receptionist ---------------------------------------------------------------------------------
def serve_lab(code: str, port: int, lab: str, notify_port: int, cal_token: str, ready) -> None:
    sys.path.insert(0, code)
    os.environ.update(PI_ENV, RECEPTIONIST_DB=f"{lab}/lab.sqlite", REVIEW_DIR=f"{lab}/review", REVIEW_CALLERS=CALLER,
                      NOTIFY_URL=f"http://127.0.0.1:{notify_port}/alert", CALENDAR_TOKEN=cal_token)
    os.environ.pop("NOTIFY_TOKEN", None)
    import logging
    # Every warning/error/traceback of her server goes to a file the grader reads per call.
    logging.basicConfig(level=logging.WARNING, filename=f"{lab}/server.log",
                        format="%(created).3f %(levelname)s %(name)s %(message)s")
    logging.getLogger("receptionist.brain").setLevel(logging.INFO)   # understander labels (never words)
    import uvicorn
    from receptionist.server import Settings, create_app
    app = create_app(Settings(db_path=f"{lab}/lab.sqlite", dev_allow_unsigned=True, wss_url="wss://localhost/twilio/media"))
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))

    def signal():
        while not srv.started:
            time.sleep(0.05)
        ready.set()
    threading.Thread(target=signal, daemon=True).start()
    srv.run()


class Call:
    """Acts as Asterisk on /asterisk/media (the live call path): MEDIA_START, then a continuous 20 ms u-law
    stream (silence unless the caller talks); her audio, MARK_MEDIA and HANGUP come back on the socket."""

    def __init__(self, cid: str, voice: str, rate: float, noise: float):
        import queue
        from websockets.sync.client import connect
        self.cid, self.voice, self.rate, self.noise = cid, voice, rate, noise
        self.rng = random.Random(cid)
        self.ended = False
        self.out = queue.Queue()
        self.heard_audio: list[tuple[float, int]] = []     # (arrival time, bytes) of her audio
        self.marks: list[tuple[float, str]] = []
        self.ws = connect(f"ws://127.0.0.1:{ARGS.lab_port}/asterisk/media?caller=%2B1{CALLER[2:]}",
                          open_timeout=10, max_size=None)
        self.ws.send(json.dumps({"event": "MEDIA_START", "channel_id": cid}))
        threading.Thread(target=self._reader, daemon=True).start()
        threading.Thread(target=self._sender, daemon=True).start()
        self.greeting = self._wait_reply(since=time.monotonic(), want=lambda n: n == "greeting", quiet_s=30)

    def _reader(self):
        while True:
            try:
                msg = self.ws.recv()
            except Exception:
                self.ended = True
                return
            now = time.monotonic()
            if isinstance(msg, bytes):
                self.heard_audio.append((now, len(msg)))
                continue
            try:
                cmd = json.loads(msg)
            except ValueError:
                continue
            if cmd.get("command") == "MARK_MEDIA":
                self.marks.append((now, str(cmd.get("correlation_id"))))
            elif cmd.get("command") == "HANGUP":
                self.marks.append((now, "HANGUP"))
                self.ended = True

    def _sender(self):
        t = time.monotonic()
        while not self.ended:
            try:
                f = self.out.get_nowait()
            except Exception:
                f = SILENCE
            try:
                self.ws.send(f)
            except Exception:
                self.ended = True
                return
            t += 0.02
            lag = t - time.monotonic()
            if lag > 0:
                time.sleep(lag)
            else:
                t = time.monotonic()

    def _wait_reply(self, since: float, want, quiet_s: float) -> dict:
        """Wait for her reply's mark (or a hang-up), then for its audio to finish playing in real time."""
        deadline = time.monotonic() + quiet_s
        mark = None
        while time.monotonic() < deadline and not self.ended:
            mark = next((m for m in self.marks if m[0] >= since and want(m[1])), None)
            if mark:
                break
            time.sleep(0.05)
        got = [(t, n) for t, n in self.heard_audio if t >= since]
        first = got[0][0] if got else None
        secs = sum(n for _, n in got) / 8000
        if first:
            end_play = first + secs
            while time.monotonic() < end_play and not self.ended:  # caller listens to her finish
                time.sleep(0.05)
        return {"audio_s": round(secs, 1), "first": first, "mark": mark[1] if mark else None}

    def say(self, text: str) -> dict:
        if self.ended:
            return {"error": "call already ended (she hung up)"}
        before = len(self._review())
        audio = caller_audio(text, self.voice, self.rate, self.noise, self.rng)
        frames = [audio[i:i + 160] for i in range(0, len(audio), 160)]
        t0 = time.monotonic()
        for f in frames:
            self.out.put(f)
        t_end = t0 + len(frames) * 0.02
        while time.monotonic() < t_end:
            time.sleep(0.02)
        r = self._wait_reply(since=t0, want=lambda n: n.startswith("answer") or n == "HANGUP", quiet_s=60)
        time.sleep(0.3)
        turns = self._review()[before:]
        out = {"heard_by_her": [t.get("heard") for t in turns], "actions": [t.get("action") for t in turns],
               "she_said": " ".join(t.get("reply") or "" for t in turns).strip() or None,
               "asr_s": [t.get("asr_s") for t in turns],
               "reply_s": round(r["first"] - t_end, 2) if r["first"] else None, "hung_up": self.ended}
        if not turns:
            out["note"] = "she produced no turn for this line (not heard as speech, or still waiting)"
        return out

    def _review(self) -> list[dict]:
        rows = []
        for p in Path(f"{LAB}/review").glob(f"*-{self.cid}.jsonl"):
            rows += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        return [r for r in rows if r.get("type") == "turn"]

    def end(self) -> dict:
        self.ended = True
        try:
            self.ws.close()
        except Exception:
            pass
        time.sleep(0.5)
        db = sqlite3.connect(f"{LAB}/lab.sqlite")
        db.row_factory = sqlite3.Row
        since = self.started_iso
        books = [dict(r) for r in db.execute("SELECT id, starts, ends, status, name, code FROM bookings "
                                             "WHERE caller_id=? AND rowid > ?", (CALLER, self.book_mark))]
        msgs = [dict(r) for r in db.execute("SELECT name, callback, body, status FROM messages WHERE id > ?",
                                            (self.msg_mark,))]
        from datetime import datetime
        from zoneinfo import ZoneInfo
        for b in books:
            b["starts_local"] = datetime.fromisoformat(b["starts"]).astimezone(ZoneInfo("America/New_York")).strftime("%a %b %d %I:%M %p")
        # The calendar feed must carry every active booking made on this call.
        try:
            feed = urllib.request.urlopen(f"http://127.0.0.1:{ARGS.lab_port}/calendar.ics?token={CAL_TOKEN}", timeout=10).read().decode()
            feed = feed.replace("\r\n ", "")
            for b in books:
                b["in_calendar"] = f"UID:{b['id']}@" in feed
        except Exception as exc:
            for b in books:
                b["in_calendar"] = f"feed error {type(exc).__name__}"
        errors, understood = [], []
        try:
            for line in Path(f"{LAB}/server.log").read_text(errors="replace").splitlines():
                ts = line.split(" ", 1)[0]
                if ts.replace(".", "").isdigit() and float(ts) >= self.t0 and " understander asked=" in line:
                    understood.append(line.split(" understander ", 1)[1][:200])     # labels only
                if ts.replace(".", "").isdigit() and float(ts) >= self.t0 and (" ERROR " in line or " CRITICAL " in line
                                                                               or "Traceback" in line or "Exception" in line):
                    errors.append(line[:300])
        except OSError:
            pass
        return {"bookings": books, "messages": msgs, "alerts": [a for a in ALERTS if a["_t"] >= self.t0],
                "server_errors": errors, "understood": understood, "since": since}


ALERTS: list[dict] = []
CALLS: dict[str, Call] = {}
LOCK = threading.Lock()


class Api(BaseHTTPRequestHandler):
    def _reply(self, code: int, obj) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/alert":                             # the lab receptionist's NOTIFY_URL
            ALERTS.append({**data, "_t": time.time()})
            return self._reply(200, {})
        with LOCK:                                            # one call at a time: whisper owns the CPU
            try:
                if self.path == "/start":
                    cid = f"SIM{int(time.time() * 1000) % 10**9}"
                    db = sqlite3.connect(f"{LAB}/lab.sqlite")
                    book_mark = db.execute("SELECT COALESCE(MAX(rowid),0) FROM bookings").fetchone()[0]
                    msg_mark = db.execute("SELECT COALESCE(MAX(id),0) FROM messages").fetchone()[0]
                    t0 = time.time()
                    c = Call(cid, data.get("voice", "en_US-ryan-medium"), float(data.get("rate", 1.0)), float(data.get("noise", 0.0)))
                    c.book_mark, c.msg_mark, c.t0, c.started_iso = book_mark, msg_mark, t0, time.strftime("%H:%M:%S")
                    CALLS[cid] = c
                    return self._reply(200, {"call": cid, "greeting_audio_s": c.greeting["audio_s"], "greeting_mark": c.greeting["mark"]})
                c = CALLS.get(data.get("call", ""))
                if c is None:
                    return self._reply(404, {"error": "no such call"})
                if self.path == "/say":
                    return self._reply(200, c.say(data["text"]))
                if self.path == "/end":
                    CALLS.pop(c.cid, None)
                    return self._reply(200, c.end())
            except Exception as exc:
                return self._reply(500, {"error": f"{type(exc).__name__}: {exc}"})
        self._reply(404, {"error": "unknown path"})


def client(argv: list[str]) -> None:
    port = int(os.environ.get("SIMCALL_PORT", "8097"))
    cmd = argv[0]
    if cmd == "start":
        body = {"voice": argv[1] if len(argv) > 1 else "en_US-ryan-medium",
                "rate": float(argv[2]) if len(argv) > 2 else 1.0, "noise": float(argv[3]) if len(argv) > 3 else 0.0}
    elif cmd == "say":
        body = {"call": argv[1], "text": sys.stdin.read().strip()}
    else:
        body = {"call": argv[1]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{cmd}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        print(json.dumps(json.load(urllib.request.urlopen(req, timeout=300)), ensure_ascii=False))
    except urllib.error.HTTPError as e:
        print(e.read().decode())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "client":
        client(sys.argv[2:])
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--lab-port", type=int, default=0)
    ap.add_argument("--lab", default="")
    ARGS = ap.parse_args()
    LAB = ARGS.lab or tempfile.mkdtemp(prefix="simcall-", dir="/var/tmp/lab")
    import secrets
    CAL_TOKEN = secrets.token_urlsafe(32)          # throwaway, lab only
    os.makedirs(f"{LAB}/review", exist_ok=True)
    if not ARGS.lab_port:
        s = socket.socket(); s.bind(("127.0.0.1", 0)); ARGS.lab_port = s.getsockname()[1]; s.close()
    api = ThreadingHTTPServer(("127.0.0.1", ARGS.port), Api)
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    ready = ctx.Event()
    proc = ctx.Process(target=serve_lab, args=(ARGS.code, ARGS.lab_port, LAB, ARGS.port, CAL_TOKEN, ready), daemon=True)
    proc.start()
    if not ready.wait(120):
        proc.kill()
        raise SystemExit("lab receptionist did not start")
    print(f"simcall ready: api 127.0.0.1:{ARGS.port}, lab receptionist :{ARGS.lab_port}, lab dir {LAB}", flush=True)
    try:
        api.serve_forever()
    finally:
        proc.kill()
