"""Call summaries in the owner's alert (market research 2026-12-03: leading AI receptionists send the owner a
summary of every call). Ours is built from what the receptionist decided - the topics she answered and how
the call ended - never from the caller's words, so it keeps the rule that callers' words are not sent or logged.
Bookings now alert too (before, only saved messages did)."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from receptionist.booking import BookingStore
from receptionist.brain import Brain
from receptionist.notify import webhook_notifier
from tests.test_brain import CALLER, FakeIntents, NOW, talk


@pytest.fixture
def brain(tmp_path):
    from pathlib import Path
    from receptionist.profile import load_profile
    prof = load_profile(str(Path(__file__).resolve().parents[1] / "deploy" / "business_profile.json"))
    sent = []
    b = Brain(BookingStore(str(tmp_path / "b.sqlite")), intents=FakeIntents(), clock=lambda: NOW, profile=prof,
              on_message=sent.append)
    b.sent = sent
    return b


def leave_message(brain, *before):
    talk(brain, *before, "Can you take a message for Alex?", "Kim Tran", "Yes",
         "Tell him my flamingo website is down, it's urgent")
    if brain._msg.get("call1"):
        talk(brain, "Yes")
    return brain.sent[-1]


def test_message_alert_carries_topics_and_outcome_not_words(brain):
    alert = leave_message(brain, "How much is a website?")
    assert alert["kind"] == "message" and alert["name"] == "Kim Tran"
    s = alert["summary"].lower()
    assert "price" in s and "message" in s and "urgent" in s
    assert "flamingo" not in json.dumps(alert).lower()          # never the caller's words


def test_booking_sends_an_alert_with_the_time(brain):
    r = talk(brain, "Hi, I want to know what your availability is like.", "How about tomorrow?",
             "Two in the afternoon works.", "Yes please.")
    assert r[-1].action == "booked"
    alert = brain.sent[-1]
    assert alert["kind"] == "booking" and alert["callback"] == CALLER
    assert "Thu" in alert["when"] and "2:00 PM" in alert["when"]
    assert "booked" in alert["summary"].lower()


def test_webhook_forwards_summary_kind_and_when_but_never_the_body():
    got = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    n = webhook_notifier({"NOTIFY_URL": f"http://127.0.0.1:{srv.server_port}/lead"})
    n({"name": "Kim", "callback": "2015550177", "urgent": False, "language": "en", "kind": "booking",
       "when": "Thu Nov 19, 2:00 PM", "summary": "Asked about price. Booked a free call.", "body": "secret words"})
    for _ in range(50):
        if got:
            break
        time.sleep(0.05)
    srv.shutdown()
    assert got[0]["summary"] == "Asked about price. Booked a free call." and got[0]["kind"] == "booking"
    assert got[0]["when"] == "Thu Nov 19, 2:00 PM" and "body" not in got[0]
