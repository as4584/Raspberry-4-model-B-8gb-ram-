"""Bookings on the owner's phone (market research 2026-12-03: leading AI receptionists book straight into
the owner's Google/Outlook calendar). Free and local: the Pi serves a private iCalendar feed that Google,
Apple or Outlook Calendar subscribes to. Off unless CALENDAR_TOKEN is set (from Doppler); any other token
gets a plain 404, so the feed's existence isn't revealed."""
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from receptionist.booking import BookingStore
from receptionist.calendar_feed import ics
from receptionist.server import Settings, create_app

T0 = datetime(2026, 11, 19, 19, 0, tzinfo=timezone.utc)          # Thu 2 pm New York


def store_with_bookings(path):
    s = BookingStore(str(path))
    a = s.book("alex", T0, T0 + timedelta(minutes=30), "k1", caller_id="+15550001000")
    s.set_name(a["id"], "Kim; O'Neil, Jr", "+15550001000")
    b = s.book("alex", T0 + timedelta(hours=1), T0 + timedelta(hours=1, minutes=30), "k2", caller_id="+15550002000")
    s.cancel(b["id"], "+15550002000")
    return s, a, b


def test_feed_lists_active_bookings_as_events(tmp_path):
    s, a, b = store_with_bookings(tmp_path / "b.sqlite")
    feed = ics(s.active(), business="LexMakesIt")
    assert feed.startswith("BEGIN:VCALENDAR\r\n") and feed.endswith("END:VCALENDAR\r\n")
    assert feed.count("BEGIN:VEVENT") == 1                       # the cancelled booking is gone
    assert f"UID:{a['id']}@" in feed and b["id"] not in feed
    assert "DTSTART:20261119T190000Z" in feed and "DTEND:20261119T193000Z" in feed
    assert r"SUMMARY:Free call: Kim\; O'Neil\, Jr" in feed       # iCalendar text escaping
    assert "+15550001000" in feed.replace("\r\n ", "")           # the number to call (after unfolding)
    assert all(len(line.encode()) <= 75 for line in feed.split("\r\n"))


def test_empty_calendar_is_still_valid():
    feed = ics([], business="LexMakesIt")
    assert "BEGIN:VEVENT" not in feed and "X-WR-CALNAME:LexMakesIt bookings" in feed


def app_for(tmp_path, monkeypatch, token):
    if token is None:
        monkeypatch.delenv("CALENDAR_TOKEN", raising=False)
    else:
        monkeypatch.setenv("CALENDAR_TOKEN", token)
    store_with_bookings(tmp_path / "s.sqlite")
    return TestClient(create_app(Settings(db_path=str(tmp_path / "s.sqlite"))))


def test_endpoint_is_off_without_a_token(tmp_path, monkeypatch):
    c = app_for(tmp_path, monkeypatch, None)
    assert c.get("/calendar.ics").status_code == 404
    assert c.get("/calendar.ics?token=").status_code == 404


def test_wrong_token_is_a_plain_404(tmp_path, monkeypatch):
    c = app_for(tmp_path, monkeypatch, "a" * 32)
    assert c.get("/calendar.ics?token=" + "b" * 32).status_code == 404
    assert c.get("/calendar.ics").status_code == 404


def test_right_token_serves_the_feed(tmp_path, monkeypatch):
    c = app_for(tmp_path, monkeypatch, "a" * 32)
    r = c.get("/calendar.ics?token=" + "a" * 32)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/calendar")
    assert r.headers.get("cache-control") == "no-store"
    assert "Kim" in r.text and r.text.count("BEGIN:VEVENT") == 1


def test_short_tokens_never_enable_the_feed(tmp_path, monkeypatch):
    c = app_for(tmp_path, monkeypatch, "abc")                     # guessable: refuse to serve
    assert c.get("/calendar.ics?token=abc").status_code == 404
