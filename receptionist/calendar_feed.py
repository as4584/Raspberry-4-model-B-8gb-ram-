"""Bookings as a private iCalendar feed the owner's phone subscribes to (Google, Apple, Outlook Calendar).

Free and local: no calendar API, no account. GET /calendar.ics?token=... serves the active bookings; it is
off unless CALENDAR_TOKEN (from Doppler, never git) is set and at least MIN_TOKEN characters long, and a
missing or wrong token gets a plain 404. Events carry the caller's name and number, never their words."""
from __future__ import annotations

import hmac
from datetime import datetime, timezone

MIN_TOKEN = 24


def token_ok(expected: str | None, given: str | None) -> bool:
    if not expected or len(expected) < MIN_TOKEN or not given:
        return False
    return hmac.compare_digest(expected.encode(), given.encode())


def _text(value: str) -> str:
    return value.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\r", "").replace("\n", "\\n")


def _fold(line: str) -> list[str]:
    """RFC 5545: lines over 75 octets continue on the next line after one space."""
    out, cur = [], ""
    for ch in line:
        if len((cur + ch).encode()) > (75 if not out else 74):
            out.append(cur)
            cur = ""
        cur += ch
    out.append(cur)
    return [out[0]] + [" " + x for x in out[1:]]


def _utc(iso: str) -> str:
    return datetime.fromisoformat(iso).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def ics(bookings: list[dict], business: str = "Receptionist", now: datetime | None = None) -> str:
    stamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//pi-local-receptionist//calendar feed//EN",
             "CALSCALE:GREGORIAN", "METHOD:PUBLISH", f"X-WR-CALNAME:{_text(business)} bookings",
             "REFRESH-INTERVAL;VALUE=DURATION:PT15M", "X-PUBLISHED-TTL:PT15M"]
    for b in bookings:
        who = b.get("name") or "caller"
        number = b.get("caller_id") or "unknown number"
        desc = f"Booked by the receptionist. Call {who} at {number}."
        if b.get("code"):
            desc += f" Booking code {b['code']}."
        lines += ["BEGIN:VEVENT", f"UID:{b['id']}@pi-local-receptionist", f"DTSTAMP:{stamp}",
                  f"DTSTART:{_utc(b['starts'])}", f"DTEND:{_utc(b['ends'])}",
                  f"SUMMARY:{_text('Free call: ' + who)}", f"DESCRIPTION:{_text(desc)}",
                  "BEGIN:VALARM", "ACTION:DISPLAY", f"DESCRIPTION:{_text('Free call: ' + who)}",
                  "TRIGGER:-PT10M", "END:VALARM", "END:VEVENT"]
    lines.append("END:VCALENDAR")
    return "".join(x + "\r\n" for line in lines for x in _fold(line))
