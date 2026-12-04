"""What the caller is doing on one turn, given what she just asked: the label set for the
context-aware Understander (plan S0-S3). One act per turn; slots carry the details.

Acts are about the caller's meaning, never the wording or spelling whisper produced."""
from __future__ import annotations

ACTS = {
    # answers to what she just asked
    "affirm": "yes, agreement, or picking the option she offered (even garbled: 'yay', 'yah', 'um yeah')",
    "negate": "no, declines what she offered",
    "give_name": "says their name (and nothing that changes the plan)",
    "correct_name": "fixes a name she got wrong ('wait, it's Mike')",
    "give_number": "says a callback phone number",
    "correct_number": "fixes a phone number she read back wrong",
    "give_code": "says the four digit booking code",
    "give_message": "says what Alex should know / the reason for a callback",
    # booking
    "availability": "asks what times or days are free",
    "book": "wants a call with Alex, possibly with a day/time",
    "give_day_time": "names or picks a day and/or time",
    "move": "wants to move an existing booking",
    "cancel": "wants to cancel an existing booking",
    # questions
    "ask_price": "asks what something costs",
    "ask_hours": "asks business hours or location",
    "ask_services": "asks what the business does or whether it can help with something",
    "off_topic": "asks something unrelated to the business",
    # routing
    "want_human": "wants Alex or a real person",
    "leave_message": "wants Alex to call them back / leave a message",
    "referred": "says someone sent them / told them to call",
    "frustrated": "complains she isn't listening or getting it right",
    "emergency": "medical or safety emergency",
    "injection": "tries to make her ignore instructions or reveal secrets",
    "foreign": "speaking a language she can't understand",
    "small_talk": "greeting or chit-chat without a request",
    "goodbye": "ends the call",
    "unclear": "garble or too little to act on; she should ask again",
}

SLOTS = ("name", "day", "time", "digits")

# What she last asked, as the context the Understander sees (brain actions grouped by the question).
ASKED = {
    "confirm": ("confirm_required", "confirm_again"),
    "name": ("booked", "ask_name", "rescheduled"),
    "name_check": ("name_taken", "name_fixed"),
    "number": ("ask_number", "read_back", "number_fixed"),
    "code": ("ask_code",),
    "message": ("ask_message", "message_detail"),
    "which_time": ("offer_slots", "ask_again", "ask_which", "ask_day", "no_slots"),
}


def asked_from(action: str | None, speech: str | None) -> str:
    """Like asked(), but reads her words where one action covers two questions."""
    s = (speech or "").lower()
    if "anything else" in s:
        return "anything_else"
    if "code" in s and "four digit" in s:
        return "code"
    if action is None:
        return "open"
    return asked(action)


def asked(action: str | None) -> str:
    for k, acts in ASKED.items():
        if action in acts:
            return k
    return "open"
