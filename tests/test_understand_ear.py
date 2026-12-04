"""Understander S1 ear: a caller line goes through the same phone line her live ASR hears (8 kHz u-law, line
hiss, back to 16 kHz the way receptionist.audio does it) with the live daemon's decode budget."""
import random
import struct

from lab.understand.ear import condition, decode_budget, phone_line


def test_condition_is_repeatable_per_line_and_varies_across_lines():
    assert condition("yeah do it", 0) == condition("yeah do it", 0)
    assert len({condition(f"line {i}", 0)["voice"] for i in range(60)}) > 3
    c = condition("x", 0)
    assert 0.8 <= c["rate"] <= 1.3 and c["noise"] >= 0


def test_phone_line_returns_16k_pcm_of_the_right_length():
    tone = struct.pack("<" + "h" * 22050, *[int(8000 * ((i // 50) % 2 * 2 - 1)) for i in range(22050)])
    out = phone_line(tone, 22050, noise=0.01, rng=random.Random(1))
    assert abs(len(out) // 2 - 16000) <= 4                 # one second at 16 kHz, 16-bit


def test_decode_budget_matches_the_live_daemon():
    assert decode_budget(2.0) == (164, 26)                  # audio_ctx_for(2.0), ceil(2*8)+10
