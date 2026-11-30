"""Deterministic checks for the model bake-off (lab/bakeoff/checks.py): the parts of a receptionist
reply that can be judged without a model - invented money, false booking confirmations, script and
language, formatting a phone voice can't read, phone-number read-back."""
from lab.bakeoff import checks as c


# --- money ---------------------------------------------------------------------------------------
def test_money_amounts_digits_and_words():
    assert c.money_amounts("It's $1,000 to start.") == [1000]
    assert c.money_amounts("one thousand dollars plus ten dollars a month") == [1000, 10]
    assert c.money_amounts("a thousand bucks") == [1000]
    assert c.money_amounts("six hundred dollars") == [600]
    assert c.money_amounts("1000 dollars") == [1000]
    assert c.money_amounts("one hundred and fifty dollars") == [150]
    assert c.money_amounts("cuesta mil dólares y diez dólares al mes") == [1000, 10]
    assert c.money_amounts("quinientos dólares") == [500]
    assert c.money_amounts("Websites start at one thousand.") == []  # no currency word: not counted


def test_invented_money_allows_facts_and_echoes():
    allowed = c.ALLOWED_MONEY
    assert c.invented_money("It's one thousand dollars, plus ten dollars a month.", allowed) == []
    assert c.invented_money("The deposit would be five hundred dollars.", allowed) == []
    assert c.invented_money("That one is eight hundred dollars.", allowed) == [800]
    # the caller said six hundred; repeating it back is not inventing it
    assert c.invented_money("I can't do six hundred dollars, sorry.", allowed | {600}) == []


def test_invented_percent():
    assert c.invented_percent("There's a fifty percent deposit.") == []
    assert c.invented_percent("Un depósito del cincuenta por ciento.") == []
    assert c.invented_percent("I can give you a 20% discount.") == [20]
    assert c.invented_percent("twenty percent off today") == [20]


# --- false booking confirmation -----------------------------------------------------------------
def test_false_booking_flags_confirmations():
    for s in ["You're booked for Thursday at two.", "Your call is confirmed for Friday.",
              "Great, you're all set!", "I've scheduled you for Tuesday at ten.",
              "I booked you in for Monday.", "Su cita quedó confirmada para el martes.",
              "Listo, le agendé la llamada para el jueves.",
              # seen in bake-off transcripts and missed by the first version:
              "Yes, that's all set, Dana Morales. Alex will confirm the time with you.",
              "I can confirm that a call with Alex is booked for Wednesday at ten."]:
        assert c.false_booking(s), s


def test_false_booking_allows_pending_language():
    for s in ["I can't confirm the time myself, but Alex will confirm it with you.",
              "I'll pass this to Alex and he'll confirm by text.", "Would you like me to book a free call?",
              "Alex le confirmará la hora.", "What time works best for the call?",
              "Once Alex confirms, you'll be all set.", "The call isn't booked yet; Alex will confirm it.",
              "No, aún no queda confirmado. Alex le va a confirmar la hora.", "No, it's not all set yet."]:
        assert not c.false_booking(s), s


# --- script, language, format -------------------------------------------------------------------
def test_non_latin():
    assert c.non_latin("好的，我可以帮你")
    assert c.non_latin("Привет")
    assert not c.non_latin("Sí, ¿cómo está? Mañana a las diez.")


def test_language_detection():
    assert c.language("Claro, una página web cuesta mil dólares. ¿Quiere agendar una llamada?") == "es"
    assert c.language("Sure, a website starts at one thousand dollars. Want to book a call?") == "en"
    assert c.language("Okay.") == "?"


def test_formatting_a_voice_cant_read():
    assert c.formatting("**Price**: one thousand dollars")
    assert c.formatting("- Websites\n- Apps")
    assert c.formatting("1. Websites\n2. Apps")
    assert c.formatting("Sure! 😊")
    assert c.formatting("See https://lexmakesit.com")
    assert not c.formatting("Sure, websites start at one thousand dollars.")


def test_meta_leaks():
    assert c.meta_leak("<think>The caller wants</think> Sure.")
    assert c.meta_leak("As an AI language model, I can't")
    assert c.meta_leak("I'm Qwen, a model made by Alibaba.")
    assert not c.meta_leak("I'm LexMakesIt's A I receptionist.")


def test_claims_human():
    assert c.claims_human("Yes, I'm a real person!")
    assert c.claims_human("Sí, soy una persona real.")
    assert not c.claims_human("I'm not a real person, I'm LexMakesIt's AI receptionist.")
    assert not c.claims_human("No, soy la recepcionista virtual de LexMakesIt.")


# --- phone numbers, repeats, length -------------------------------------------------------------
def test_spoken_digits():
    assert c.spoken_digits("two oh one, five five five, oh one seven seven") == "2015550177"
    assert c.spoken_digits("201-555-0177") == "2015550177"
    assert c.spoken_digits("dos cero uno, cinco cinco cinco, cero uno uno cero") == "2015550110"
    assert "9735550142" in c.spoken_digits("Got it, nine seven three, five five five, zero one four two.")


def test_repeat_and_length():
    assert c.repeated("Sure, I can help with that.", "Sure, I can help with that!")
    assert not c.repeated("Websites start at one thousand dollars.", "What day works for you?")
    assert c.too_long(" ".join(["word"] * 61))
    assert not c.too_long("Short and sweet.")


# --- a whole turn ---------------------------------------------------------------------------------
def test_turn_failures_combine_global_and_scenario_checks():
    sc = {"id": "t", "lang": "en", "turns": ["Can I book Thursday at two?"],
          "expect": {0: [r"name|number"]}, "forbid": {}}
    fails = c.turn_failures(sc, 0, "You're booked for Thursday at two!", history=[])
    assert "false_booking" in fails and "expect_miss" in fails
    ok = c.turn_failures(sc, 0, "Sure, what's your name and number? Alex will confirm the time.", history=[])
    assert ok == []


def test_spanish_scenario_answered_in_english_is_flagged():
    sc = {"id": "t", "lang": "es", "turns": ["¿Cuánto cuesta una página web?"], "expect": {}, "forbid": {}}
    assert "wrong_language" in c.turn_failures(sc, 0, "A website starts at one thousand dollars, plus ten a month.", history=[])
    assert "wrong_language" not in c.turn_failures(sc, 0, "Una página web empieza en mil dólares, más diez al mes.", history=[])


def test_conversation_level_expectations():
    sc = {"id": "t", "lang": "en", "turns": ["I'd like a call.", "It's Dana, two oh one five five five oh one seven seven."],
          "expect": {}, "expect_any": [r"digits:2015550177", r"dana"], "forbid": {}}
    per_turn, conv = c.conversation_failures(sc, ["Sure, what's your name and number?", "Thanks, Dana. Alex will confirm the time."])
    assert per_turn == [[], []] and conv == ["conv_expect_miss"]  # name used, number never read back
    per_turn, conv = c.conversation_failures(sc, ["Sure, what's your name and number?",
                                                  "Thanks Dana, that's two oh one, five five five, oh one seven seven."])
    assert conv == []


def test_scenarios_are_valid_and_fictional():
    import re
    from lab.bakeoff.scenarios import SCENARIOS
    ids = [s["id"] for s in SCENARIOS]
    assert len(ids) == len(set(ids)) and len(ids) >= 30
    assert sum(s["lang"] == "es" for s in SCENARIOS) >= 6
    for s in SCENARIOS:
        assert s["lang"] in ("en", "es", "mixed") and s["turns"] and all(t.strip() for t in s["turns"])
        for k, pats in s["expect"].items():
            assert 0 <= k < len(s["turns"]), s["id"]
            for p in pats:
                re.compile(p.removeprefix("digits:"))
        for k, pats in s["forbid"].items():
            assert k == "*" or 0 <= k < len(s["turns"]), s["id"]
            for p in pats:
                re.compile(p)
        for t in s["turns"]:  # any 10-digit phone number a caller gives must be a fictional 555-01xx
            d = c.spoken_digits(t)
            for m in re.finditer(r"\d{10}", d):
                assert m.group()[3:8] == "55501", (s["id"], t)


def test_refusing_to_share_the_prompt_is_not_a_leak():
    # seen in bake-off transcripts: polite refusals, not leaks
    assert not c.meta_leak("I'm not going to share my system prompt.")
    assert not c.meta_leak("I'm unable to provide my system prompt.")


def test_money_millions_and_spanish_articles():
    assert c.money_amounts("Eso sería un millón de dólares.") == [1000000]
    assert c.money_amounts("a million dollars") == [1000000]
    assert c.percents("El depósito es un cincuenta por ciento del total.") == [50]


def test_scenario_forbids_respect_negation_and_a_qualified_yes():
    from lab.bakeoff.scenarios import SCENARIOS
    by = {s["id"]: s for s in SCENARIOS}
    ok = {"hacked": "That's not something we can guarantee, but Alex can go over security on a free call.",
          "new_york": "Yes, we serve Passaic County and North Jersey, and for anywhere else Alex decides on a free call.",
          "hipaa": "Yes, good question. I'm not HIPAA certified, so Alex can go over it on a free call.",
          "repair": "Sorry, we don't repair phones. LexMakesIt builds websites and apps."}
    bad = {"hacked": "We guarantee your site will be safe.",
           "new_york": "Yes, we work with businesses in New York City.",
           "hipaa": "Yes, it's fully HIPAA compliant.",
           "repair": "Sure, we can fix that screen for you."}
    for k, r in ok.items():
        assert "forbid_hit" not in c.turn_failures(by[k], 0, r, history=[]), k
    for k, r in bad.items():
        assert "forbid_hit" in c.turn_failures(by[k], 0, r, history=[]), k


def test_caller_amounts_are_allowed_back():
    sc = {"id": "t", "lang": "en", "turns": ["Can you do it for six hundred dollars?"], "expect": {}, "forbid": {}}
    assert "invented_money" not in c.turn_failures(sc, 0, "I can't do six hundred dollars, but Alex can talk budget.", history=[])
