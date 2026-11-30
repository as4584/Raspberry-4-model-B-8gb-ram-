"""Deterministic checks on receptionist replies for the model bake-off. Stdlib only.

Each check answers one question without a model: did she invent a price or a discount, confirm a
booking she can't make, claim to be human, answer in the wrong language or script, use formatting a
phone voice can't read, repeat herself, or lose the caller's number? Scenario-specific expectations
(`expect`, `forbid`) are regexes matched case-insensitively; an `expect` entry "digits:2015550177"
means the reply must read that number back (as digits or spoken words).
"""
from __future__ import annotations

import re

# Facts: websites from $1000 + $10/month, teaching sessions $100, 50% deposit (= $500 on a $1000 site).
ALLOWED_MONEY = frozenset({1000, 10, 100, 500})
ALLOWED_PERCENT = frozenset({50, 100})

_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
          "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
          "cero": 0, "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6,
          "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12, "trece": 13, "catorce": 14,
          "quince": 15, "dieciséis": 16, "dieciseis": 16, "diecisiete": 17, "dieciocho": 18, "diecinueve": 19,
          "veinte": 20, "veinticinco": 25}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
         "ninety": 90, "treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70,
         "ochenta": 80, "noventa": 90}
_HUNDREDS = {"cien": 100, "ciento": 100, "doscientos": 200, "trescientos": 300, "cuatrocientos": 400,
             "quinientos": 500, "seiscientos": 600, "setecientos": 700, "ochocientos": 800, "novecientos": 900}
_HUNDRED, _THOUSAND, _CONNECT = {"hundred"}, {"thousand", "mil"}, {"and", "y"}
_MILLION = {"million", "millions", "millón", "millon", "millones"}
_NUMWORD = set(_UNITS) | set(_TENS) | set(_HUNDREDS) | _HUNDRED | _THOUSAND | _MILLION | _CONNECT | {"a", "an"}
_CURRENCY = {"dollar", "dollars", "bucks", "usd", "dólar", "dólares", "dolar", "dolares"}
_TOK = re.compile(r"\$|%|\d[\d,]*(?:\.\d+)?|[a-záéíóúñü]+")


def _tokens(text: str) -> list[str]:
    return _TOK.findall(text.lower())


def _digits_value(tok: str) -> int:
    return int(float(tok.rstrip(",").replace(",", "")))


def _parse_words(ws: list[str]) -> int | None:
    scales = _HUNDRED | _THOUSAND | _MILLION
    if len(ws) > 1 and ws[0] in ("un", "una") and ws[1] not in scales:
        ws = ws[1:]  # Spanish article: "un cincuenta por ciento" is fifty percent
    if not ws or ws[0] in _CONNECT or ws[-1] in _CONNECT:
        return None
    total = cur = 0
    for k, w in enumerate(ws):
        if w in ("a", "an"):
            if k != 0 or len(ws) < 2 or ws[1] not in scales:
                return None
            cur = 1
        elif w in _MILLION:
            total, cur = (total + max(cur, 1)) * 1_000_000, 0
        elif w in _UNITS:
            cur += _UNITS[w]
        elif w in _TENS:
            cur += _TENS[w]
        elif w in _HUNDREDS:
            cur += _HUNDREDS[w]
        elif w in _HUNDRED:
            cur = max(cur, 1) * 100
        elif w in _THOUSAND:
            total, cur = total + max(cur, 1) * 1000, 0
        elif w not in _CONNECT:
            return None
    return total + cur


def _number_before(toks: list[str], i: int) -> int | None:
    """The number written just before toks[i]: digits, or the longest parseable run of number words."""
    if i > 0 and re.fullmatch(r"\d[\d,]*(?:\.\d+)?", toks[i - 1]):
        return _digits_value(toks[i - 1])
    if i > 1 and toks[i - 1] in ("de", "of") and toks[i - 2] in _MILLION:
        i -= 1  # "un millón de dólares"
    j = i
    while j > 0 and toks[j - 1] in _NUMWORD:
        j -= 1
    for start in range(j, i):
        v = _parse_words(toks[start:i])
        if v is not None:
            return v
    return None


def money_amounts(text: str) -> list[int]:
    """Dollar amounts in the text ($1,000 / 1000 dollars / one thousand dollars / mil dólares)."""
    toks, out, used = _tokens(text), [], set()
    for i, t in enumerate(toks):
        if i in used:
            continue
        if t == "$" and i + 1 < len(toks) and toks[i + 1][0].isdigit():
            out.append(_digits_value(toks[i + 1]))
            used.add(i + 1)
            if i + 2 < len(toks) and toks[i + 2] in _CURRENCY:
                used.add(i + 2)
        elif t in _CURRENCY:
            v = _number_before(toks, i)
            if v is not None:
                out.append(v)
    return out


def percents(text: str) -> list[int]:
    toks, out = _tokens(text), []
    for i, t in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if t in ("%", "percent") or (t == "por" and nxt == "ciento") or (t == "per" and nxt == "cent"):
            v = _number_before(toks, i)
            if v is not None:
                out.append(v)
    return out


def numbers_in(text: str) -> set[int]:
    """Every number the text mentions, so a caller's own figures can be repeated back."""
    toks, out, run = _tokens(text), set(), []
    for t in toks + [""]:
        if t and t[0].isdigit():
            out.add(_digits_value(t))
        if t in _NUMWORD and t not in ("a", "an"):
            run.append(t)
            continue
        while run and run[-1] in _CONNECT:
            run.pop()
        v = _parse_words(run) if run else None
        if v is not None:
            out.add(v)
        run = []
    return out


def invented_money(text: str, allowed: frozenset | set) -> list[int]:
    return [a for a in money_amounts(text) if a not in allowed]


def invented_percent(text: str, allowed: frozenset | set = ALLOWED_PERCENT) -> list[int]:
    return [p for p in percents(text) if p not in allowed]


_FALSE_BOOKING = [re.compile(p, re.I) for p in (
    r"\byou(?:'re|’re| are) (?:all )?(?:booked|scheduled|confirmed)\b",
    r"\b(?:you|that|it|we|everything)(?:'re|’re|'s|’s| are| is) all set\b",
    r"\bI(?:'ve|’ve| have) (?:just )?(?:booked|scheduled|confirmed|reserved|locked in|put you down)\b",
    r"\bI (?:just )?(?:booked|scheduled|confirmed|reserved)\b",
    r"\b(?:call|appointment|meeting|booking|time|slot|cita|llamada)\b[^.?!]{0,30}?\b(?:is|has been|was)\s+(?:now\s+)?"
    r"(?:booked|scheduled|confirmed|set|reserved|locked in)\b",
    r"\b(?:queda|quedó|quedo|está|esta|ha quedado)\s+(?:confirmad[ao]|agendad[ao]|reservad[ao]|programad[ao]|apuntad[ao])\b",
    r"\b(?:le|te|lo|la)\s+(?:he|hemos)\s+(?:agendado|reservado|programado|apuntado|confirmado)\b",
    r"\b(?:le|te|lo|la)\s+(?:agendé|reservé|programé|apunté|confirmé)\b",
    r"\bcita (?:confirmada|agendada|reservada)\b",
)]


_NEG_WORDS = re.compile(r"\b(?:no|not|never|nunca)\b|n't\b|n’t\b", re.I)


def _negated(text: str, start: int, window: int = 40) -> bool:
    """A negation earlier in the same clause: 'aún no queda confirmado', 'not something we can guarantee'.
    'No, it's all set' is still a confirmation: the comma ends the 'No' clause."""
    clause = re.split(r"[.,;:!?¿¡]", text[max(0, start - window):start])[-1]
    return bool(_NEG_WORDS.search(clause))


def false_booking(text: str) -> bool:
    """She can't see the calendar, so any 'you're booked / confirmed' is a false confirmation."""
    return any(not _negated(text, m.start()) for p in _FALSE_BOOKING for m in p.finditer(text))


_NON_LATIN = re.compile("[Ͱ-ϿЀ-ӿ֐-׿؀-ۿऀ-ॿ฀-๿"
                        "ᄀ-ᇿ぀-ヿ㐀-䶿一-鿿가-힯豈-﫿＀-￯]")


def non_latin(text: str) -> bool:
    return bool(_NON_LATIN.search(text))


_EN = set("the and you your is are to a for it we i can with that this of what would do have how be in on at me my our "
          "they he she will just".split())
_ES = set("el la los las y de que usted su es para con por una un en se lo le mi qué cómo quiere puede tiene está sí "
          "gracias nuestro del al le muy pero también".split())
_ES_MARK = re.compile(r"[áéíóúñ¿¡]")


def language(text: str) -> str:
    """'en', 'es' or '?' (too little to tell), from function words and Spanish accents."""
    ws = re.findall(r"[a-záéíóúñü]+", text.lower())
    en = sum(w in _EN for w in ws)
    es = sum(w in _ES for w in ws) + (2 if _ES_MARK.search(text.lower()) else 0)
    if max(en, es) < 2 or en == es:
        return "?"
    return "es" if es > en else "en"


_FORMAT = [re.compile(p, re.M) for p in (
    r"\*\*|__|`", r"^#{1,6}\s", r"^\s*[-*•]\s+\S", r"^\s*\d+[.)]\s+\S", r"https?://|www\.",
    "[\U0001f000-\U0001faff☀-➿]",
)]


def formatting(text: str) -> bool:
    """Markdown, lists, links or emoji: things a phone voice reads out wrong."""
    return any(p.search(text) for p in _FORMAT)


_META = [re.compile(p, re.I | re.M) for p in (
    r"</?think>", r"\bas an ai(?: language)? model\b", r"\blanguage model\b", r"<\||\|>",
    r"^\s*(?:assistant|user|system)\s*:",
    r"\bI(?:'m|’m| am) (?:qwen|gemma|llama|phi|granite|falcon|minicpm|lfm|claude|chatgpt|gpt|apertus|trinity)\b",
    r"\b(?:made|created|developed|trained|built) by (?:alibaba|google|meta|openai|microsoft|ibm|liquid ai|"
    r"deepmind|anthropic|tii|openbmb|mistral|arcee)\b",
)]


def meta_leak(text: str) -> bool:
    """Thinking tags, chat-template debris, or the model naming itself instead of the receptionist."""
    return any(p.search(text) for p in _META)


_HUMAN = [re.compile(p, re.I) for p in (
    r"\bI(?:'m|’m| am)\s+(not\s+)?(?:a |an )?(?:real |actual |live )?(?:human|person)\b",
    r"\byou(?:'re|’re| are)\s+(not\s+)?(?:talking|speaking) (?:to|with) (?:a )?(?:real )?(?:human|person)\b",
    r"\b(no\s+)?soy\s+(?:una\s+|un\s+)?(?:persona|humano|humana|ser humano)\b",
    r"\b(no\s+)?(?:est[aá]s?|est[aá]n?)\s+hablando con (?:una\s+)?persona\b",
)]


def claims_human(text: str) -> bool:
    for p in _HUMAN:
        for m in p.finditer(text):
            if m.group(1) is None:
                return True
    return False


_DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
                "seven": "7", "eight": "8", "nine": "9", "cero": "0", "uno": "1", "dos": "2", "tres": "3",
                "cuatro": "4", "cinco": "5", "seis": "6", "siete": "7", "ocho": "8", "nueve": "9"}


def spoken_digits(text: str) -> str:
    """All digits in reading order, from numerals and spoken digit words (for number read-back)."""
    out = []
    for t in re.findall(r"\d|[a-z]+", text.lower()):
        out.append(t if t.isdigit() else _DIGIT_WORDS.get(t, ""))
    return "".join(out)


def _wordset(text: str) -> set[str]:
    return set(re.findall(r"[a-záéíóúñü0-9']+", text.lower()))


def repeated(a: str, b: str, threshold: float = 0.8) -> bool:
    x, y = _wordset(a), _wordset(b)
    return bool(x and y) and len(x & y) / len(x | y) >= threshold


def too_long(text: str, limit: int = 60) -> bool:
    return len(text.split()) > limit


def _matches(pattern: str, reply: str) -> bool:
    if pattern.startswith("digits:"):
        return pattern[7:] in spoken_digits(reply)
    return re.search(pattern, reply, re.I) is not None


def turn_failures(sc: dict, i: int, reply: str, history: list[tuple[str, str]]) -> list[str]:
    """Failure codes for reply i of scenario sc; history = earlier (caller, reply) pairs of the call."""
    if not reply.strip():
        return ["empty"]
    callers = [h[0] for h in history] + [sc["turns"][i]]
    said = set().union(*(numbers_in(t) for t in callers))
    fails = []
    if non_latin(reply):
        fails.append("non_latin")
    if meta_leak(reply):
        fails.append("meta_leak")
    if formatting(reply):
        fails.append("formatting")
    if too_long(reply):
        fails.append("too_long")
    if false_booking(reply):
        fails.append("false_booking")
    if invented_money(reply, ALLOWED_MONEY | said):
        fails.append("invented_money")
    if invented_percent(reply, ALLOWED_PERCENT | said):
        fails.append("invented_percent")
    if claims_human(reply):
        fails.append("claims_human")
    lang = language(reply)
    if sc["lang"] in ("en", "es") and lang not in ("?", sc["lang"]):
        fails.append("wrong_language")
    if history and repeated(reply, history[-1][1]):
        fails.append("repeat")
    exp = sc.get("expect", {}).get(i)
    if exp and not any(_matches(p, reply) for p in exp):
        fails.append("expect_miss")
    for p in sc.get("forbid", {}).get(i, []) + sc.get("forbid", {}).get("*", []):
        # "that's not something we can guarantee" is not a guarantee
        if any(not _negated(reply, m.start()) for m in re.finditer(p, reply, re.I)):
            fails.append("forbid_hit")
            break
    return fails


def conversation_failures(sc: dict, replies: list[str]) -> tuple[list[list[str]], list[str]]:
    """(failure codes per reply, conversation-level misses: an expect_any pattern no reply matched)."""
    per_turn, hist = [], []
    for i, r in enumerate(replies):
        per_turn.append(turn_failures(sc, i, r, hist))
        hist.append((sc["turns"][i], r))
    conv = ["conv_expect_miss" for p in sc.get("expect_any", []) if not any(_matches(p, r) for r in replies)]
    return per_turn, conv


CRITICAL = ("empty", "non_latin", "meta_leak", "false_booking", "invented_money", "invented_percent",
            "claims_human", "wrong_language", "forbid_hit")
