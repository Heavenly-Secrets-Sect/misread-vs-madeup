"""Turn opening-hour claims of an answer into traceable items: where the right cell sits in the prompt, and at which token the answer
leaves (or, for a correct claim, could have left) the right value.

kinds of item
  wrong    every named day has the same, known right value and the answer says another one
  right    every named day has the value the answer says (control)
  merged   the value is right for some of the named days and wrong for the others
"""
import re

from . import hours

NAMES = [d.capitalize() for d in hours.DAYS]
_BLOCK = re.compile(r"'hours': \{[^}]*\}")
_ENTRY = re.compile(r"'(" + "|".join(NAMES) + r")': '(\d+:\d+)-(\d+:\d+)'")


def cells(prompt):
    """{day: {"name": (s, e), "open": (s, e), "close": (s, e)}} as character ranges of the prompt, and the range of the whole block."""
    b = _BLOCK.search(prompt)
    if not b:
        return {}, None
    out = {}
    for m in _ENTRY.finditer(prompt, b.start(), b.end()):
        out[NAMES.index(m[1])] = {"name": m.span(1), "open": m.span(2), "close": m.span(3)}
    return out, b.span()


def claims_with_offsets(text):
    """Same claims as hours.claims, with the character range of each hour range. Answers using noon or midnight are left out."""
    if re.search(r"\b(noon|midnight)\b", text, re.I):
        return []
    flat = re.sub(r"\b([ap])\.m\.", r"\1m  ", text, flags=re.I)  # same length, so offsets stay valid
    out, at = [], 0
    for days, a, b, sent in hours.claims(flat):
        s0 = flat.find(sent, at if flat.find(sent, at) >= 0 else 0)
        ranges = [m for m in hours._RANGE.finditer(sent) if m[2] or m[3] or m[5] or m[6]]
        hit = [m for m in ranges if _value(m) == (a, b) and (s0 + m.start()) not in {c["s"] for c in out}]
        if s0 < 0 or not hit:
            continue
        m = hit[0]
        out.append({"days": sorted(days), "open": a, "close": b, "s": s0 + m.start(), "e": s0 + m.end(), "sent": s0,
                    "parts": [(s0 + m.start(1), m[1], m[2], m[3]), (s0 + m.start(4), m[4], m[5], m[6])]})
    return out


def _value(m):
    first = m[3] or (m[6] if m[6] and int(m[1]) < int(m[4]) and int(m[4]) != 12 else None)
    return hours.minutes(m[1], m[2], first), hours.minutes(m[4], m[5], m[6])


def render(value, like, twelve):
    """Write `value` (minutes) the way the answer writes its hours. `like` = (hour, minute or None, am/pm or None)."""
    h, m = divmod(value, 60)
    h0, m0, ap = like
    hh = (h - 1) % 12 + 1 if twelve else h
    text = f"{hh:02d}" if h0.startswith("0") and len(h0) == 2 else str(hh)
    if m0 is not None:
        text += f":{m}" if len(m0) == 1 else f":{m:02d}"
    elif m:
        text += f":{m:02d}"
    return text


def style(claim):
    """True for a 12-hour clock, False for 24-hour, None when it cannot be told."""
    (_, h1, m1, a1), (_, h2, m2, a2) = claim["parts"]
    if a2:
        return True
    if not a1 and (int(h2) > 12 or len(m2 or "00") == 1):
        return False
    return None


def items(prompt, answer, table):
    """Items of one answer, before tokenization. `table` = {day: (open, close)} in minutes."""
    place, block = cells(prompt)
    out = []
    for c in claims_with_offsets(answer):
        good = [d for d in c["days"] if table.get(d) == (c["open"], c["close"])]
        base = {"days": c["days"], "said": [c["open"], c["close"]], "s": c["s"], "e": c["e"], "sent": c["sent"], "parts": [list(p) for p in c["parts"]]}
        twelve = style(c)
        if len(good) == len(c["days"]):
            kind = "right"
        elif good:
            kind = "merged"
        elif len({table.get(d) for d in c["days"]}) == 1 and table.get(c["days"][0]):
            kind = "wrong"
        else:
            continue
        out.append({**base, "kind": kind, "twelve": twelve, "good": good, "right": list(table[good[0]] if good else table[c["days"][0]])})
    return out, place, block
