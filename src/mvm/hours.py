"""Read (day, opening range) claims from an English business description and compare them with the source table.

The reader is a filter, not a judge: flagged answers are read by hand afterwards. It only accepts a sentence when every hour
range in it has its own day expression on the same side.
"""
import re

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_T = r"(\d{1,2})(?::(\d{1,2}))?\s*(a\.?m\.?|p\.?m\.?)?"
_RANGE = re.compile(rf"(?<![\d$.]){_T}\s*(?:to|until|till|-|–|—|and|through)\s*{_T}(?![\d%])", re.I)
_DAY = "(?:" + "|".join(DAYS) + ")s?"
_DAYS = re.compile(
    rf"({_DAY})\s*(?:to|through|thru|until|-|–|—)\s*({_DAY})|({_DAY})|(weekdays?|weekends?|daily|every\s?day|seven days a week|7 days a week)", re.I
)
_ONE = r"\d{1,2}(?::\d{1,2})?\s*(?:a\.?m\.?|p\.?m\.?)?"
_DAYLIST = rf"(?:{_DAY}|weekdays?|weekends?)(?:\s*(?:,|and|&|to|through|-|–|, and)\s*(?:{_DAY}|weekdays?|weekends?))*"
# "until 9:30 pm on Fridays and Saturdays", "except Tuesday", "closed on Mondays": these days are not judged by the main range
_EXCEPT = re.compile(
    rf"(?:until|till|up to|to|at|by|between)\s+(?:{_ONE}\s*(?:and|or)\s*)?{_ONE}\s+(?:on|from|during)\s+(?:the\s+)?({_DAYLIST})"
    rf"|(?:except|excluding|closed|closing)\s*(?:for|on|early on|earlier on)?\s*({_DAYLIST})|(?:on|from)\s+({_DAYLIST}),?\s+(?:when|it|they|which|until|till|the)\b", re.I)
_AFTER = re.compile(rf"^\s*(?:on|from|every|during|for)?\s*(?:the\s+)?(?:{_DAY}|weekday|weekend|daily|every\s?day|seven days|7 days)", re.I)
_EITHER = re.compile(rf"{_ONE}\s+or\s+{_ONE}", re.I)
_SKIP = re.compile(r"happy hour|most days|delivery hours|kitchen|brunch|lunch|dinner", re.I)


def minutes(h, m, ap):
    h, m = int(h), int(m or 0)
    if ap and h <= 12:
        ap = ap.lower()[0]
        h = h + 12 if ap == "p" and h != 12 else 0 if ap == "a" and h == 12 else h
    return (h % 24) * 60 + m


def parse_range(text):
    a, b = text.split("-")
    return tuple((int(x.split(":")[0]) % 24) * 60 + int(x.split(":")[1]) for x in (a, b))


def table(hours):
    return {DAYS.index(d.lower()): parse_range(v) for d, v in hours.items()}


def _index(word):
    word = word.lower()
    return DAYS.index(word if word in DAYS else word[:-1])


def days_in(text):
    out = set()
    for m in _DAYS.finditer(text):
        if m[1]:
            a, b = _index(m[1]), _index(m[2])
            out |= {(a + i) % 7 for i in range((b - a) % 7 + 1)}
        elif m[3]:
            out.add(_index(m[3]))
        else:
            w = m[4].lower()
            out |= set(range(5)) if w.startswith("weekday") else {5, 6} if w.startswith("weekend") else set(range(7))
    return out


def claims(text):
    """List of (days, open, close, sentence)."""
    text = re.sub(r"\bmidnight\b", "12:00 am", re.sub(r"\bnoon\b", "12:00 pm", text, flags=re.I), flags=re.I)
    text = re.sub(r"\b([ap])\.m\.", r"\1m", text, flags=re.I)
    out = []
    for sent in re.split(r"(?<=[.!?;])\s+|\n+", text):
        found = [m for m in _RANGE.finditer(sent) if m[2] or m[3] or m[5] or m[6]]
        if not found or _SKIP.search(sent):
            continue
        if _EITHER.search(sent):
            continue
        cut = [0] + [m.end() for m in found]
        before = [days_in(sent[cut[i] : m.start()]) for i, m in enumerate(found)]
        tail = [sent[m.end() : found[i + 1].start() if i + 1 < len(found) else len(sent)] for i, m in enumerate(found)]
        stuck = [bool(_AFTER.match(t)) for t in tail]
        after = [days_in(re.split(r"[,;]\s*(?:and|with|but|while|except|until|till)\b|\bwith\b|\bexcept\b|\bwhile\b|\bbut\b|\buntil\b", t)[0]) for t in tail]
        use = after if all(after) and all(stuck) else before if all(before) else after if all(after) else None
        if use is None:
            continue
        if use is after:  # "Tuesday to Sunday, ... on weekdays": weekdays are limited to the days named before
            lead = days_in(sent[: found[0].start()])
            use = [(d & lead or d) if lead else d for d in use]
        whole = [m.span() for m in found]
        free = set()
        for m in _EXCEPT.finditer(sent):
            g = next(i for i in (1, 2, 3) if m[i])
            inside = any(x <= m.start() < y for x, y in whole)  # the "to 9 pm on Sundays" of a full range is a claim, not an exception
            if not (g == 1 and inside) and not (g == 3 and any(0 <= x - m.end() < 3 or m.start() <= x < m.end() for x, _ in whole)):
                free |= days_in(m[g])
        use = [u - free if u - free else set() for u in use]
        for m, days in zip(found, use):
            if not days:
                continue
            first = m[3] or (m[6] if m[6] and int(m[1]) < int(m[4]) and int(m[4]) != 12 else None)
            out.append((days, minutes(m[1], m[2], first), minutes(m[4], m[5], m[6]), sent.strip()))
    return out


def check(text, hours):
    """Compare claims with the table. Returns dict(n=<day claims>, errors=[{day, kind, said, table, sentence}])."""
    tab, n, errors = table(hours), 0, []
    for days, a, b, sent in claims(text):
        for d in sorted(days):
            n += 1
            if tab.get(d) == (a, b):
                continue
            if d not in tab:
                kind = "day_not_in_table"
            elif (a, b) in tab.values():
                kind = "other_day"
            elif (a % 720, b % 720) in {(x % 720, y % 720) for x, y in tab.values()}:
                kind = "am_pm"
            else:
                kind = "not_in_table"
            errors.append({"day": DAYS[d], "kind": kind, "said": [a, b], "table": tab.get(d), "sentence": sent})
    return {"n": n, "errors": errors}
