"""Classify DROID instructions before any model evaluation."""

import re
from collections import Counter

TASKS = {
    "open_drawer": r"^(?:open|pull out)\b.*\bdrawer(s)?\b",
    "close_drawer": r"^(?:close|shut|push in)\b.*\bdrawer(s)?\b",
    "wipe": r"^(?:wipe|clean|scrub)\b|^use\b.*\b(?:wipe|clean|scrub)\b",
    "pick_place": r"^(?:put|place|pick up|move|transfer|pick)\b.*\b(?:onto|into|inside|on|in|to)\b",
    "pour": r"^pour\b",
    "fold": r"^fold\b",
    "press_button": r"^(?:press|push|hit)\b.*\bbuttons?\b",
    "stack": r"^stack\b",
}


def vote(s):
    s = " ".join(s.strip().lower().split())
    if re.search(
        r"\b(?:then|afterwards|followed by|before|after)\b|\band\s+(?:open|close|wipe|fold|pour|press|stack|turn|move|take|remove|pick|push|pull)\b",
        s,
    ):
        return "multi"
    hits = [k for k, v in TASKS.items() if re.search(v, s)]
    return hits[0] if len(hits) == 1 else "other"


def classify(d):
    v = Counter(vote(d["language_instruction" + str(i)]) for i in range(1, 4))
    if v["multi"]:
        return "multi"
    families = [k for k in v if k in TASKS]
    if len(families) > 1:
        return "conflict"
    if not families or v[families[0]] < 2:
        return "unclear"
    return families[0]
