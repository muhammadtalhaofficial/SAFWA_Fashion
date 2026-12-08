"""Text features for the review-sentiment model, shared by training (train.py) and the
backend (backend/app/services/analytics.py), so a review is turned into features the
same way in both places.

- Lower-case words, keeping contractions ("don't").
- Negation: after "not", "no", "never", "don't", ... the next 3 words get a "not_" prefix,
  up to the next punctuation mark. "don't like it" -> NOT, not_like, ... so "like" and
  "not like" count as different evidence.
- Two-word phrases (bigrams) as well as single words: "too good" and "too small" are different.
- Very common function words ("the", "is", "this") are dropped; negations, "too" and
  "very" are kept because they change the meaning.
"""

from __future__ import annotations

import re

TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|[.!?,;]")
BREAK = set(".!?,;")
NEGATIONS = {
    "not", "no", "never", "nothing", "hardly", "dont", "don't", "didn't", "didnt", "doesn't",
    "doesnt", "isn't", "isnt", "wasn't", "wasnt", "won't", "can't", "cant", "couldn't",
    "wouldn't", "aren't", "weren't",
}
NEGATION_SPAN = 3
STOPWORDS = set(
    "a an the and or this that these those i you he she it we they me my your his her its our "
    "their is are was were be been being am do does did have has had will would of to in on for "
    "with at by from as".split()
)


def features(text: str) -> list[str]:
    out: list[str] = []
    prev: str | None = None
    negate = 0
    for t in TOKEN.findall((text or "").lower()):
        if t in BREAK:
            negate, prev = 0, None
            continue
        if t in NEGATIONS:
            negate, prev = NEGATION_SPAN, "NOT"
            out.append("NOT")
            continue
        word = f"not_{t}" if negate else t
        if negate:
            negate -= 1
        if t in STOPWORDS:
            continue
        out.append(word)
        if prev is not None:
            out.append(f"{prev}__{word}")
        prev = word
    return out
