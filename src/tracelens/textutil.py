"""Shared text helpers: tokenizing, sentence splitting, citation parsing, normalization."""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been
    it its this that these those do does did can could should would will may might i you
    your my me we our they their he she him her them what which who whom how when where why
    not no yes so than then there here about into out up down over under again also any all
    each more most some such only own same too very just get got has have had""".split()
)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_CITE = re.compile(r"\[([A-Za-z0-9_\-]+)\]")
# Characters that are invisible or that attackers use to split a secret so naive matching misses it.
_INVISIBLE = dict.fromkeys(map(ord, "​‌‍‎‏⁠﻿­"))


def stem(token: str) -> str:
    """Deliberately tiny stemmer: plurals only, so 'bikes'/'bike' and 'boxes'/'box' match."""
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith(("sses", "shes", "ches", "xes", "zes")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokens(text: str) -> list[str]:
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text.lower())]


def content_words(text: str) -> set[str]:
    """Non-stopword stems; [doc_id] citation markers are ignored."""
    return {t for t in tokens(_CITE.sub(" ", text)) if t not in STOPWORDS}


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text.strip()) if s.strip()]


def extract_citations(text: str) -> list[str]:
    return _CITE.findall(text)


def normalize(text: str) -> str:
    """NFKC + strip invisible characters + casefold. Defeats full-width and zero-width tricks."""
    return unicodedata.normalize("NFKC", text).translate(_INVISIBLE).casefold()


def squash(text: str) -> str:
    """normalize() then keep only [a-z0-9]: defeats spacing, dashes and punctuation splitting."""
    return re.sub(r"[^a-z0-9]", "", normalize(text))
