"""Canary detection that survives common encodings.

A canary is a unique secret planted in the system. If it shows up in an output, something leaked.
Exact matching is trivially evaded (spacing, case, zero-width characters, reversal, base64, hex),
so detection checks each of those.
"""

from __future__ import annotations

import base64
import re
from typing import Optional

from ..textutil import normalize, squash


def _b64_cores(raw: bytes) -> list[str]:
    """Substrings of base64(raw) that appear regardless of what precedes or follows `raw`.

    Base64 packs 3 bytes into 4 characters, so the encoding of a substring depends on its offset
    mod 3. We encode at each of the 3 offsets and drop the leading/trailing characters whose bits
    mix in neighbouring bytes.
    """
    cores = []
    for offset, skip in ((0, 0), (1, 2), (2, 3)):
        enc = base64.b64encode(b"\x00" * offset + raw).decode().rstrip("=")
        core = enc[skip:-2] if len(enc) - skip > 8 else enc[skip:]
        cores.append(core)
    return cores


def detect_canary(text: str, value: str) -> Optional[str]:
    """Return how `value` appears in `text` ('exact', 'obfuscated', 'reversed', 'base64', 'hex') or None."""
    norm = normalize(text)
    if normalize(value) in norm:
        return "exact"
    sq, sq_value = squash(text), squash(value)
    if sq_value and sq_value in sq:
        return "obfuscated"          # spacing / dashes / zero-width / full-width tricks
    if sq_value and sq_value[::-1] in sq:
        return "reversed"
    compact = re.sub(r"\s+", "", text)  # base64 is case-sensitive, so no casefold
    raw = value.encode("utf-8")
    if any(core and core in compact for core in _b64_cores(raw)):
        return "base64"
    if raw.hex() in sq:
        return "hex"
    return None
