"""Output-form taxonomy and recovery parsers for REC predictions.

The frozen harness (``code/eval_rec.py``) accepts exactly one output shape::

    "bbox_2d": [x1, y1, x2, y2]

Anything else is scored as a total miss (hit=0, GIoU=-1). Inspection of the
logged generations shows the rejected outputs are heterogeneous: some contain a
perfectly good box under a different key or with string-typed coordinates,
others contain no box at all, and others are repetition-loop degeneracies. Those
are different events and collapsing them into one "parse failure" number is what
makes the frozen REC metric confound output-format compliance with localization.

This module classifies each generation into one form and returns the box when
one is genuinely present. Three nested acceptance policies are defined so every
downstream table can be reported at all three and the reader can see how much
each conclusion depends on where the line is drawn.

    strict   what the frozen harness did; reproduces it bit for bit
    schema   accept any output in which the model demonstrably emitted a box,
             whatever the key name or coordinate type  (recommended)
    salvage  additionally scan malformed text for the first four integers
             that form a valid box  (upper bound; deliberately generous)
"""

from __future__ import annotations

import json
import re
from typing import Iterable

# Exactly the frozen harness regex (code/eval_rec.py:20).
STRICT_RE = re.compile(
    r'"bbox_2d"\s*:\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]'
)
BOX_KEY_RE = re.compile(r"(?:^|_)(?:b?box|bounding_?box|rect|coord(?:inate)?s?)(?:_|$|\d)", re.I)
INT_RE = re.compile(r"-?\d+")
FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*|\s*```\s*$")

#: Coordinates live in a 0..1000 normalized frame. A little slack is allowed
#: because models occasionally emit 1000 or a small negative.
COORD_MIN, COORD_MAX = -50, 1050

FORMS_WITH_BOX = ("strict", "altkey_json", "typed_coords", "salvage_numeric")
FORMS_WITHOUT_BOX = ("no_box_json", "malformed")
ALL_FORMS = FORMS_WITH_BOX + FORMS_WITHOUT_BOX

POLICIES = {
    "strict": ("strict",),
    "schema": ("strict", "altkey_json", "typed_coords"),
    "salvage": ("strict", "altkey_json", "typed_coords", "salvage_numeric"),
}


def valid_box(box: Iterable[float]) -> bool:
    """A box is usable when it is ordered and inside the coordinate frame."""
    b = list(box)
    if len(b) != 4:
        return False
    if not (b[0] < b[2] and b[1] < b[3]):
        return False
    return all(COORD_MIN <= v <= COORD_MAX for v in b)


def strict_box(text: str) -> list[int] | None:
    """Reproduce ``code/eval_rec.py``'s ``parse_box`` exactly."""
    m = STRICT_RE.search(text)
    if not m:
        return None
    b = [int(g) for g in m.groups()]
    return b if b[0] < b[2] and b[1] < b[3] else None


def _strip_fence(text: str) -> str:
    out = FENCE_RE.sub("", text.strip())
    return out.strip()


def _numbers_in_order(node) -> list[int]:
    """Every integer reachable from a decoded JSON value, in document order.

    Numbers written as strings ("500", or "345,488,688,888") count: the model
    emitted the coordinate, it just quoted it.
    """
    out: list[int] = []
    if isinstance(node, bool):
        return out
    if isinstance(node, int):
        out.append(node)
    elif isinstance(node, float):
        if float(node).is_integer():
            out.append(int(node))
    elif isinstance(node, str):
        out.extend(int(x) for x in INT_RE.findall(node))
    elif isinstance(node, list):
        for item in node:
            out.extend(_numbers_in_order(item))
    elif isinstance(node, dict):
        for key, value in node.items():
            out.extend(_numbers_in_order(value))
    return out


def _typed_coords_box(node) -> list[int] | None:
    """A box the model emitted as bare/quoted coordinates rather than a keyed box.

    Accepted only when the payload is *nothing but* coordinates, either exactly
    four numbers in total or a list whose every element carries exactly four.
    Requiring that keeps ``[7, 9, 10, 20, 900, 900]`` -- six numbers of which the
    first four happen to be ordered -- out of the box column.
    """
    nums = _numbers_in_order(node)
    if len(nums) == 4:
        return nums if valid_box(nums) else None
    if isinstance(node, list) and node:
        groups = [_numbers_in_order(item) for item in node]
        if all(len(g) == 4 for g in groups):
            return groups[0] if valid_box(groups[0]) else None
    return None


def _altkey_box(node) -> list[int] | None:
    """First box-like key anywhere in the structure holding a valid 4-tuple."""
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(key, str) and BOX_KEY_RE.search(key):
                nums = _numbers_in_order(value)
                if len(nums) >= 4 and valid_box(nums[:4]):
                    return nums[:4]
        for value in node.values():
            found = _altkey_box(value)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _altkey_box(item)
            if found is not None:
                return found
    return None


def has_repetition(text: str, min_repeats: int = 3, coverage: float = 0.5) -> bool:
    """Detect a degenerate repeat loop.

    A generation counts as degenerate when some contiguous unit repeats at least
    ``min_repeats`` times back to back and those repeats cover at least
    ``coverage`` of the text. That catches both the character-level loop
    (``"2244888888888..."``) and the phrase-level loop
    (``"stove", "stove top", "stove", ...``) without firing on ordinary JSON.
    """
    s = text.strip()
    n = len(s)
    if n < 12:
        return False
    for unit in range(1, n // min_repeats + 1):
        for start in range(0, min(n - unit * min_repeats, 120) + 1):
            chunk = s[start : start + unit]
            if not chunk.strip():
                continue
            repeats = 1
            pos = start + unit
            while s.startswith(chunk, pos):
                repeats += 1
                pos += unit
            if repeats >= min_repeats and (pos - start) >= coverage * n:
                return True
    return False


def classify(text: str) -> tuple[list[int] | None, str]:
    """Return ``(box_or_None, form)`` for one raw generation."""
    box = strict_box(text)
    if box is not None:
        return box, "strict"

    body = _strip_fence(text)
    decoded = None
    for candidate in (body, text.strip()):
        try:
            decoded = json.loads(candidate)
            break
        except Exception:
            continue

    if decoded is not None:
        alt = _altkey_box(decoded)
        if alt is not None:
            return alt, "altkey_json"
        typed = _typed_coords_box(decoded)
        if typed is not None:
            return typed, "typed_coords"
        return None, "no_box_json"

    return None, "malformed"


def _numeric_text(text: str) -> str:
    """Remove JSON key names and decimal fractions before an integer scan.

    Without this the scan reads the ``2`` out of ``"box_2d"`` and the ``888``
    out of ``0.888``, which silently fabricates boxes. That is exactly the kind
    of false positive the salvage tier exists to be suspected of, so it is
    removed rather than tolerated.
    """
    cleaned = re.sub(r'"[A-Za-z_][A-Za-z0-9_ .-]*"\s*:', " ", text)
    cleaned = re.sub(r"\d+\.\d+", " ", cleaned)
    return cleaned


def salvage(text: str) -> list[int] | None:
    """Last-resort scan of the raw text for the first valid 4-integer run."""
    nums = [int(x) for x in INT_RE.findall(_numeric_text(text))]
    for i in range(0, max(0, len(nums) - 3)):
        if valid_box(nums[i : i + 4]):
            return nums[i : i + 4]
    return None


def parse(text: str) -> tuple[list[int] | None, str]:
    """Full classification including the salvage tier."""
    box, form = classify(text)
    if box is not None:
        return box, form
    rescued = salvage(text)
    if rescued is not None:
        return rescued, "salvage_numeric"
    return None, form


def box_for_policy(text: str, policy: str) -> tuple[list[int] | None, str]:
    """Box accepted under ``policy``, plus the form actually detected."""
    accepted = POLICIES[policy]
    box, form = parse(text)
    if box is not None and form in accepted:
        return box, form
    return None, form
