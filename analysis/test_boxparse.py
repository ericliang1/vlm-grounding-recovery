"""Tests for the REC output-form taxonomy.

Every fixture below is a real generation copied out of the frozen run logs.
"""

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "code"))

import boxparse


# --- observed forms, verbatim from /projectnb/.../runs/*_rec1k.rec.jsonl -----

STRICT = '```json\n[\n    {"bbox_2d": [518, 84, 666, 595], "label": "rider in white"}\n]\n```'
ALTKEY = '```json\n[\n\t{\n\t\t"box_2d": [0, 0, 998, 998],\n\t\t"annotation": "bowl of brocolli"\n\t}\n]\n```'
TYPED_LIST = '```json\n[\n    "500",\n    "700",\n    "800",\n    "800"\n]\n```'
TYPED_JOINED = '```json\n[\n    "345,488,688,888"\n]\n```'
TYPED_NESTED = '```json\n[\n    [\n        "0,40,1000,700"\n    ]\n]\n```'
DUP_ARRAYS = '```json\n[\n    [0, 34, 998, 702],\n    [0, 34, 998, 702]\n]\n```'
NO_BOX_SCALAR = '```json\n[\n    "13"\n]\n```'
NO_BOX_LABEL = '```json\n[\n    {\n        "label": "top right corner"\n    }\n]\n```'
MALFORMED_TRUNC = '```json\n[\n\t{\n\t\t"box_2d": [286, 104, 554, 404],\n\t\t"score": 0.888,\n\t\t"reason":'
REPEAT_LOOP = '```json\n[\n    "2244888888888888888888888888888888888888888888888888888888'
REPEAT_WORDS = '",\n    "stove",\n    "stove top",\n    "stove",\n    "stove top",\n    "stove",\n    "stove top"'


def test_strict_matches_frozen_harness_exactly():
    """The strict tier must be bit-identical to code/eval_rec.py's parse_box."""
    import eval_rec

    for text in (STRICT, ALTKEY, TYPED_LIST, NO_BOX_SCALAR, MALFORMED_TRUNC, REPEAT_LOOP):
        assert boxparse.strict_box(text) == eval_rec.parse_box(text)


def test_strict_form():
    box, form = boxparse.parse(STRICT)
    assert form == "strict"
    assert box == [518, 84, 666, 595]


@pytest.mark.parametrize(
    "text,expected",
    [
        (ALTKEY, [0, 0, 998, 998]),
    ],
)
def test_alternate_key_recovers_the_box(text, expected):
    box, form = boxparse.parse(text)
    assert form == "altkey_json"
    assert box == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        (TYPED_LIST, [500, 700, 800, 800]),
        (TYPED_JOINED, [345, 488, 688, 888]),
        (TYPED_NESTED, [0, 40, 1000, 700]),
        (DUP_ARRAYS, [0, 34, 998, 702]),
    ],
)
def test_string_typed_coordinates_recover_the_box(text, expected):
    box, form = boxparse.parse(text)
    assert form == "typed_coords"
    assert box == expected


@pytest.mark.parametrize("text", [NO_BOX_SCALAR, NO_BOX_LABEL])
def test_outputs_without_a_box_are_not_rescued(text):
    box, form = boxparse.parse(text)
    assert box is None
    assert form == "no_box_json"


def test_malformed_json_is_only_reachable_by_salvage():
    box, form = boxparse.parse(MALFORMED_TRUNC)
    assert form == "salvage_numeric"
    assert box == [286, 104, 554, 404]
    assert boxparse.box_for_policy(MALFORMED_TRUNC, "schema")[0] is None
    assert boxparse.box_for_policy(MALFORMED_TRUNC, "salvage")[0] == [286, 104, 554, 404]


def test_repetition_degeneracy_is_detected():
    assert boxparse.has_repetition(REPEAT_LOOP)
    assert boxparse.has_repetition(REPEAT_WORDS)
    assert not boxparse.has_repetition(STRICT)


def test_policies_are_nested():
    assert set(boxparse.POLICIES["strict"]) < set(boxparse.POLICIES["schema"])
    assert set(boxparse.POLICIES["schema"]) < set(boxparse.POLICIES["salvage"])


def test_invalid_geometry_is_rejected():
    assert not boxparse.valid_box([500, 500, 400, 600])   # x2 < x1
    assert not boxparse.valid_box([0, 0, 5000, 5000])     # outside the frame
    assert boxparse.valid_box([0, 0, 1000, 1000])


def test_box_buried_after_unrelated_numbers_is_not_typed_coords():
    text = '```json\n[{"score": 7, "confidence": 9, "note": "x", "z": [10, 20, 900, 900]}]\n```'
    box, form = boxparse.parse(text)
    # reachable through the key scan or salvage, never silently as typed_coords
    assert form in ("altkey_json", "salvage_numeric", "no_box_json")


def test_every_form_is_declared():
    forms = set()
    for text in (STRICT, ALTKEY, TYPED_LIST, TYPED_JOINED, TYPED_NESTED, DUP_ARRAYS,
                 NO_BOX_SCALAR, NO_BOX_LABEL, MALFORMED_TRUNC, REPEAT_LOOP):
        forms.add(boxparse.parse(text)[1])
    assert forms <= set(boxparse.ALL_FORMS)
