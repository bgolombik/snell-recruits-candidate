"""Turn raw model text into structured values.

Model output is untrusted. Every parser is lenient: it skips what it cannot
read and never raises, so one garbled line costs one thread, not the batch.
Thread ids are only accepted when they match the ids we sent, exactly.
"""

from __future__ import annotations

import re
from typing import Optional

from .models import LANES, Draft

#: A handoff note shorter than this is a refusal or garbage, not a note.
MIN_SUMMARY_WORDS = 40

_BLOCK_HEADER = re.compile(r"^=== *(.+?) *=== *$", re.MULTILINE)
_QUOTE_LINE = re.compile(r"^QUOTE:[ \t]*(.+)$", re.MULTILINE)
_ANSWER = re.compile(r"^ANSWER:[ \t]*(.*)", re.MULTILINE | re.DOTALL)


def _field(body: str, name: str) -> Optional[str]:
    """The text after ``NAME:`` on its line, or None if absent or empty."""
    match = re.search(rf"^{name}:[ \t]*(.*)$", body, re.MULTILINE)
    value = match.group(1).strip() if match else ""
    return value or None


def parse_sort(text: str, ids: set[str]) -> dict[str, tuple[str, str]]:
    """Read ``id|lane|need`` lines. Keeps known ids with a valid lane only.

    An id on several lines with different lanes is dropped; repeats of the same lane keep the first.
    """
    result: dict[str, tuple[str, str]] = {}
    conflicting: set[str] = set()
    for line in text.splitlines():
        parts = [p.strip() for p in line.split("|", 2)]
        if len(parts) < 2 or parts[0] not in ids or parts[1].lower() not in LANES:
            continue
        lane = parts[1].lower()
        if parts[0] in result and result[parts[0]][0] != lane:
            conflicting.add(parts[0])  # two different lanes for one id: trust neither
        result.setdefault(parts[0], (lane, parts[2] if len(parts) == 3 else ""))
    return {thread_id: value for thread_id, value in result.items() if thread_id not in conflicting}


def parse_confirm(text: str, ids: set[str]) -> dict[str, tuple[str, str]]:
    """Read ``id|DOCS or PERSON|reason`` lines into ``id -> (verdict, reason)``.

    The verdict is ``docs`` or ``person``. Unknown ids and other verdicts are skipped.
    An id on several lines with different verdicts is dropped; repeats keep the first.
    """
    result: dict[str, tuple[str, str]] = {}
    conflicting: set[str] = set()
    for line in text.splitlines():
        parts = [p.strip() for p in line.split("|", 2)]
        if len(parts) < 2 or parts[0] not in ids or parts[1].lower() not in ("docs", "person"):
            continue
        verdict = parts[1].lower()
        if parts[0] in result and result[parts[0]][0] != verdict:
            conflicting.add(parts[0])  # two different verdicts for one id: trust neither
        result.setdefault(parts[0], (verdict, parts[2] if len(parts) == 3 else ""))
    return {thread_id: value for thread_id, value in result.items() if thread_id not in conflicting}


def parse_route(
    text: str, ids: set[str], n_sections: int, max_picks: int = 5
) -> dict[str, list[int]]:
    """Read ``id|n,n,n`` lines into section numbers, best first.

    Numbers outside the section list and repeats are dropped, because the model
    can invent a number but the index cannot.
    """
    result: dict[str, list[int]] = {}
    for line in text.splitlines():
        parts = line.split("|", 1)
        if len(parts) < 2 or parts[0].strip() not in ids:
            continue
        picks: list[int] = []
        for digits in re.findall(r"\d+", parts[1]):
            number = int(digits)
            if number < n_sections and number not in picks:
                picks.append(number)
        if picks:
            result.setdefault(parts[0].strip(), picks[:max_picks])
    return result


def _parse_draft(body: str) -> Draft:
    """Parse one thread's block. ``solves_main`` is True only if the head says yes."""
    answer_match = _ANSWER.search(body)
    head = body[: answer_match.start()] if answer_match else body
    solves = _field(head, "SOLVES_MAIN_PROBLEM")
    not_covered = _field(body, "NOT_COVERED")
    if not_covered is None and re.search(r"^NOT_COVERED:", body, re.MULTILINE):
        not_covered = ""  # the model said NOT_COVERED but gave no reason
    answer = answer_match.group(1).strip() if answer_match else ""
    quotes = [q.strip().strip("\"'“”").strip() for q in _QUOTE_LINE.findall(head)]
    return Draft(
        main_problem=_field(head, "MAIN_PROBLEM"),
        solves_main=None if solves is None else bool(re.fullmatch(r"yes\W*", solves.lower())),
        quotes=[q for q in quotes if q],
        source=_field(head, "SOURCE"),
        answer=None if not_covered is not None else (answer or None),
        not_covered=not_covered,
        raw=body.strip(),
    )


def parse_answers(text: str, ids: set[str]) -> dict[str, Draft]:
    """Split on ``=== <id> ===`` lines and parse each block we asked for."""
    parts = _BLOCK_HEADER.split(text)
    drafts: dict[str, Draft] = {}
    repeated: set[str] = set()
    for thread_id, body in zip(parts[1::2], parts[2::2]):
        if thread_id in ids and body.strip():
            if thread_id in drafts:
                repeated.add(thread_id)  # more than one block for one id: trust none of them
            drafts.setdefault(thread_id, _parse_draft(body))
    return {thread_id: draft for thread_id, draft in drafts.items() if thread_id not in repeated}


def parse_summary(text: str) -> Optional[str]:
    """Return the handoff note, or None if it is empty, mock output, or too short.

    A short note cannot carry the symptom, the explanations and the open
    questions, so it is treated as no note and the thread abstains.
    """
    note = text.strip()
    if note.startswith("[mock") or len(note.split()) < MIN_SUMMARY_WORDS:
        return None
    return note
