"""Shared data shapes for the pipeline.

Every stage reads and writes one ``ThreadState`` per thread. Keeping the whole
story of a thread in one object is what makes the log record cheap to build:
the record is just this object, written out.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

#: The five actions a thread can end in. Exactly one per thread.
ACTIONS = ("answer", "escalate_human", "escalate_contested", "close_resolved", "abstain")

#: Where the sorter can send a thread. ``technical`` is decided later, from the
#: docs, as either ``answer`` or ``abstain``.
LANES = ("technical", "human", "resolved", "contested", "unsure")


@dataclass
class Call:
    """One model call. Threads that shared the call share this record."""

    call_id: str  # e.g. "sort-0", "route-2", "answer-5", "summary-t04"
    purpose: str  # "sort" | "route" | "answer" | "summary"
    tier: str  # "fast" | "smart"
    thread_ids: list[str]
    ok: bool
    error: Optional[str]
    cost_usd: float  # fictional spend this call caused, including charged retries
    latency_ms: int


@dataclass
class Draft:
    """What the answering call said about one thread, after parsing."""

    main_problem: Optional[str] = None
    solves_main: Optional[bool] = None
    quotes: list[str] = field(default_factory=list)
    source: Optional[str] = None
    answer: Optional[str] = None
    not_covered: Optional[str] = None  # the model's stated reason
    raw: str = ""


@dataclass
class ThreadState:
    """Everything the pipeline knows and decided about one thread."""

    thread: dict
    id: str
    n_comments: int
    n_authors: int
    last_by_asker: bool
    lane_model: Optional[str] = None  # what the sorter said
    need: Optional[str] = None  # the asker's need, in the sorter's words
    lane: str = "unsure"  # after the code checks
    lane_note: Optional[str] = None  # why code changed the lane, if it did
    human_confirm: Optional[str] = None  # the second check's verdict: person, docs, or None
    human_confirm_reason: Optional[str] = None  # what the second check said would close it
    absent_words: list[str] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)  # {"citation", "source", "score"}
    draft: Optional[Draft] = None
    quote_checks: list[dict] = field(default_factory=list)  # {"quote", "found_in"}
    summary: Optional[str] = None
    action: str = "abstain"
    answer: Optional[str] = None
    rule: str = "default_abstain"  # the rule that decided the action
    call_ids: list[str] = field(default_factory=list)
    raw_id: object = None  # the thread's id exactly as it came in (None if it had none)


def comment_list(thread: object) -> list[dict]:
    """The thread's comments that are dicts. Anything malformed is skipped, never raised on."""
    comments = thread.get("comments") if isinstance(thread, dict) else None
    if not isinstance(comments, list):
        return []
    return [c for c in comments if isinstance(c, dict)]


def new_state(thread: dict) -> ThreadState:
    """Build the starting state for a thread, tolerating missing and malformed fields."""
    is_dict = isinstance(thread, dict)
    comments = comment_list(thread)
    authors = [str(c.get("author", "")) for c in comments]
    raw_id = thread.get("id") if is_dict else None
    usable_id = isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool)
    return ThreadState(
        thread=thread if is_dict else {},
        id=str(raw_id) if usable_id else "",
        n_comments=len(comments),
        n_authors=len(set(authors)),
        last_by_asker=bool(authors) and authors[-1] == authors[0],
        raw_id=raw_id,
    )


def first_post(thread: dict) -> str:
    """Title plus the first comment: the asker's own statement of the problem."""
    comments = comment_list(thread)
    body = str(comments[0].get("body", "")) if comments else ""
    title = thread.get("title", "") if isinstance(thread, dict) else ""
    return f"{title}\n{body}".strip()
