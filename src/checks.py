"""Pure decision rules: what each thread's final action is, and why.

No model calls and no I/O. Every decision stores the name of the rule that made
it in ``state.rule``, so the log can say why a thread was answered or not.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .models import LANES, Draft, ThreadState
from .retrieval import normalize

if TYPE_CHECKING:
    from .retrieval import QuoteIndex

#: A quote shorter than this proves little (a short phrase appears in many
#: places), so it is ignored. The quote index is asked with the same value.
MIN_QUOTE_CHARS = 20

#: A resolved thread needs a fix and the asker's confirmation: at least these many comments.
MIN_COMMENTS_RESOLVED = 3
#: Resolved and contested both need more than one voice.
MIN_AUTHORS = 2
#: A quote must hold at least this many alphabetic words, so a table separator or a
#: run of punctuation that happens to exist in the docs proves nothing.
MIN_QUOTE_WORDS = 4
_WORD = re.compile(r"[A-Za-z]{2,}")
_BLOCK_LINE = re.compile(r"^=== .* ===$", re.MULTILINE)


def apply_shape_checks(state: ThreadState) -> None:
    """Set ``state.lane`` from the sorter's lane, demoting claims the shape contradicts.

    The sorter reads text; the shape is countable. A "resolved" thread whose last
    comment is not the asker's, or with a single voice, is not resolved. A
    "contested" thread with one author has nobody to contest it. Demoted threads
    go to ``technical``, where the docs check decides whether to answer.
    """
    lane = state.lane_model
    state.lane_note = None
    if lane not in LANES:
        state.lane = "unsure"
        return
    state.lane = lane
    if lane == "resolved" and not (
        state.n_comments >= MIN_COMMENTS_RESOLVED
        and state.n_authors >= MIN_AUTHORS
        and state.last_by_asker
    ):
        state.lane = "technical"
        state.lane_note = "resolved needs >=3 comments, >=2 authors and the original asker last"
    elif lane == "contested" and state.n_authors < MIN_AUTHORS:
        state.lane = "technical"
        state.lane_note = "contested needs >=2 authors"


def apply_human_confirm(state: ThreadState) -> None:
    """Keep the ``human`` lane only when the second check says a person is needed.

    ``technical`` is the lane with a docs check after it, so an unconfirmed human
    thread ends as an answer or an abstain instead of an unchecked escalation.
    Any other lane is left alone.
    """
    if state.lane != "human" or state.human_confirm == "person":
        return
    state.lane = "technical"
    if state.human_confirm == "docs":
        state.lane_note = "human lane not confirmed by the second check"
    else:
        state.lane_note = "human lane: second check unreadable"


def _is_substantial(quote: str) -> bool:
    """Long enough and made of words. Judged on the normalised text, as the index does."""
    text = normalize(quote)
    return len(text) >= MIN_QUOTE_CHARS and len(_WORD.findall(text)) >= MIN_QUOTE_WORDS


def check_quotes(draft: Draft, quotes: QuoteIndex) -> list[dict]:
    """Look up every substantial quote in the docs. Short quotes are skipped."""
    return [
        {"quote": q, "found_in": quotes.find(q, MIN_QUOTE_CHARS)}
        for q in draft.quotes
        if _is_substantial(q)
    ]


def _abstain(state: ThreadState, rule: str) -> None:
    state.action = "abstain"
    state.answer = None
    state.rule = rule


def decide_technical(state: ThreadState, quotes: QuoteIndex) -> None:
    """Answer only when the draft is complete and at least one quote is real; else abstain.

    A wrong answer costs three times what a right one earns, so any doubt
    abstains. The checks run cheapest first and the first failure names the rule.
    """
    draft = state.draft
    state.quote_checks = []
    if draft is None or (draft.not_covered is None and not draft.answer):
        return _abstain(state, "no_draft")
    if draft.not_covered is not None:
        return _abstain(state, "not_covered")
    if draft.solves_main is not True:
        return _abstain(state, "main_problem_not_solved")
    state.quote_checks = check_quotes(draft, quotes)
    if not state.quote_checks:
        return _abstain(state, "no_substantial_quote")
    # One quote found word for word ties the answer to the docs. Requiring every
    # quote to match blocked good answers whose second quote was a near-copy
    # (joined bullets, a flattened code block) and never blocked a wrong one.
    # Quotes that did not match stay in ``quote_checks`` for the log.
    verified = [check["found_in"] for check in state.quote_checks if check["found_in"]]
    if not verified:
        return _abstain(state, "quote_not_in_docs")
    # The model's Source label is trusted only if it names a page where a quote was found.
    source = verified[0]
    if draft.source and draft.source.split("#", 1)[0] in verified:
        source = draft.source
    state.action = "answer"
    state.answer = f"{draft.answer}\n\nSource: {source}"
    state.rule = "quoted_answer"


def _authors(state: ThreadState) -> list[str]:
    """Distinct non-empty comment authors of the thread, in order of first appearance."""
    comments = state.thread.get("comments") if isinstance(state.thread, dict) else None
    authors: list[str] = []
    for comment in comments if isinstance(comments, list) else []:
        author = str(comment.get("author", "")).strip() if isinstance(comment, dict) else ""
        if author and author not in authors:
            authors.append(author)
    return authors


def summary_names_authors(state: ThreadState) -> bool:
    """True when the handoff note names at least two of the thread's comment authors.

    A contested thread has at least two voices, so a thread with fewer than two
    distinct non-empty authors returns False. Matching is a case-insensitive
    whole-word match on each author handle.
    """
    authors = _authors(state)
    if len(authors) < MIN_AUTHORS:
        return False
    note = (state.summary or "").lower()
    return sum(1 for author in authors if _mentions(note, author.lower())) >= MIN_AUTHORS


def _mentions(note: str, handle: str) -> bool:
    """True when ``handle`` appears in ``note`` as a whole word.

    A substring match would let a one-letter handle match by accident.
    """
    return re.search(rf"(?<![a-z0-9_]){re.escape(handle)}(?![a-z0-9_])", note) is not None


def _summary_malformed(summary: str) -> bool:
    """A note that still holds prompt markup (a thread tag or a block header line)."""
    return "<thread" in summary.lower() or bool(_BLOCK_LINE.search(summary))


def decide_other(state: ThreadState) -> None:
    """Decide the lanes that need no docs: human, resolved, contested, unsure."""
    state.answer = None
    if state.lane == "human":
        state.action, state.rule = "escalate_human", "sorter_human"
    elif state.lane == "resolved":
        state.action, state.rule = "close_resolved", "asker_confirmed_last"
    elif state.lane == "contested":
        if not state.summary:
            state.action, state.rule = "abstain", "summary_missing"
        elif _summary_malformed(state.summary):
            state.action, state.rule = "abstain", "summary_malformed"
        elif not summary_names_authors(state):
            state.action, state.rule = "abstain", "summary_missing_authors"
        else:
            state.action, state.rule = "escalate_contested", "summary_ok"
    else:
        state.action, state.rule = "abstain", "sorter_unsure"
