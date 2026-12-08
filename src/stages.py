"""The four model stages: build prompts, call through the budget, parse, write into states.

Each stage takes the threads it should work on, splits them into groups in input
order, and runs the groups in a small thread pool. Three rules hold for all of
them:

* Every model call goes through ``Budget.call``, so cost and the cap are enforced
  in one place.
* A stage never raises. One bad group cannot touch another: its threads keep their
  defaults (no lane, no draft, no summary), which the decision rules turn into
  ``abstain``.
* Results are collected in submission order, so a run is deterministic apart from
  what the model says.

A stage returns ``{call_id: Call}``. Each thread's ``call_ids`` lists the calls
it took part in, so its log record can show what it cost.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from .budget import CONFIRM_GROUP, ROUTE_GROUP, Budget
from .docs import Chunk
from .models import Call, ThreadState, first_post
from .parsing import parse_answers, parse_confirm, parse_route, parse_sort, parse_summary
from .prompts import (
    ANSWER_SYSTEM,
    CONFIRM_SYSTEM,
    ROUTE_SYSTEM,
    SORT_SYSTEM,
    SUMMARY_SYSTEM,
    answer_prompt,
    confirm_prompt,
    route_prompt,
    sort_prompt,
    summary_prompt,
)
from .retrieval import Bm25Index, absent_words

MAX_WORKERS = 6
BM25_PICKS = 3  # sections BM25 adds for every thread before the router adds its own
SUMMARY_MAX_TOKENS = 900
ROUTE_MAX_TOKENS = 900

GroupWork = Callable[[list[ThreadState], str], Call]


def _chunked(states: list[ThreadState], size: int) -> list[list[ThreadState]]:
    """Consecutive groups of ``size`` threads, in input order."""
    return [states[i : i + size] for i in range(0, len(states), size)]


def _failed_call(
    call_id: str, purpose: str, tier: str, group: list[ThreadState], exc: Exception
) -> Call:
    """The record for a group whose own code failed unexpectedly."""
    return Call(
        call_id=call_id,
        purpose=purpose,
        tier=tier,
        thread_ids=[s.id for s in group],
        ok=False,
        error=f"{type(exc).__name__}: {exc}",
        cost_usd=0.0,
        latency_ms=0,
    )


def _run_groups(
    purpose: str, tier: str, groups: list[list[ThreadState]], call_ids: list[str], work: GroupWork
) -> dict[str, Call]:
    """Run ``work(group, call_id)`` for every group in a pool and gather the calls.

    Groups are submitted and collected in input order. An exception inside one
    group becomes a failed ``Call`` for that group and nothing else. Call ids are
    added to the threads here, in the main thread, so their order is stable.
    """

    def guarded(group: list[ThreadState], call_id: str) -> Call:
        try:
            return work(group, call_id)
        except Exception as exc:  # noqa: BLE001 - a stage must never raise
            return _failed_call(call_id, purpose, tier, group, exc)

    if not groups:
        return {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(guarded, group, call_id) for group, call_id in zip(groups, call_ids)]
        calls = [future.result() for future in futures]
    for group, call in zip(groups, calls):
        for state in group:
            state.call_ids.append(call.call_id)
    return {call.call_id: call for call in calls}


def _ask(
    budget: Budget,
    tier: str,
    prompt: str,
    system: str,
    max_tokens: int,
    call_id: str,
    purpose: str,
    group: list[ThreadState],
) -> tuple[str | None, Call]:
    """One budgeted call on behalf of a group of threads."""
    return budget.call(tier, prompt, system, max_tokens, call_id, purpose, [s.id for s in group])


def sort_stage(states: list[ThreadState], budget: Budget, group_size: int) -> dict[str, Call]:
    """Ask the fast model for each thread's lane and need, ``group_size`` threads per call."""
    groups = _chunked(states, group_size)

    def work(group: list[ThreadState], call_id: str) -> Call:
        n = len(group)
        text, call = _ask(
            budget, "fast", sort_prompt(group), SORT_SYSTEM, 60 * n + 100, call_id, "sort", group
        )
        found = parse_sort(text or "", {s.id for s in group})
        for state in group:
            if state.id in found:
                state.lane_model, state.need = found[state.id]
        return call

    return _run_groups("sort", "fast", groups, [f"sort-{i}" for i in range(len(groups))], work)


def confirm_human_stage(states: list[ThreadState], budget: Budget) -> dict[str, Call]:
    """Ask the fast model a second, differently framed question about each human-lane thread."""
    groups = _chunked(states, CONFIRM_GROUP)

    def work(group: list[ThreadState], call_id: str) -> Call:
        text, call = _ask(
            budget,
            "fast",
            confirm_prompt(group),
            CONFIRM_SYSTEM,
            60 * len(group) + 100,
            call_id,
            "confirm",
            group,
        )
        found = parse_confirm(text or "", {s.id for s in group})
        for state in group:
            if state.id in found:
                state.human_confirm, state.human_confirm_reason = found[state.id]
        return call

    return _run_groups(
        "confirm", "fast", groups, [f"confirm-{i}" for i in range(len(groups))], work
    )


def _query(state: ThreadState) -> str:
    """What BM25 searches with: the title twice (it names the problem) plus the first post."""
    return f"{state.thread.get('title', '')}\n{first_post(state.thread)}"


def _add_pick(
    state: ThreadState, index: int, chunks: list[Chunk], source: str, score: float | None
) -> None:
    """Record one retrieved section unless this thread already has it."""
    if all(item["index"] != index for item in state.retrieved):
        state.retrieved.append(
            {"citation": chunks[index].citation, "source": source, "score": score, "index": index}
        )


def _add_bm25_picks(states: list[ThreadState], chunks: list[Chunk], bm25: Bm25Index) -> None:
    """Fill the absent words and the BM25 sections for each thread. Needs no model call."""
    for state in states:
        state.absent_words = absent_words(first_post(state.thread), bm25.vocab)
        for score, index in bm25.search(_query(state), BM25_PICKS):
            _add_pick(state, index, chunks, "bm25", round(score, 4))


def route_stage(
    states: list[ThreadState], chunks: list[Chunk], index_text: str, bm25: Bm25Index, budget: Budget
) -> dict[str, Call]:
    """Find the sections each technical thread's answer should be drawn from.

    BM25 picks are added first and need no model call, so a failed or unreadable
    route call still leaves every thread with something to read. The fast model
    then adds its own picks after them, de-duplicated.
    """
    _add_bm25_picks(states, chunks, bm25)
    groups = _chunked(states, ROUTE_GROUP)

    def work(group: list[ThreadState], call_id: str) -> Call:
        prompt = route_prompt(group, index_text)
        text, call = _ask(
            budget, "fast", prompt, ROUTE_SYSTEM, ROUTE_MAX_TOKENS, call_id, "route", group
        )
        picks = parse_route(text or "", {s.id for s in group}, len(chunks))
        for state in group:
            for index in picks.get(state.id, []):
                _add_pick(state, index, chunks, "router", None)
        return call

    return _run_groups("route", "fast", groups, [f"route-{i}" for i in range(len(groups))], work)


def answer_stage(
    states: list[ThreadState], chunks: list[Chunk], budget: Budget, group_size: int
) -> dict[str, Call]:
    """Ask the smart model to answer from each thread's retrieved sections, in groups."""
    groups = _chunked(states, group_size)

    def work(group: list[ThreadState], call_id: str) -> Call:
        cases = [(state, [chunks[item["index"]] for item in state.retrieved]) for state in group]
        max_tokens = 900 * len(group) + 500
        text, call = _ask(
            budget,
            "smart",
            answer_prompt(cases),
            ANSWER_SYSTEM,
            max_tokens,
            call_id,
            "answer",
            group,
        )
        drafts = parse_answers(text or "", {s.id for s in group})
        for state in group:
            state.draft = drafts.get(state.id)
        return call

    return _run_groups("answer", "smart", groups, [f"answer-{i}" for i in range(len(groups))], work)


def summary_stage(states: list[ThreadState], budget: Budget) -> dict[str, Call]:
    """Ask the fast model for a neutral handoff note, one call per contested thread."""
    groups = _chunked(states, 1)

    def work(group: list[ThreadState], call_id: str) -> Call:
        state = group[0]
        text, call = _ask(
            budget,
            "fast",
            summary_prompt(state),
            SUMMARY_SYSTEM,
            SUMMARY_MAX_TOKENS,
            call_id,
            "summary",
            group,
        )
        state.summary = parse_summary(text or "")
        return call

    return _run_groups("summary", "fast", groups, [f"summary-{s.id}" for s in states], work)
