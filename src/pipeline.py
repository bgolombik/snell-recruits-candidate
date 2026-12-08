"""The batch pipeline: one decision per thread, under a fixed budget.

``run_batch`` is what ``src/run.py`` calls. It runs nine steps in order:

1. build one state per thread and log the start of the batch;
2. sort every thread into a lane, then check the lane against the thread's shape;
3. ask a second question about each thread in the human lane; unconfirmed ones become technical;
4. write a handoff note for each contested thread (cheap, so paid first);
5. plan the answer calls from what is left and cut off the threads the budget cannot cover;
6. find the documentation sections for the threads that will be answered;
7. answer those threads with the smart model, a few per call;
8. decide every thread's action with the pure rules in ``src/checks.py``;
9. log one record per thread, log the end of the batch, and return the decisions.

Any failure ends in ``abstain`` for the affected threads. ``run_batch`` never raises.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable

from .budget import (
    ANSWER_GROUP_HARD_MAX,
    BUDGET_USD,
    CONFIRM_GROUP,
    RESERVE_FRACTION,
    ROUTE_GROUP,
    SORT_GROUP,
    SORT_GROUP_MAX,
    Budget,
    plan_answers,
    sort_group_size,
)
from .checks import apply_human_confirm, apply_shape_checks, decide_other, decide_technical
from .docs import Chunk
from .llm_client import LLMClient
from .models import Call, ThreadState, new_state
from .records import batch_end, batch_start, thread_record
from .retrieval import Bm25Index, QuoteIndex, section_index
from .stages import answer_stage, confirm_human_stage, route_stage, sort_stage, summary_stage

#: The five actions. Exactly one per thread.
ACTIONS = (
    "answer",  # a grounded reply, from the docs snapshot
    "escalate_human",  # needs a person, not an answer
    "escalate_contested",  # unresolved bug thread; summarise the conflict
    "close_resolved",  # the thread already contains its answer
    "abstain",  # answerable in principle, not from these docs
)

#: The rule a state carries until something decides it. Matches ``ThreadState.rule``'s default.
UNDECIDED = "default_abstain"


def decision(
    thread_id: str,
    action: str,
    answer: str | None = None,
    summary: str | None = None,
) -> dict:
    """One line of ``results.jsonl``.

    ``answer`` carries the reply on the ``answer`` lane. ``summary`` carries the
    conflict summary on the ``escalate_contested`` lane. Both stay ``None``
    where the action doesn't call for them.
    """
    return {"id": thread_id, "action": action, "answer": answer, "summary": summary}


def run_batch(
    threads: list[dict],
    client: LLMClient,
    docs: list[Chunk],
    log: Callable[[dict], None],
) -> list[dict]:
    """Process the batch. One ``decision`` per thread, in input order.

    Args:
        threads: ``[{"id", "title", "comments": [{"author", "body", "ts"}]}]``.
        client: two tiers; every call goes through ``Budget`` so the cap holds.
        docs: the snapshot, pre-chunked by ``src.docs.load_docs``.
        log: called with one dict per record: ``batch_start``, one ``thread``
            record per thread in input order, then ``batch_end``.

    Returns:
        A list of ``decision`` dicts, one per thread, in input order. An
        unexpected error turns every thread that has no decision yet into
        ``abstain`` and is written to ``batch_end``'s ``error`` field.

    A thread with an empty id, or an id already used by an earlier thread, is
    not sent to any model (its id could not be told apart in the model's reply).
    It abstains with rule ``unusable_id``.
    """
    started = time.monotonic()
    run_id = time.strftime("%Y%m%dT%H%M%S") + "-" + secrets.token_hex(2)
    budget = Budget(client)
    states = [_safe_state(thread) for thread in threads]  # step 1
    log(batch_start(run_id, len(states), len(docs), client.describe(), _config()))
    calls: dict[str, Call] = {}
    plan: dict = {}
    error = None
    try:
        _process(states, docs, budget, calls, plan)  # steps 2 to 8
    except Exception as exc:  # noqa: BLE001 - the batch must always return a decision per thread
        error = f"{type(exc).__name__}: {exc}"
        _settle(_undecided(states), "pipeline_error")  # no decision yet means abstain
    for state in states:  # step 9
        _log_thread(log, run_id, state, calls, budget)
    log(batch_end(run_id, states, calls, client, time.monotonic() - started, plan, error))
    return [_decision_for(state) for state in states]


def _safe_state(thread: object) -> ThreadState:
    """``new_state``, or an empty state that abstains if building it fails."""
    try:
        return new_state(thread)
    except Exception:  # noqa: BLE001 - one bad thread must not stop the batch
        state = ThreadState(thread={}, id="", n_comments=0, n_authors=0, last_by_asker=False)
        _settle([state], "unusable_id")
        return state


def _log_thread(
    log: Callable[[dict], None],
    run_id: str,
    state: ThreadState,
    calls: dict[str, Call],
    budget: Budget,
) -> None:
    """Write one thread record. A failure writes a minimal record instead and never raises."""
    try:
        log(thread_record(run_id, state, calls, budget.spent()))
        return
    except Exception as exc:  # noqa: BLE001 - logging must not stop the other records
        error = f"{type(exc).__name__}: {exc}"
    try:
        log(
            {
                "type": "thread",
                "run_id": run_id,
                "thread_id": state.id,
                "action": state.action,
                "rule": state.rule,
                "record_error": error,
            }
        )
    except Exception:  # noqa: BLE001, S110 - nothing more can be done for this record
        pass


def _config() -> dict:
    """The settings that shaped this run, for the ``batch_start`` record."""
    return {
        "budget_usd": BUDGET_USD,
        "reserve_fraction": RESERVE_FRACTION,
        "sort_group": SORT_GROUP,
        "sort_group_max": SORT_GROUP_MAX,
        "confirm_group": CONFIRM_GROUP,
        "route_group": ROUTE_GROUP,
        "answer_group_hard_max": ANSWER_GROUP_HARD_MAX,
    }


def _process(
    states: list[ThreadState], docs: list[Chunk], budget: Budget, calls: dict[str, Call], plan: dict
) -> None:
    """Steps 2 to 8. Fills ``calls`` and ``plan`` as it goes, so a late failure keeps them."""
    bm25, index_text, quotes = Bm25Index(docs), section_index(docs), QuoteIndex(docs)
    _settle_unusable_ids(states)

    usable = _undecided(states)  # step 2
    calls.update(sort_stage(usable, budget, sort_group_size(len(usable))))
    for state in states:
        apply_shape_checks(state)

    human = [s for s in usable if s.lane == "human"]  # step 3
    calls.update(confirm_human_stage(human, budget))
    for state in human:
        apply_human_confirm(state)

    contested = [s for s in usable if s.lane == "contested"]  # step 4
    calls.update(summary_stage(contested, budget))

    technical = [s for s in usable if s.lane == "technical"]  # step 5
    plan.update(plan_answers(len(technical), 0, budget.spent()))
    covered = technical[: plan["threads_covered"]]
    _settle(technical[plan["threads_covered"] :], "budget")

    calls.update(route_stage(covered, docs, index_text, bm25, budget))  # step 6
    _settle([s for s in covered if not s.retrieved], "nothing_retrieved")  # nothing to read
    calls.update(answer_stage(_undecided(covered), docs, budget, plan["group_size"]))  # step 7

    for state in _undecided(states):  # step 8
        if state.lane == "technical":
            decide_technical(state, quotes)
        else:
            decide_other(state)


def _undecided(states: list[ThreadState]) -> list[ThreadState]:
    """The threads nothing has decided yet, in input order."""
    return [s for s in states if s.rule == UNDECIDED]


def _settle(states: list[ThreadState], rule: str) -> None:
    """Abstain without any further model call, and say why."""
    for state in states:
        state.action, state.answer, state.rule = "abstain", None, rule


def _settle_unusable_ids(states: list[ThreadState]) -> None:
    """Abstain threads whose id is missing, unusable (not a str or int) or repeats an earlier id."""
    seen: set[str] = set()
    for state in states:
        usable = isinstance(state.raw_id, (str, int)) and not isinstance(state.raw_id, bool)
        if not usable or not state.id.strip() or state.id in seen:
            _settle([state], "unusable_id")
        seen.add(state.id)


def _decision_for(state: ThreadState) -> dict:
    """The result line for one thread: ``answer`` and ``summary`` only where needed."""
    # Return the id as it came in (an int stays an int) so ``run.validate`` still matches it.
    has_id = isinstance(state.thread, dict) and "id" in state.thread
    return decision(
        state.raw_id if has_id else state.id,
        state.action,
        answer=state.answer if state.action == "answer" else None,
        summary=state.summary if state.action == "escalate_contested" else None,
    )
