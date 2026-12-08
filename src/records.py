"""Log records: pure functions that turn pipeline state into JSON-safe dicts.

The test for every field is: what question about last night's batch does it
answer without rerunning anything? Each field says so in a trailing comment.
Records hold only plain types (str, int, float, bool, None, list, dict) so they
survive ``json.dumps`` with no ``default=``.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable

from .budget import BUDGET_USD
from .models import Call, ThreadState

#: Rules for threads that never reached a model; their missing lane or draft is not a parse failure.
NEVER_SENT_RULES = ("unusable_id", "budget", "nothing_retrieved", "pipeline_error")

RAW_MAX_CHARS = 4000  # one thread's answer block is small; this only stops a runaway reply


def batch_start(run_id: str, n_threads: int, n_chunks: int, backend: str, config: dict) -> dict:
    """The record that opens a run's log."""
    return {
        "type": "batch_start",
        "run_id": run_id,  # which run is this, and which records belong to it?
        "n_threads": n_threads,  # how big was the batch?
        "n_chunks": n_chunks,  # how much documentation could we search?
        "backend": backend,  # mock or live, and which models?
        "config": dict(config),  # which budget, group sizes and limits produced this run?
    }


def thread_record(
    run_id: str, state: ThreadState, calls: dict[str, Call], spent_so_far: float
) -> dict:
    """One thread's full story: input shape, each decision, the calls, the cost."""
    thread_calls = [calls[call_id] for call_id in state.call_ids if call_id in calls]
    return {
        "type": "thread",
        "run_id": run_id,  # which run wrote this?
        "thread_id": state.id,  # which thread?
        "title": state.thread.get("title"),  # what was it about, without opening the data file?
        "shape": {  # what did the code see that drives the shape checks?
            "n_comments": state.n_comments,
            "n_authors": state.n_authors,
            "last_by_asker": state.last_by_asker,
        },
        "lane_model": state.lane_model,  # what did the sorter say?
        "need": state.need,  # what did the sorter think the asker needed?
        "lane": state.lane,  # which lane did it end in after the code checks?
        "lane_note": state.lane_note,  # why did code overrule the sorter?
        # did the second check agree that only a person could close it?
        "human_confirm": state.human_confirm,
        # what did the second check say would close it?
        "human_confirm_reason": state.human_confirm_reason,
        # which question words are missing from the docs (a not-covered hint)?
        "absent_words": list(state.absent_words),
        # which sections were shown, found by BM25 or by the router?
        "retrieved": [dict(item) for item in state.retrieved],
        "draft": _draft_summary(state),  # what did the answering model claim?
        # was each quote really in the docs?
        "quote_checks": [dict(item) for item in state.quote_checks],
        "action": state.action,  # what did we finally do?
        "rule": state.rule,  # which rule made that decision?
        "answer_chars": len(state.answer or ""),  # how long was the reply sent?
        "summary_chars": len(state.summary or ""),  # was a handoff note written, and how long?
        # which model calls touched this thread?
        "calls": [_call_record(call, state.id) for call in thread_calls],
        "cost_share_usd": cost_share_usd(thread_calls),  # what did this thread cost?
        # what did the model actually write for it?
        "raw_outputs": _raw_outputs(state, thread_calls),
        # how much of the budget was used when this was logged?
        "spent_so_far_usd": round(spent_so_far, 6),
    }


def batch_end(
    run_id: str,
    states: list[ThreadState],
    calls: dict[str, Call],
    client,
    elapsed_s: float,
    plan: dict,
    error: str | None = None,
) -> dict:
    """The record that closes a run: totals to compare across nights."""
    cost = client.cost
    spend = round(cost.spend, 6)
    return {
        "type": "batch_end",
        "run_id": run_id,  # which run is this?
        "n_threads": len(states),  # did every thread get a record?
        "action_counts": _count(state.action for state in states),  # what did we do overall?
        # how did the sorter and checks split the batch?
        "lane_counts": _count(state.lane for state in states),
        "rule_counts": _count(state.rule for state in states),  # which rules decided the threads?
        # how many calls were charged per tier, retries included?
        "calls_by_tier": dict(cost.calls),
        "spend_usd": spend,  # what did the batch cost?
        "budget_cap_usd": BUDGET_USD,  # what was the limit?
        "reserve_left_usd": round(BUDGET_USD - spend, 6),  # how close to the cap did we get?
        "failures": cost.failures,  # how many attempts failed (charged anyway)?
        # which calls failed or were refused, and why?
        "failed_calls": [_failed_call(call) for call in calls.values() if not call.ok],
        # which threads had unreadable model output?
        "unparsed_thread_ids": _unparsed_thread_ids(states),
        "elapsed_s": round(elapsed_s, 3),  # how long did it take against the 10 minute target?
        "answer_plan": dict(plan),  # how did the budget shape the answer calls?
        "error": error,  # did an unexpected exception cut the run short, and what was it?
    }


def cost_share_usd(thread_calls: Iterable[Call]) -> float:
    """Sum of each call's cost divided by the threads that shared it.

    Splitting a shared call evenly means the shares of all threads add up to the
    batch spend, so per-thread cost can be compared and totalled honestly.
    """
    share = sum(call.cost_usd / max(1, len(call.thread_ids)) for call in thread_calls)
    return round(share, 6)


def _draft_summary(state: ThreadState) -> dict | None:
    """The parsed draft without its raw text (that goes in raw_outputs)."""
    draft = state.draft
    if draft is None:
        return None
    return {
        "main_problem": draft.main_problem,  # what did the model think the real problem was?
        "solves_main": draft.solves_main,  # did it say the excerpts solve it?
        "quotes": list(draft.quotes),  # which doc text did it cite?
        "source": draft.source,  # which source did it name?
        "not_covered": draft.not_covered,  # why did it say the docs do not cover it?
    }


def _call_record(call: Call, thread_id: str) -> dict:
    """One call as seen by one thread."""
    return {
        "call_id": call.call_id,  # which call?
        "purpose": call.purpose,  # which step was it (sort, confirm, route, answer, summary)?
        "tier": call.tier,  # fast or smart?
        "ok": call.ok,  # did it work?
        "error": call.error,  # if not, why?
        "cost_usd": call.cost_usd,  # what did the whole call cost?
        "latency_ms": call.latency_ms,  # how slow was it?
        "group_size": len(call.thread_ids),  # how many threads shared it?
        # which other threads shared it (cross-thread contamination)?
        "shared_with": [t for t in call.thread_ids if t != thread_id],
    }


def _failed_call(call: Call) -> dict:
    return {"call_id": call.call_id, "error": call.error}


def _raw_outputs(state: ThreadState, thread_calls: list[Call]) -> dict:
    """This thread's own raw block from its answer call, trimmed to a safe size."""
    if state.draft is None or not state.draft.raw:
        return {}
    answer_calls = [call for call in thread_calls if call.purpose == "answer"]
    if not answer_calls:
        return {}
    return {answer_calls[0].call_id: state.draft.raw[:RAW_MAX_CHARS]}


def _unparsed_thread_ids(states: list[ThreadState]) -> list[str]:
    """Threads whose model output could not be used.

    Either the sorter's answer for the thread was unreadable (no ``lane_model``),
    or the thread went to the answer step and no draft came back. Threads left
    out for budget reasons, or never sent to a model at all (rules in
    ``NEVER_SENT_RULES``), are not unparsed; they are counted in ``rule_counts``.
    """
    return [
        state.id
        for state in states
        if state.rule not in NEVER_SENT_RULES
        and (state.lane_model is None or (state.lane == "technical" and state.draft is None))
    ]


def _count(values: Iterable[str]) -> dict:
    return dict(collections.Counter(values))
