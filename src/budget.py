"""Budget guard: the single choke point for every model call.

Why this exists: the batch must cost at most $0.15, failed calls are charged,
and calls run in parallel threads. So nothing may call the client directly.
``Budget.call`` checks the worst case before each call and records what the call
cost. The two planners (``sort_group_size``, ``plan_answers``) are pure
functions that choose how to group threads so the whole batch fits.

Money is compared in integer **tenths of a cent** ($0.001 = 1 unit). Both
prices ($0.001 and $0.010) and the cap are whole numbers in that unit, so the
comparisons carry no float error. Prices are read from
``src.llm_client.PRICE_PER_CALL``; they are never repeated here.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Optional

from .llm_client import PRICE_PER_CALL, LLMError
from .models import Call

BUDGET_USD = 0.15
RESERVE_FRACTION = 0.15  # kept back because failed calls and retries are charged
SORT_GROUP = 10
SORT_GROUP_MAX = 15  # the largest sort group that was tested
CONFIRM_GROUP = 10
ROUTE_GROUP = 8
ANSWER_GROUP_TESTED_MAX = 4  # above this is untested; used only when the budget forces it
ANSWER_GROUP_HARD_MAX = 6
SORT_SPEND_LIMIT_FRACTION = 0.10  # sorting may use at most this share of the cap

UNITS_PER_USD = 1000  # one unit = a tenth of a cent
_RESERVE_PERCENT = round(RESERVE_FRACTION * 100)
_SORT_LIMIT_PERCENT = round(SORT_SPEND_LIMIT_FRACTION * 100)


def to_units(usd: float) -> int:
    """Dollars to integer tenths of a cent (rounded, so float noise vanishes)."""
    return round(usd * UNITS_PER_USD)


def to_usd(units: int) -> float:
    """Integer tenths of a cent back to dollars, for logs and Call records."""
    return units / UNITS_PER_USD


def price_units(tier: str) -> int:
    """Price of one call on this tier, in tenths of a cent."""
    return to_units(PRICE_PER_CALL[tier])


class Budget:
    """Wraps the client so every call is affordability-checked and costed."""

    def __init__(self, client, cap: float = BUDGET_USD) -> None:
        self.client = client
        self.cap = cap
        self._cap_units = to_units(cap)
        self._lock = threading.Condition()
        self._reserved_units = 0  # worst-case cost of calls currently in flight

    def spent(self) -> float:
        """Fictional dollars charged so far, as counted by the client."""
        return self.client.cost.spend

    def can_afford(self, tier: str) -> bool:
        """True if one more call fits even if every retry is charged."""
        return self._fits(tier, reserved_units=0)

    def call(
        self,
        tier: str,
        prompt: str,
        system: str,
        max_tokens: int,
        call_id: str,
        purpose: str,
        thread_ids: list[str],
    ) -> tuple[Optional[str], Call]:
        """Make one model call. Never raises; returns (text or None, Call).

        Overspending is prevented without holding the lock during the network
        call: under the lock we check ``spent + reserved + worst case <= cap``
        and then add this call's worst case to ``reserved``. Threads that pass
        the check later see that reservation, so together they can never plan
        to spend more than the cap. When the call returns we release the
        reservation and wake the waiting threads; its real cost is by then in
        ``client.cost``. While a call is in flight its charged attempts are
        counted twice (tracker and reservation), which errs on the side of
        waiting or refusing, never of overspending.

        A call that does not fit is not always refused. If ``spent + worst
        case`` alone is over the cap, the money is really gone and the call is
        refused (``error="budget"``). Otherwise it is blocked only by the
        reservations of calls in flight, which are worst cases and mostly
        unspent, so it waits until one is released and checks again. A waiter
        only waits while ``reserved > 0``, and every in-flight call releases in
        a ``finally``, so the wait always ends.
        """
        worst_units = price_units(tier) * self.client.max_retries
        with self._lock:
            while not self._fits(tier, self._reserved_units):
                if self._reserved_units == 0 or not self._fits(tier, 0):
                    return None, self._record(
                        call_id,
                        purpose,
                        tier,
                        thread_ids,
                        ok=False,
                        error="budget",
                        units=0,
                        started=None,
                    )
                self._lock.wait()
            self._reserved_units += worst_units
        started = time.monotonic()
        text: Optional[str] = None
        error: Optional[str] = None
        try:
            text = self.client.complete(prompt, tier=tier, system=system, max_tokens=max_tokens)
            units = price_units(tier)
        except LLMError as exc:
            error = str(exc)
            units = worst_units
        except Exception as exc:  # noqa: BLE001 - a stage must never see an exception
            # Not an LLMError: the client did not run its retry loop (for
            # example a bad tier), so it charged nothing.
            error = f"{type(exc).__name__}: {exc}"
            units = 0
        finally:
            with self._lock:
                self._reserved_units -= worst_units
                self._lock.notify_all()
        return text, self._record(
            call_id,
            purpose,
            tier,
            thread_ids,
            ok=error is None,
            error=error,
            units=units,
            started=started,
        )

    def _fits(self, tier: str, reserved_units: int) -> bool:
        """Worst case (every retry charged) must stay within the cap."""
        worst_units = price_units(tier) * self.client.max_retries
        return to_units(self.spent()) + reserved_units + worst_units <= self._cap_units

    @staticmethod
    def _record(
        call_id: str,
        purpose: str,
        tier: str,
        thread_ids: list[str],
        ok: bool,
        error: Optional[str],
        units: int,
        started: Optional[float],
    ) -> Call:
        """Build the Call record. ``started`` is None for a refused call.

        Cost is counted per call, not as a before/after difference of the shared
        tracker, which other threads change at the same time. ``LLMClient``
        charges one call per attempt and does not report the attempt count, so
        we charge one call on success and ``max_retries`` calls on failure: what
        ``complete`` charges unless a success follows earlier failed attempts
        (then this record under-counts and the tracker total is the truth).
        """
        latency_ms = 0 if started is None else round((time.monotonic() - started) * 1000)
        return Call(
            call_id=call_id,
            purpose=purpose,
            tier=tier,
            thread_ids=list(thread_ids),
            ok=ok,
            error=error,
            cost_usd=to_usd(units),
            latency_ms=latency_ms,
        )


def sort_group_size(n_threads: int, cap: float = BUDGET_USD) -> int:
    """Threads per sort call: SORT_GROUP, or SORT_GROUP_MAX if sorting is dear.

    Sorting is plain overhead, so if ``ceil(n / SORT_GROUP)`` fast calls would
    cost more than 10% of the cap we use the largest tested group instead.
    """
    n_calls = math.ceil(n_threads / SORT_GROUP)
    sort_units = n_calls * price_units("fast")
    # sort_units > cap * 10%, written with integers only
    if sort_units * 100 > to_units(cap) * _SORT_LIMIT_PERCENT:
        return SORT_GROUP_MAX
    return SORT_GROUP


def plan_answers(
    n_technical: int, n_contested_still_unpaid: int, spent: float, cap: float = BUDGET_USD
) -> dict:
    """Choose how to group technical threads so routing and answering fit the cap.

    Smaller groups are better tested and give each thread more attention, so we
    take the smallest group size ``g`` for which ``ceil(T/g)`` smart calls plus
    ``ceil(T/ROUTE_GROUP)`` fast routing calls fit in what is left. Money left is
    the cap minus the reserve, minus what is already spent, minus one summary
    call for each contested thread whose summary is not yet paid. Routing is
    charged only for the ``T`` threads that will be answered, so a batch that
    cannot be answered in full does not waste money routing threads that will
    abstain. If even the biggest allowed group does not fit, we use it and cover
    as many whole groups as we can afford; the rest abstain (rule ``budget``).

    Returns ``{"group_size", "n_groups", "smart_calls_affordable",
    "threads_covered", "note"}``. ``smart_calls_affordable`` is the number of
    smart calls the plan pays for, which is always ``n_groups``.
    """
    usable_units = to_units(cap) * (100 - _RESERVE_PERCENT) // 100
    spent_units = math.ceil(spent * UNITS_PER_USD - 1e-6)  # round the spend up: cautious
    available_units = usable_units - spent_units - n_contested_still_unpaid * price_units("fast")

    for group_size in range(1, ANSWER_GROUP_HARD_MAX + 1):
        n_groups = math.ceil(n_technical / group_size)
        if _answer_units(n_technical, n_groups) <= available_units:
            return _plan(group_size, n_groups, n_technical, _fit_note(group_size))
    n_groups = math.ceil(n_technical / ANSWER_GROUP_HARD_MAX)
    while (
        n_groups > 0 and _answer_units(n_groups * ANSWER_GROUP_HARD_MAX, n_groups) > available_units
    ):
        n_groups -= 1
    covered = n_groups * ANSWER_GROUP_HARD_MAX
    note = (
        f"budget forces groups of {ANSWER_GROUP_HARD_MAX} and covers only "
        f"{covered} of {n_technical} technical threads; the rest abstain (rule budget)"
    )
    return _plan(ANSWER_GROUP_HARD_MAX, n_groups, covered, note)


def _answer_units(n_threads: int, n_smart_calls: int) -> int:
    """Cost of answering ``n_threads``: the smart calls plus routing for those threads."""
    routing_calls = math.ceil(n_threads / ROUTE_GROUP)
    return n_smart_calls * price_units("smart") + routing_calls * price_units("fast")


def _fit_note(group_size: int) -> str:
    """Say whether the chosen group size is inside the tested range."""
    if group_size <= ANSWER_GROUP_TESTED_MAX:
        return "all technical threads fit with a tested group size"
    return (
        f"groups of {group_size} are above the tested maximum of "
        f"{ANSWER_GROUP_TESTED_MAX}; budget forced it"
    )


def _plan(group_size: int, n_groups: int, covered: int, note: str) -> dict:
    return {
        "group_size": group_size,
        "n_groups": n_groups,
        "smart_calls_affordable": n_groups,
        "threads_covered": covered,
        "note": note,
    }
