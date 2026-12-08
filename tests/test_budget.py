"""Tests for src/budget.py: planners and the Budget.call choke point. Offline."""

from __future__ import annotations

import math
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from src.budget import (
    ANSWER_GROUP_HARD_MAX,
    BUDGET_USD,
    RESERVE_FRACTION,
    SORT_GROUP,
    SORT_GROUP_MAX,
    Budget,
    plan_answers,
    sort_group_size,
)
from src.llm_client import PRICE_PER_CALL, CostTracker, LLMClient, LLMError


class FakeClient:
    """Test double with the attributes Budget uses. Charges like LLMClient."""

    def __init__(self, max_retries: int = 3, fail: bool = False, gate=None) -> None:
        self.max_retries = max_retries
        self.cost = CostTracker()
        self.fail = fail
        self.gate = gate  # an Event the call waits on, to keep calls in flight
        self.seen_kwargs: list[dict] = []

    def complete(self, prompt, tier="fast", system="", max_tokens=1024, **extra):
        self.seen_kwargs.append({"tier": tier, "system": system, "max_tokens": max_tokens, **extra})
        if self.gate is not None:
            self.gate.wait(timeout=5)
        if self.fail:
            for _ in range(self.max_retries):
                self.cost.record(tier)
                self.cost.record_failure()
            raise LLMError("boom")
        self.cost.record(tier)
        return "text"


def make_call(budget: Budget, call_id: str = "c", tier: str = "smart"):
    return budget.call(tier, "prompt", "system", 100, call_id, "answer", ["t1", "t2"])


class SortGroupSizeTest(unittest.TestCase):
    def test_default_group_for_small_batches(self):
        for n in (0, 1, 15, 45, 100, 150):
            self.assertEqual(sort_group_size(n), SORT_GROUP, n)

    def test_largest_group_when_sorting_is_over_ten_percent(self):
        self.assertEqual(sort_group_size(151), SORT_GROUP_MAX)
        self.assertEqual(sort_group_size(300), SORT_GROUP_MAX)

    def test_depends_on_cap(self):
        self.assertEqual(sort_group_size(45, cap=0.02), SORT_GROUP_MAX)


class PlanAnswersTest(unittest.TestCase):
    def test_never_plans_above_cap_and_prefers_smallest_group(self):
        smart, fast = PRICE_PER_CALL["smart"], PRICE_PER_CALL["fast"]
        for n_technical in (0, 4, 11, 35, 78, 240):
            n_contested = n_technical // 8
            spent = math.ceil(n_technical * 1.28 / SORT_GROUP) * fast
            plan = plan_answers(n_technical, n_contested, spent)
            planned = (
                spent
                + math.ceil(plan["threads_covered"] / 8) * fast
                + n_contested * fast
                + plan["n_groups"] * smart
            )
            self.assertLessEqual(planned, BUDGET_USD * (1 - RESERVE_FRACTION) + 1e-9, n_technical)
            self.assertLessEqual(plan["n_groups"], plan["smart_calls_affordable"])
            if plan["threads_covered"] == n_technical and plan["group_size"] > 1:
                smaller = plan["group_size"] - 1
                self.assertGreater(
                    math.ceil(n_technical / smaller), plan["smart_calls_affordable"], n_technical
                )

    def test_small_batch_uses_group_of_one(self):
        plan = plan_answers(4, 0, 0.0)
        self.assertEqual((plan["group_size"], plan["n_groups"], plan["threads_covered"]), (1, 4, 4))

    def test_no_technical_threads(self):
        plan = plan_answers(0, 3, 0.01)
        self.assertEqual((plan["n_groups"], plan["threads_covered"]), (0, 0))

    def test_over_budget_covers_only_what_is_affordable(self):
        plan = plan_answers(240, 24, 0.03)
        self.assertEqual(plan["group_size"], ANSWER_GROUP_HARD_MAX)
        self.assertLess(plan["threads_covered"], 240)
        self.assertEqual(plan["n_groups"], plan["smart_calls_affordable"])
        self.assertEqual(plan["threads_covered"], plan["n_groups"] * ANSWER_GROUP_HARD_MAX)
        self.assertIn("budget", plan["note"])

    def test_routing_is_paid_only_for_covered_threads(self):
        # 0.127 usable - 0.03 spent - 0.024 summaries = 0.073 left. Routing all 240 threads
        # (30 calls) would leave room for 4 smart calls; routing only what is covered leaves 6
        # (0.06 smart + 5 routing calls of 0.001 = 0.065).
        plan = plan_answers(240, 24, 0.03)
        self.assertEqual((plan["n_groups"], plan["threads_covered"]), (6, 36))

    def test_paid_summaries_leave_more_money_for_answers(self):
        unpaid = plan_answers(100, 10, 0.02)
        paid = plan_answers(100, 0, 0.02)
        self.assertLessEqual(unpaid["threads_covered"], paid["threads_covered"])

    def test_nothing_left_plans_no_calls(self):
        plan = plan_answers(10, 0, 0.15)
        self.assertEqual((plan["n_groups"], plan["threads_covered"]), (0, 0))

    def test_group_size_above_tested_max_is_noted(self):
        plan = plan_answers(40, 0, 0.03)
        self.assertEqual(plan["group_size"], 5)
        self.assertIn("tested", plan["note"])


class BudgetCallTest(unittest.TestCase):
    def test_success_charges_one_call(self):
        client = FakeClient()
        text, call = make_call(Budget(client, cap=0.15))
        self.assertEqual(text, "text")
        self.assertTrue(call.ok)
        self.assertIsNone(call.error)
        self.assertEqual(call.cost_usd, 0.01)
        self.assertEqual(call.thread_ids, ["t1", "t2"])
        self.assertEqual((call.call_id, call.purpose, call.tier), ("c", "answer", "smart"))
        self.assertGreaterEqual(call.latency_ms, 0)

    def test_passes_no_temperature(self):
        client = FakeClient()
        make_call(Budget(client))
        self.assertEqual(
            client.seen_kwargs, [{"tier": "smart", "system": "system", "max_tokens": 100}]
        )

    def test_refuses_when_unaffordable(self):
        client = FakeClient()
        budget = Budget(client, cap=0.02)  # a smart call can cost 0.03 worst case
        self.assertFalse(budget.can_afford("smart"))
        text, call = make_call(budget)
        self.assertIsNone(text)
        self.assertFalse(call.ok)
        self.assertEqual(call.error, "budget")
        self.assertEqual(call.cost_usd, 0.0)
        self.assertEqual(client.seen_kwargs, [])
        self.assertEqual(client.cost.total_calls, 0)

    def test_fast_call_still_affordable_when_smart_is_not(self):
        budget = Budget(FakeClient(), cap=0.02)
        self.assertTrue(budget.can_afford("fast"))

    def test_can_afford_boundary_has_no_float_error(self):
        client = FakeClient()
        for _ in range(12):
            client.cost.record("smart")  # spent 0.12; worst smart case 0.03; total exactly 0.15
        self.assertTrue(Budget(client, cap=0.15).can_afford("smart"))
        client.cost.record("fast")
        self.assertFalse(Budget(client, cap=0.15).can_afford("smart"))

    def test_llm_error_gives_not_ok_and_charges_max_retries(self):
        client = FakeClient(max_retries=3, fail=True)
        text, call = make_call(Budget(client))
        self.assertIsNone(text)
        self.assertFalse(call.ok)
        self.assertIn("boom", call.error)
        self.assertAlmostEqual(call.cost_usd, 0.03)
        self.assertAlmostEqual(client.cost.spend, 0.03)

    def test_other_exception_is_caught_and_charged_nothing(self):
        client = FakeClient()
        client.complete = lambda *a, **k: (_ for _ in ()).throw(ValueError("bad tier"))
        text, call = make_call(Budget(client))
        self.assertIsNone(text)
        self.assertFalse(call.ok)
        self.assertIn("ValueError", call.error)
        self.assertEqual(call.cost_usd, 0.0)

    def test_real_mock_client(self):
        client = LLMClient(use_mock=True)
        budget = Budget(client)
        text, call = budget.call("fast", "hello", "sys", 50, "sort-0", "sort", ["t1"])
        self.assertTrue(call.ok)
        self.assertIn("mock", text)
        self.assertAlmostEqual(call.cost_usd, 0.001)
        self.assertAlmostEqual(budget.spent(), 0.001)

    def test_parallel_calls_cannot_overspend(self):
        gate = threading.Event()
        client = FakeClient(gate=gate)
        budget = Budget(client, cap=0.09)  # three smart calls can be in flight at once
        results = []
        results_lock = threading.Lock()

        def worker(i: int) -> None:
            _, call = make_call(budget, call_id=f"c{i}")
            with results_lock:
                results.append(call)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        # The other 17 calls wait for the three in flight; release those after a short pause.
        threading.Timer(0.1, gate.set).start()
        for t in threads:
            t.join(timeout=10)

        self.assertEqual(len(results), 20)
        accepted = [c for c in results if c.ok]
        refused = [c for c in results if c.error == "budget"]
        self.assertGreaterEqual(len(accepted), 3)
        self.assertGreater(len(refused), 0)
        self.assertEqual(len(accepted) + len(refused), 20)
        self.assertLessEqual(client.cost.spend, 0.09 + 1e-9)
        self.assertEqual(budget._reserved_units, 0)

    def test_calls_blocked_only_by_reservations_wait_and_succeed(self):
        client = SlowClient()
        for _ in range(15):
            client.cost.record("fast")  # $0.015 already spent
        budget = Budget(client, cap=0.15)
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(make_call, budget, f"c{i}") for i in range(9)]
            calls = [f.result(timeout=20)[1] for f in futures]
        self.assertTrue(all(c.ok for c in calls), [c.error for c in calls])
        self.assertLessEqual(client.cost.spend, 0.15 + 1e-9)
        self.assertEqual(budget._reserved_units, 0)

    def test_waiting_calls_are_refused_once_the_money_is_gone(self):
        client = SlowClient(fail=True)
        for _ in range(15):
            client.cost.record("fast")  # $0.015 already spent
        budget = Budget(client, cap=0.15)
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(make_call, budget, f"c{i}") for i in range(9)]
            calls = [f.result(timeout=20)[1] for f in futures]
        self.assertLessEqual(client.cost.spend, 0.15 + 1e-9)
        self.assertTrue(any(c.error == "budget" for c in calls))
        self.assertTrue(any(c.error and "boom" in c.error for c in calls))
        self.assertEqual(budget._reserved_units, 0)


class SlowClient(FakeClient):
    """Sleeps a little so calls overlap; charges like LLMClient."""

    def __init__(self, fail: bool = False) -> None:
        super().__init__(max_retries=3, fail=fail)

    def complete(self, prompt, tier="fast", system="", max_tokens=1024, **extra):
        time.sleep(0.02)
        return super().complete(prompt, tier=tier, system=system, max_tokens=max_tokens, **extra)


if __name__ == "__main__":
    unittest.main()
