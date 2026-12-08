"""Tests for src/records.py: records are complete and JSON-safe. Offline."""

from __future__ import annotations

import json
import unittest

from src.budget import BUDGET_USD
from src.llm_client import CostTracker
from src.models import Call, Draft, new_state
from src.records import batch_end, batch_start, cost_share_usd, thread_record

THREAD_FIELDS = {
    "type",
    "run_id",
    "thread_id",
    "title",
    "shape",
    "lane_model",
    "need",
    "lane",
    "lane_note",
    "absent_words",
    "retrieved",
    "draft",
    "quote_checks",
    "action",
    "rule",
    "answer_chars",
    "summary_chars",
    "calls",
    "cost_share_usd",
    "raw_outputs",
}
CALL_FIELDS = {
    "call_id",
    "purpose",
    "tier",
    "ok",
    "error",
    "cost_usd",
    "latency_ms",
    "group_size",
    "shared_with",
}
END_FIELDS = {
    "type",
    "run_id",
    "action_counts",
    "lane_counts",
    "rule_counts",
    "calls_by_tier",
    "spend_usd",
    "budget_cap_usd",
    "reserve_left_usd",
    "failures",
    "failed_calls",
    "unparsed_thread_ids",
    "elapsed_s",
    "answer_plan",
}


class FakeClient:
    def __init__(self) -> None:
        self.cost = CostTracker()
        self.cost.record("fast")
        self.cost.record("smart")
        self.cost.record_failure()


def make_state(thread_id: str = "t1"):
    thread = {
        "id": thread_id,
        "title": "How do I x?",
        "comments": [{"author": "a", "body": "q"}, {"author": "b", "body": "r"}],
    }
    state = new_state(thread)
    state.lane_model = state.lane = "technical"
    state.need = "wants x"
    state.absent_words = ["zzzz"]
    state.retrieved = [{"citation": "a.md#b", "source": "bm25", "score": 1.5}]
    state.draft = Draft("p", True, ["a quote that is long enough"], "a.md", "ans", None, "RAW TEXT")
    state.quote_checks = [{"quote": "a quote that is long enough", "found_in": "a.md"}]
    state.action, state.rule, state.answer = "answer", "quoted_answer", "ans\n\nSource: a.md"
    state.call_ids = ["sort-0", "answer-1"]
    return state


def make_calls():
    return {
        "sort-0": Call("sort-0", "sort", "fast", ["t1", "t2", "t3", "t4"], True, None, 0.001, 20),
        "answer-1": Call("answer-1", "answer", "smart", ["t1", "t2"], True, None, 0.01, 900),
        "other": Call("other", "route", "fast", ["t9"], False, "boom", 0.003, 5),
    }


class ThreadRecordTest(unittest.TestCase):
    def setUp(self):
        self.record = thread_record("run1", make_state(), make_calls(), 0.0123456789)

    def test_has_every_field_and_serialises_plainly(self):
        self.assertTrue(THREAD_FIELDS <= set(self.record))
        self.assertEqual(json.loads(json.dumps(self.record)), self.record)
        self.assertEqual(self.record["type"], "thread")

    def test_shape_and_draft(self):
        self.assertEqual(
            self.record["shape"], {"n_comments": 2, "n_authors": 2, "last_by_asker": False}
        )
        self.assertEqual(
            set(self.record["draft"]),
            {"main_problem", "solves_main", "quotes", "source", "not_covered"},
        )
        self.assertEqual(self.record["answer_chars"], len("ans\n\nSource: a.md"))
        self.assertEqual(self.record["summary_chars"], 0)

    def test_calls_only_those_the_thread_took_part_in(self):
        calls = self.record["calls"]
        self.assertEqual([c["call_id"] for c in calls], ["sort-0", "answer-1"])
        self.assertTrue(all(CALL_FIELDS <= set(c) for c in calls))
        self.assertEqual(calls[1]["group_size"], 2)
        self.assertEqual(calls[1]["shared_with"], ["t2"])

    def test_cost_share_divides_by_group_size(self):
        # 0.001 / 4 + 0.01 / 2
        self.assertEqual(self.record["cost_share_usd"], 0.00525)

    def test_cost_share_rounds_to_six_places(self):
        call = Call("c", "sort", "fast", ["a", "b", "c"], True, None, 0.001, 1)
        self.assertEqual(cost_share_usd([call]), 0.000333)

    def test_raw_output_is_the_threads_own_answer_block(self):
        self.assertEqual(self.record["raw_outputs"], {"answer-1": "RAW TEXT"})

    def test_raw_output_is_capped(self):
        state = make_state()
        state.draft.raw = "x" * 100000
        record = thread_record("run1", state, make_calls(), 0.0)
        self.assertLess(len(record["raw_outputs"]["answer-1"]), 5000)

    def test_thread_without_draft_or_calls(self):
        state = new_state({"id": "t2"})
        record = thread_record("run1", state, {}, 0.0)
        self.assertIsNone(record["draft"])
        self.assertEqual(
            (record["calls"], record["raw_outputs"], record["cost_share_usd"]), ([], {}, 0.0)
        )
        json.dumps(record)


class BatchRecordsTest(unittest.TestCase):
    def test_batch_start(self):
        record = batch_start("run1", 15, 200, "mock backend", {"budget_usd": 0.15})
        self.assertEqual(record["type"], "batch_start")
        self.assertEqual(record["config"], {"budget_usd": 0.15})
        self.assertEqual(json.loads(json.dumps(record)), record)

    def test_batch_end_has_every_field_and_serialises_plainly(self):
        technical = make_state("t1")
        unreadable = new_state({"id": "t2"})  # the sorter never said anything about it
        human = new_state({"id": "t3"})
        human.lane_model = human.lane = "human"
        human.action, human.rule = "escalate_human", "sorter_human"
        plan = {"group_size": 1, "n_groups": 4}
        record = batch_end(
            "run1", [technical, unreadable, human], make_calls(), FakeClient(), 1.23456, plan
        )
        self.assertTrue(END_FIELDS <= set(record))
        self.assertEqual(json.loads(json.dumps(record)), record)
        self.assertEqual(record["action_counts"], {"answer": 1, "abstain": 1, "escalate_human": 1})
        self.assertEqual(record["lane_counts"], {"technical": 1, "unsure": 1, "human": 1})
        self.assertEqual(record["rule_counts"]["quoted_answer"], 1)
        self.assertEqual(record["calls_by_tier"], {"fast": 1, "smart": 1})
        self.assertEqual(record["spend_usd"], 0.011)
        self.assertEqual(record["budget_cap_usd"], BUDGET_USD)
        self.assertEqual(record["reserve_left_usd"], 0.139)
        self.assertEqual(record["failures"], 1)
        self.assertEqual(record["failed_calls"], [{"call_id": "other", "error": "boom"}])
        self.assertEqual(record["unparsed_thread_ids"], ["t2"])
        self.assertEqual(record["elapsed_s"], 1.235)
        self.assertEqual(record["answer_plan"], plan)

    def test_budget_skipped_threads_are_not_unparsed(self):
        skipped = new_state({"id": "t5"})
        skipped.lane_model = skipped.lane = "technical"
        skipped.rule = "budget"
        record = batch_end("run1", [skipped], {}, FakeClient(), 0.0, {})
        self.assertEqual(record["unparsed_thread_ids"], [])

    def test_threads_never_sent_to_a_model_are_not_unparsed(self):
        states = []
        for rule in ("unusable_id", "budget", "nothing_retrieved", "pipeline_error"):
            state = new_state({"id": rule})
            state.lane = "technical"  # lane_model stays None, as for a thread never sorted
            state.rule = rule
            states.append(state)
        record = batch_end("run1", states, {}, FakeClient(), 0.0, {})
        self.assertEqual(record["unparsed_thread_ids"], [])
        sent = new_state({"id": "sent"})  # an ordinary thread with no sorter output is listed
        record = batch_end("run1", states + [sent], {}, FakeClient(), 0.0, {})
        self.assertEqual(record["unparsed_thread_ids"], ["sent"])


if __name__ == "__main__":
    unittest.main()
