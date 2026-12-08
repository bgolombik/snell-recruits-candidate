"""End-to-end tests of ``run_batch`` and the stages. Offline: a mock client or a scripted fake."""

from __future__ import annotations

import json
import pathlib
import re
import tempfile
import unittest
from unittest import mock

from src import pipeline
from src.budget import BUDGET_USD
from src.docs import load_docs
from src.llm_client import CostTracker, LLMClient, LLMError
from src.models import new_state
from src.pipeline import ACTIONS, run_batch
from src.prompts import (
    ANSWER_SYSTEM,
    CONFIRM_SYSTEM,
    MAX_BODY_CHARS,
    ROUTE_SYSTEM,
    SORT_SYSTEM,
    SUMMARY_SYSTEM,
    render_thread,
    sort_prompt,
)
from src.run import validate

ROOT = pathlib.Path(__file__).resolve().parent.parent

REAL_QUOTE = "Use stream_mode to choose what is streamed from the graph."
FAKE_QUOTE = "Set the flux_capacitor flag to enable time travel mode."
NOTE = " ".join(f"word{i}" for i in range(60)) + " asker a b c"  # long enough; names the authors

PAGE = f"# Streaming\n\n## Modes\n\n{REAL_QUOTE}\n\n## Other\n\nCheckpointers save a snapshot.\n"


def make_thread(thread_id, authors=("asker",), title="How do I stream?"):
    comments = [
        {"author": a, "body": f"comment {i} from {a}", "ts": i} for i, a in enumerate(authors)
    ]
    return {"id": thread_id, "title": title, "comments": comments}


def answer_block(thread_id, quote=REAL_QUOTE):
    return (
        f"=== {thread_id} ===\nMAIN_PROBLEM: stream\nSOLVES_MAIN_PROBLEM: yes\nQUOTE: {quote}\n"
        "SOURCE: streaming.md#Streaming > Modes\nANSWER: Pass stream_mode."
    )


def not_covered_block(thread_id):
    return f"=== {thread_id} ===\nMAIN_PROBLEM: stream\nNOT_COVERED: the docs never mention it"


class FakeClient:
    """Scripted test double. It reads the system prompt to learn which stage is calling.

    ``lanes`` maps thread id to the sorter's lane (default technical). ``blocks`` maps
    thread id to the answer block (default: a real quote). ``confirm`` maps thread id to the
    confirm line's verdict (default PERSON); a verdict of ``None`` leaves that thread out of
    the reply. It charges like ``LLMClient``.
    """

    mock = False
    max_retries = 3

    def __init__(self, lanes=None, blocks=None, confirm=None):
        self.lanes = lanes or {}
        self.confirm = confirm or {}
        self.blocks = blocks or {}
        self.cost = CostTracker()
        self.stages = []
        self.answer_ids = []
        self.no_route = set()  # thread ids the router gives no sections

    def describe(self):
        return "scripted fake"

    def complete(self, prompt, tier="fast", system="", max_tokens=1024):
        self.cost.record(tier)
        if system == SORT_SYSTEM:
            self.stages.append("sort")
            ids = re.findall(r'<thread id="([^"]*)"', prompt)
            return "\n".join(f"{i}|{self.lanes.get(i, 'technical')}|needs help" for i in ids)
        if system == CONFIRM_SYSTEM:
            self.stages.append("confirm")
            ids = re.findall(r'<thread id="([^"]*)"', prompt)
            return "\n".join(
                f"{i}|{self.confirm.get(i, 'PERSON')}|reason" for i in ids if self.confirm.get(i, 1)
            )
        if system == ROUTE_SYSTEM:
            self.stages.append("route")
            ids = re.findall(r'<thread id="([^"]*)"', prompt)
            return "\n".join(f"{i}|0,1" for i in ids if i not in self.no_route)
        if system == ANSWER_SYSTEM:
            self.stages.append("answer")
            ids = re.findall(r'<case id="([^"]*)"', prompt)
            self.answer_ids.extend(ids)
            return "\n\n".join(self.blocks.get(i) or answer_block(i) for i in ids)
        if system == SUMMARY_SYSTEM:
            self.stages.append("summary")
            return NOTE
        raise AssertionError("unknown system prompt")


class RaisingClient(FakeClient):
    """Every call fails after the client's own retries, which are charged."""

    def complete(self, prompt, tier="fast", system="", max_tokens=1024):
        for _ in range(self.max_retries):
            self.cost.record(tier)
            self.cost.record_failure()
        raise LLMError("always fails")


class PipelineCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        (pathlib.Path(tmp.name) / "streaming.md").write_text(PAGE, encoding="utf-8")
        self.docs = load_docs(pathlib.Path(tmp.name))

    def run_fake(self, threads, client=None):
        records = []
        client = client or FakeClient()
        results = run_batch(threads, client, self.docs, records.append)
        return results, records, client

    def by_id(self, results):
        return {r["id"]: r for r in results}


class MockClientTest(unittest.TestCase):
    def test_every_thread_abstains_cheaply(self):
        threads = json.loads((ROOT / "data" / "dev_threads.json").read_text(encoding="utf-8"))
        docs = load_docs(ROOT / "docs")
        client = LLMClient(use_mock=True)
        records = []
        results = run_batch(threads, client, docs, records.append)

        self.assertEqual([r["id"] for r in results], [t["id"] for t in threads])
        self.assertEqual(validate(results, threads), [])
        self.assertTrue(all(r["action"] == "abstain" for r in results))
        self.assertEqual([r["type"] for r in records].count("thread"), len(threads))
        self.assertEqual(records[0]["type"], "batch_start")
        self.assertEqual(records[-1]["type"], "batch_end")
        self.assertEqual(len(records), len(threads) + 2)
        self.assertEqual([r["thread_id"] for r in records[1:-1]], [t["id"] for t in threads])
        for record in records:
            json.dumps(record)
        self.assertTrue({r["rule"] for r in records[1:-1]} <= {"sorter_unsure"})
        self.assertLessEqual(client.cost.spend, BUDGET_USD)
        self.assertIsNone(records[-1]["error"])


class ScriptedClientTest(PipelineCase):
    def test_each_lane_ends_in_the_right_action(self):
        threads = [
            make_thread("good"),
            make_thread("fake"),
            make_thread("nocover"),
            make_thread("human"),
            make_thread("closed", ("asker", "helper", "asker")),
            make_thread("other_user", ("asker", "helper", "bystander")),
            make_thread("fight", ("asker", "a", "b")),
        ]
        client = FakeClient(
            lanes={
                "human": "human",
                "closed": "resolved",
                "other_user": "resolved",
                "fight": "contested",
            },
            blocks={
                "fake": answer_block("fake", FAKE_QUOTE),
                "nocover": not_covered_block("nocover"),
                "other_user": not_covered_block("other_user"),
            },
        )
        results, records, _ = self.run_fake(threads, client)
        got = self.by_id(results)
        rules = {r["thread_id"]: r["rule"] for r in records if r["type"] == "thread"}

        self.assertEqual(validate(results, threads), [])
        self.assertEqual(got["good"]["action"], "answer")
        self.assertEqual(
            got["good"]["answer"].splitlines()[-1], "Source: streaming.md#Streaming > Modes"
        )
        self.assertIsNone(got["good"]["summary"])
        self.assertEqual((got["fake"]["action"], rules["fake"]), ("abstain", "quote_not_in_docs"))
        self.assertEqual((got["nocover"]["action"], rules["nocover"]), ("abstain", "not_covered"))
        self.assertEqual(got["human"]["action"], "escalate_human")
        self.assertEqual(got["closed"]["action"], "close_resolved")
        self.assertNotEqual(got["other_user"]["action"], "close_resolved")
        self.assertEqual(got["other_user"]["action"], "abstain")
        self.assertEqual(got["fight"]["action"], "escalate_contested")
        self.assertTrue(got["fight"]["summary"])
        self.assertIsNone(got["fight"]["answer"])

    def test_records_name_calls_and_keep_input_order(self):
        threads = [make_thread("a"), make_thread("b", ("asker", "x", "y"))]
        _, records, _ = self.run_fake(threads, FakeClient(lanes={"b": "contested"}))
        thread_records = [r for r in records if r["type"] == "thread"]
        self.assertEqual([r["thread_id"] for r in thread_records], ["a", "b"])
        self.assertEqual(
            [r["type"] for r in records], ["batch_start", "thread", "thread", "batch_end"]
        )
        purposes = {r["thread_id"]: [c["purpose"] for c in r["calls"]] for r in thread_records}
        self.assertEqual(purposes["a"], ["sort", "route", "answer"])
        self.assertEqual(purposes["b"], ["sort", "summary"])
        self.assertEqual(thread_records[0]["retrieved"][0]["source"], "bm25")
        for record in records:
            json.dumps(record)

    def test_contested_summaries_are_paid_before_planning(self):
        _, _, client = self.run_fake(
            [make_thread("c", ("a", "b", "c"))], FakeClient(lanes={"c": "contested"})
        )
        self.assertEqual(client.stages, ["sort", "summary"])

    def test_empty_batch_makes_no_calls(self):
        results, records, client = self.run_fake([])
        self.assertEqual(results, [])
        self.assertEqual(client.cost.total_calls, 0)
        self.assertEqual([r["type"] for r in records], ["batch_start", "batch_end"])

    def test_lane_with_no_threads_makes_no_calls(self):
        _, _, client = self.run_fake([make_thread("h")], FakeClient(lanes={"h": "human"}))
        self.assertEqual(client.stages, ["sort", "confirm"])

    def test_batch_with_no_human_lane_threads_makes_no_confirm_call(self):
        _, _, client = self.run_fake([make_thread("a"), make_thread("b")])
        self.assertNotIn("confirm", client.stages)

    def test_human_thread_confirmed_person_escalates(self):
        results, records, client = self.run_fake(
            [make_thread("h")], FakeClient(lanes={"h": "human"}, confirm={"h": "person"})
        )
        record = records[1]
        self.assertEqual(results[0]["action"], "escalate_human")
        self.assertEqual(client.stages, ["sort", "confirm"])
        self.assertEqual(record["human_confirm"], "person")
        self.assertEqual(record["human_confirm_reason"], "reason")
        self.assertEqual([c["purpose"] for c in record["calls"]], ["sort", "confirm"])

    def test_human_thread_confirmed_docs_is_answered_like_a_technical_thread(self):
        client = FakeClient(
            lanes={"h": "human", "n": "human"},
            confirm={"h": "DOCS", "n": "DOCS"},
            blocks={"n": not_covered_block("n")},
        )
        results, records, client = self.run_fake([make_thread("h"), make_thread("n")], client)
        got = self.by_id(results)
        rules = {r["thread_id"]: r["rule"] for r in records if r["type"] == "thread"}
        self.assertEqual(got["h"]["action"], "answer")
        self.assertEqual(got["n"]["action"], "abstain")
        self.assertEqual((rules["h"], rules["n"]), ("quoted_answer", "not_covered"))
        self.assertEqual(client.stages[:3], ["sort", "confirm", "route"])
        thread_records = [r for r in records if r["type"] == "thread"]
        self.assertEqual(thread_records[0]["lane"], "technical")
        self.assertEqual(
            thread_records[0]["lane_note"], "human lane not confirmed by the second check"
        )

    def test_unreadable_confirm_never_escalates(self):
        client = FakeClient(lanes={"h": "human"}, confirm={"h": "MAYBE"})
        results, records, _ = self.run_fake([make_thread("h")], client)
        record = records[1]
        self.assertNotEqual(results[0]["action"], "escalate_human")
        self.assertIsNone(record["human_confirm"])
        self.assertEqual(record["lane_note"], "human lane: second check unreadable")

    def test_confirm_reply_missing_for_a_thread_never_escalates(self):
        client = FakeClient(lanes={"h": "human"}, confirm={"h": None})
        results, _, _ = self.run_fake([make_thread("h")], client)
        self.assertNotEqual(results[0]["action"], "escalate_human")

    def test_failing_confirm_call_never_escalates(self):
        class ConfirmFails(FakeClient):
            def complete(self, prompt, tier="fast", system="", max_tokens=1024):
                if system == CONFIRM_SYSTEM:
                    return RaisingClient.complete(self, prompt, tier, system, max_tokens)
                return super().complete(prompt, tier, system, max_tokens)

        client = ConfirmFails(lanes={"h": "human"})
        results, records, _ = self.run_fake([make_thread("h")], client)
        self.assertNotEqual(results[0]["action"], "escalate_human")
        self.assertEqual(records[-1]["failed_calls"][0]["call_id"], "confirm-0")

    def test_every_call_failing_gives_all_abstain(self):
        threads = [make_thread("a"), make_thread("b")]
        results, records, client = self.run_fake(threads, RaisingClient())
        self.assertEqual([r["action"] for r in results], ["abstain", "abstain"])
        self.assertEqual(validate(results, threads), [])
        self.assertLessEqual(client.cost.spend, BUDGET_USD)
        self.assertEqual(records[-1]["calls_by_tier"], dict(client.cost.calls))

    def test_unexpected_exception_abstains_everything_and_is_logged(self):
        threads = [make_thread("a"), make_thread("b")]
        with mock.patch.object(pipeline, "sort_stage", side_effect=RuntimeError("boom")):
            results, records, _ = self.run_fake(threads)
        self.assertEqual([r["action"] for r in results], ["abstain", "abstain"])
        self.assertEqual({r["rule"] for r in records if r["type"] == "thread"}, {"pipeline_error"})
        self.assertIn("RuntimeError: boom", records[-1]["error"])

    def test_one_failing_group_does_not_touch_the_others(self):
        threads = [make_thread(f"t{i}") for i in range(25)]  # three sort groups of 10, 10, 5

        def flaky(group):
            if group[0].id == "t10":
                raise RuntimeError("bad group")
            return sort_prompt(group)

        with mock.patch("src.stages.sort_prompt", flaky):
            results, records, _ = self.run_fake(threads)
        actions = [r["action"] for r in results]
        self.assertEqual(actions[:10], ["answer"] * 10)
        self.assertEqual(actions[10:20], ["abstain"] * 10)
        self.assertEqual(actions[20:], ["answer"] * 5)
        failed = records[-1]["failed_calls"]
        self.assertEqual([f["call_id"] for f in failed], ["sort-1"])
        self.assertIn("bad group", failed[0]["error"])

    def test_duplicate_and_missing_ids_do_not_crash(self):
        threads = [
            make_thread("same"),
            make_thread("same", title="other"),
            {"title": "no id", "comments": []},
        ]
        results, records, _ = self.run_fake(threads)
        self.assertEqual([r["id"] for r in results], ["same", "same", ""])
        self.assertEqual([r["action"] for r in results], ["answer", "abstain", "abstain"])
        rules = [r["rule"] for r in records if r["type"] == "thread"]
        self.assertEqual(rules, ["quoted_answer", "unusable_id", "unusable_id"])

    def test_thread_with_nothing_retrieved_is_not_sent_to_the_answer_stage(self):
        blank = {"id": "blank", "title": "?!", "comments": [{"author": "asker", "body": "???"}]}
        client = FakeClient()
        client.no_route.add("blank")
        results, records, _ = self.run_fake([make_thread("good"), blank], client)
        got = self.by_id(results)
        rules = {r["thread_id"]: r["rule"] for r in records if r["type"] == "thread"}
        self.assertEqual(client.answer_ids, ["good"])
        self.assertEqual((got["blank"]["action"], rules["blank"]), ("abstain", "nothing_retrieved"))
        self.assertEqual(got["good"]["action"], "answer")
        self.assertEqual(records[-1]["unparsed_thread_ids"], [])

    def test_malformed_threads_never_crash_and_ids_round_trip(self):
        threads = [
            make_thread("good"),
            "not a dict",
            {"id": 7, "title": "x", "comments": "abc"},
            {"id": None},
            {"title": "no id", "comments": [None]},
        ]
        client = FakeClient()
        results, records, _ = self.run_fake(threads, client)
        self.assertEqual(len(results), 5)
        self.assertEqual(results[0]["id"], "good")
        self.assertEqual(results[0]["action"], "answer")
        self.assertEqual(results[2]["id"], 7)
        self.assertIsInstance(results[2]["id"], int)
        rules = [r["rule"] for r in records if r["type"] == "thread"]
        self.assertEqual(rules[1], "unusable_id")
        self.assertEqual(rules[3:], ["unusable_id", "unusable_id"])
        self.assertEqual([r["action"] for r in results[3:]], ["abstain", "abstain"])
        self.assertNotIn("None", "".join(client.answer_ids))
        self.assertEqual(len([r for r in records if r["type"] == "thread"]), 5)
        for record in records:
            json.dumps(record)
        self.assertEqual(validate(results[:1] + results[2:3], [threads[0], threads[2]]), [])

    def test_unusable_id_types_abstain(self):
        threads = [
            make_thread("ok"),
            {"id": ["a"], "title": "t"},
            {"id": True, "title": "t"},
            {"id": "  "},
        ]
        _, records, client = self.run_fake(threads)
        rules = [r["rule"] for r in records if r["type"] == "thread"]
        self.assertEqual(rules, ["quoted_answer", "unusable_id", "unusable_id", "unusable_id"])
        self.assertEqual(client.answer_ids, ["ok"])

    def test_a_failing_log_record_does_not_stop_the_others(self):
        real = pipeline.thread_record

        def flaky(run_id, state, calls, spent):
            if state.id == "b":
                raise RuntimeError("cannot build")
            return real(run_id, state, calls, spent)

        threads = [make_thread("a"), make_thread("b"), make_thread("c")]
        with mock.patch.object(pipeline, "thread_record", flaky):
            results, records, _ = self.run_fake(threads)
        self.assertEqual([r["id"] for r in results], ["a", "b", "c"])
        thread_records = [r for r in records if r["type"] == "thread"]
        self.assertEqual([r["thread_id"] for r in thread_records], ["a", "b", "c"])
        fallback = thread_records[1]
        self.assertEqual(
            set(fallback), {"type", "run_id", "thread_id", "action", "rule", "record_error"}
        )
        self.assertIn("cannot build", fallback["record_error"])
        self.assertEqual(records[-1]["type"], "batch_end")
        for record in records:
            json.dumps(record)

    def test_a_raising_log_function_does_not_escape(self):
        def broken(record):
            if record["type"] == "thread":
                raise OSError("disk full")

        results = run_batch([make_thread("a")], FakeClient(), self.docs, broken)
        self.assertEqual(results[0]["action"], "answer")

    def test_thread_without_comments_is_handled(self):
        results, _, _ = self.run_fake([{"id": "empty", "title": "no comments", "comments": []}])
        self.assertEqual(results[0]["id"], "empty")
        self.assertIn(results[0]["action"], ACTIONS)


class BudgetTest(PipelineCase):
    def test_threads_the_budget_cannot_cover_abstain_with_rule_budget(self):
        threads = [make_thread(f"t{i:03d}") for i in range(300)]
        results, records, client = self.run_fake(threads)
        rules = [r["rule"] for r in records if r["type"] == "thread"]

        self.assertLessEqual(client.cost.spend, BUDGET_USD)
        self.assertEqual(validate(results, threads), [])
        covered = rules.count("quoted_answer")
        self.assertGreater(covered, 0)
        self.assertEqual(rules.count("budget"), 300 - covered)
        self.assertEqual(rules[:covered], ["quoted_answer"] * covered)  # first threads are covered
        self.assertEqual(records[-1]["answer_plan"]["threads_covered"], covered)
        uncovered = [r for r in records if r["type"] == "thread" and r["rule"] == "budget"]
        self.assertTrue(all(c["purpose"] == "sort" for r in uncovered for c in r["calls"]))


class RenderThreadTest(unittest.TestCase):
    def test_long_body_and_title_are_cut_with_a_marker(self):
        thread = {
            "id": "x",
            "title": "T" * 5000,
            "comments": [{"author": "a", "body": "z" * 50000}],
        }
        for first_post_only in (True, False):
            text = render_thread(thread, with_shape=True, first_post_only=first_post_only)
            self.assertLess(len(text), MAX_BODY_CHARS + 1000)
            self.assertEqual(text.count("[truncated]"), 2)

    def test_short_text_is_untouched(self):
        thread = {
            "id": "x",
            "title": "short",
            "comments": [{"author": "a", "body": "z" * MAX_BODY_CHARS}],
        }
        self.assertNotIn(
            "[truncated]", render_thread(thread, with_shape=False, first_post_only=True)
        )

    def test_malformed_comments_are_skipped(self):
        thread = {"id": "x", "title": "t", "comments": [None, "str", {"author": "a", "body": "hi"}]}
        self.assertIn("[a] hi", render_thread(thread, with_shape=True, first_post_only=False))
        self.assertIn('comments="1"', render_thread(thread, with_shape=True, first_post_only=False))


class StateDefaultsTest(unittest.TestCase):
    def test_raw_id_is_kept_and_malformed_threads_build(self):
        self.assertEqual(new_state({"id": 7}).raw_id, 7)
        self.assertEqual(new_state({"id": 7}).id, "7")
        self.assertIsNone(new_state("nope").raw_id)
        self.assertEqual(new_state({"id": "a", "comments": [None, 3]}).n_comments, 0)
        self.assertEqual(new_state({"id": None}).id, "")

    def test_undecided_marker_matches_the_model_default(self):
        self.assertEqual(new_state({"id": "x"}).rule, pipeline.UNDECIDED)


if __name__ == "__main__":
    unittest.main()
