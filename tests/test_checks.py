"""Decision rules: every rule is reachable and the risky cases abstain."""

from __future__ import annotations

import unittest

from src import checks, parsing
from src.models import Draft, new_state

QUOTE = "Use stream_mode to choose what is streamed."
QUOTE_2 = "Checkpointers save a snapshot at every step."


class FakeQuotes:
    """Stand-in for QuoteIndex: finds a quote only if it is in ``known``."""

    def __init__(self, known):
        self.known = known

    def find(self, quote, min_len=20):
        return self.known.get(quote) if len(quote) >= min_len else None


NOTE_OK = "Alice reports a crash; Bob cannot reproduce it. Open question: which version."

QUOTES = FakeQuotes({QUOTE: "how-tos/streaming.md", QUOTE_2: "concepts/persistence.md"})


def thread(authors):
    return {
        "id": "t01",
        "title": "title",
        "comments": [{"author": a, "body": f"body {i}"} for i, a in enumerate(authors)],
    }


def sorted_state(authors, lane):
    state = new_state(thread(authors))
    state.lane_model = lane
    checks.apply_shape_checks(state)
    return state


def good_draft(**changes):
    fields = {
        "main_problem": "m",
        "solves_main": True,
        "quotes": [QUOTE],
        "source": "how-tos/streaming.md#Streaming",
        "answer": "Pass it.",
    }
    fields.update(changes)
    return Draft(**fields)


def decide(draft):
    state = new_state(thread(["a"]))
    state.draft = draft
    checks.decide_technical(state, QUOTES)
    return state


class ShapeCheckTests(unittest.TestCase):
    def test_real_resolution_stands(self):
        state = sorted_state(["asker", "helper", "asker"], "resolved")
        self.assertEqual((state.lane, state.lane_note), ("resolved", None))

    def test_different_user_confirmation_is_not_resolved(self):
        state = sorted_state(["asker", "helper", "bystander"], "resolved")
        self.assertEqual(state.lane, "technical")
        self.assertTrue(state.lane_note)

    def test_too_short_or_single_voice_is_not_resolved(self):
        self.assertEqual(sorted_state(["asker", "asker"], "resolved").lane, "technical")
        self.assertEqual(sorted_state(["asker", "asker", "asker"], "resolved").lane, "technical")

    def test_two_author_thread_can_be_contested(self):
        self.assertEqual(sorted_state(["a", "b"], "contested").lane, "contested")

    def test_single_author_thread_is_not_contested(self):
        state = sorted_state(["a", "a", "a"], "contested")
        self.assertEqual(state.lane, "technical")
        self.assertTrue(state.lane_note)

    def test_other_lanes_pass_through_and_missing_lane_is_unsure(self):
        for lane in ("technical", "human", "unsure"):
            self.assertEqual(sorted_state(["a"], lane).lane, lane)
        self.assertEqual(sorted_state(["a"], None).lane, "unsure")
        self.assertEqual(sorted_state(["a"], "nonsense").lane, "unsure")

    def test_empty_thread_does_not_crash(self):
        state = new_state({"id": "x"})
        state.lane_model = "resolved"
        checks.apply_shape_checks(state)
        self.assertEqual(state.lane, "technical")


class CheckQuotesTests(unittest.TestCase):
    def test_short_quotes_are_skipped_and_found_ones_report_the_path(self):
        draft = good_draft(quotes=["short", QUOTE, "this one is long enough but unknown"])
        self.assertEqual(
            checks.check_quotes(draft, QUOTES),
            [
                {"quote": QUOTE, "found_in": "how-tos/streaming.md"},
                {"quote": "this one is long enough but unknown", "found_in": None},
            ],
        )


class SubstantialQuoteTests(unittest.TestCase):
    def test_table_separator_and_punctuation_runs_are_not_substantial(self):
        self.assertFalse(checks._is_substantial("| --- | --- | --- | --- |"))
        self.assertFalse(checks._is_substantial("-" * 40))
        self.assertFalse(checks._is_substantial("one two three"))  # too short
        self.assertFalse(checks._is_substantial("abcdefghijklmnopqrstuvwxyz"))  # one word only

    def test_sentence_and_code_call_are_substantial(self):
        self.assertTrue(checks._is_substantial("Use stream_mode to choose what is streamed."))
        self.assertTrue(
            checks._is_substantial('graph.invoke(inputs, config={"recursion_limit": 5})')
        )

    def test_whitespace_is_collapsed_before_counting(self):
        self.assertFalse(checks._is_substantial("a   b   c"))


class DecideTechnicalTests(unittest.TestCase):
    def assert_abstains(self, state, rule):
        self.assertEqual((state.action, state.rule, state.answer), ("abstain", rule, None))

    def test_no_draft(self):
        self.assert_abstains(decide(None), "no_draft")

    def test_draft_without_answer_text(self):
        self.assert_abstains(decide(good_draft(answer=None)), "no_draft")

    def test_not_covered(self):
        self.assert_abstains(decide(Draft(not_covered="missing", answer=None)), "not_covered")

    def test_main_problem_not_solved(self):
        self.assert_abstains(decide(good_draft(solves_main=False)), "main_problem_not_solved")
        self.assert_abstains(decide(good_draft(solves_main=None)), "main_problem_not_solved")

    def test_answer_block_saying_no_abstains(self):
        text = (
            "=== t01 ===\nMAIN_PROBLEM: p\nSOLVES_MAIN_PROBLEM: no\n"
            f"QUOTE: {QUOTE}\nSOURCE: s\nANSWER: The documentation does not cover this."
        )
        draft = parsing.parse_answers(text, {"t01"})["t01"]
        self.assert_abstains(decide(draft), "main_problem_not_solved")

    def test_missing_or_short_quote(self):
        self.assert_abstains(decide(good_draft(quotes=[])), "no_substantial_quote")
        self.assert_abstains(decide(good_draft(quotes=["too short"])), "no_substantial_quote")

    def test_quote_not_in_docs(self):
        self.assert_abstains(
            decide(good_draft(quotes=["a sentence that is not in any doc"])), "quote_not_in_docs"
        )

    def test_one_verified_quote_is_enough_and_misses_stay_in_the_log(self):
        state = decide(good_draft(quotes=["a sentence that is not in any doc", QUOTE]))
        self.assertEqual((state.action, state.rule), ("answer", "quoted_answer"))
        self.assertEqual([c["found_in"] is None for c in state.quote_checks], [True, False])

    def test_all_quotes_missing_abstains(self):
        state = decide(
            good_draft(
                quotes=["a sentence that is not in any doc", "another invented sentence here"]
            )
        )
        self.assert_abstains(state, "quote_not_in_docs")
        self.assertEqual(len(state.quote_checks), 2)

    def test_quoted_answer_uses_model_source(self):
        state = decide(good_draft())
        self.assertEqual((state.action, state.rule), ("answer", "quoted_answer"))
        self.assertEqual(state.answer, "Pass it.\n\nSource: how-tos/streaming.md#Streaming")

    def test_quoted_answer_falls_back_to_first_verified_path(self):
        state = decide(good_draft(source=None, quotes=[QUOTE_2, QUOTE]))
        self.assertEqual(state.answer, "Pass it.\n\nSource: concepts/persistence.md")

    def test_source_label_naming_a_verified_page_is_kept(self):
        state = decide(good_draft(source="concepts/persistence.md#Saving", quotes=[QUOTE, QUOTE_2]))
        self.assertEqual(state.answer, "Pass it.\n\nSource: concepts/persistence.md#Saving")

    def test_source_label_naming_an_unverified_page_is_replaced(self):
        state = decide(good_draft(source="how-tos/other.md#Invented", quotes=[QUOTE_2, QUOTE]))
        self.assertEqual(state.answer, "Pass it.\n\nSource: concepts/persistence.md")
        state = decide(good_draft(source="how-tos/streaming.md.bak#x"))
        self.assertEqual(state.answer, "Pass it.\n\nSource: how-tos/streaming.md")

    def test_every_documented_rule_is_reachable(self):
        reached = {
            decide(None).rule,
            decide(Draft(not_covered="x")).rule,
            decide(good_draft(solves_main=False)).rule,
            decide(good_draft(quotes=[])).rule,
            decide(good_draft(quotes=["a sentence that is not in any doc"])).rule,
            decide(good_draft()).rule,
        }
        self.assertEqual(
            reached,
            {
                "no_draft",
                "not_covered",
                "main_problem_not_solved",
                "no_substantial_quote",
                "quote_not_in_docs",
                "quoted_answer",
            },
        )


class DecideOtherTests(unittest.TestCase):
    def decide_lane(self, lane, summary=None, authors=("alice", "bob")):
        state = new_state(thread(list(authors)))
        state.lane, state.summary = lane, summary
        checks.decide_other(state)
        return state.action, state.rule

    def test_each_lane(self):
        self.assertEqual(self.decide_lane("human"), ("escalate_human", "sorter_human"))
        self.assertEqual(self.decide_lane("resolved"), ("close_resolved", "asker_confirmed_last"))
        self.assertEqual(
            self.decide_lane("contested", NOTE_OK), ("escalate_contested", "summary_ok")
        )
        self.assertEqual(self.decide_lane("contested"), ("abstain", "summary_missing"))
        self.assertEqual(self.decide_lane("unsure"), ("abstain", "sorter_unsure"))

    def test_every_documented_rule_is_reachable(self):
        reached = {
            self.decide_lane(lane, NOTE_OK)[1]
            for lane in ("human", "resolved", "contested", "unsure")
        }
        reached.add(self.decide_lane("contested")[1])
        reached.add(self.decide_lane("contested", "<thread id='x'> Alice and Bob")[1])
        reached.add(self.decide_lane("contested", "a note")[1])
        self.assertEqual(
            reached,
            {
                "sorter_human",
                "asker_confirmed_last",
                "summary_ok",
                "summary_missing",
                "summary_malformed",
                "summary_missing_authors",
                "sorter_unsure",
            },
        )

    def test_summary_rule_order(self):
        self.assertEqual(self.decide_lane("contested", ""), ("abstain", "summary_missing"))
        self.assertEqual(self.decide_lane("contested", None), ("abstain", "summary_missing"))
        # malformed is checked before authors, so a note with names can still be malformed
        self.assertEqual(
            self.decide_lane("contested", NOTE_OK + '\n<thread id="t">'),
            ("abstain", "summary_malformed"),
        )
        self.assertEqual(
            self.decide_lane("contested", NOTE_OK + "\n=== t01 ==="),
            ("abstain", "summary_malformed"),
        )
        self.assertEqual(
            self.decide_lane("contested", "nobody is named here"),
            ("abstain", "summary_missing_authors"),
        )

    def test_summary_names_authors(self):
        def state(authors, summary):
            st = new_state(thread(authors))
            st.summary = summary
            return st

        self.assertTrue(
            checks.summary_names_authors(state(["alice", "bob"], "ALICE saw it, Bob did not"))
        )
        self.assertFalse(
            checks.summary_names_authors(state(["alice", "bob"], "only alice is named"))
        )
        self.assertFalse(checks.summary_names_authors(state(["alice", "bob"], None)))
        self.assertTrue(
            checks.summary_names_authors(state(["alice", "bob", "carol"], "bob and carol"))
        )
        # fewer than two distinct non-empty authors: False, even if the note names them
        self.assertFalse(checks.summary_names_authors(state(["alice", "alice"], "alice alice")))
        self.assertFalse(checks.summary_names_authors(state(["alice", ""], "alice")))
        self.assertFalse(checks.summary_names_authors(state([], "alice bob")))


class ApplyHumanConfirmTests(unittest.TestCase):
    def confirmed(self, lane, verdict):
        state = new_state(thread(["a"]))
        state.lane, state.human_confirm = lane, verdict
        checks.apply_human_confirm(state)
        return state

    def test_person_keeps_the_human_lane(self):
        state = self.confirmed("human", "person")
        self.assertEqual((state.lane, state.lane_note), ("human", None))

    def test_docs_demotes_to_technical_with_a_note(self):
        state = self.confirmed("human", "docs")
        self.assertEqual(
            (state.lane, state.lane_note),
            ("technical", "human lane not confirmed by the second check"),
        )

    def test_unreadable_verdict_demotes_with_the_other_note(self):
        state = self.confirmed("human", None)
        self.assertEqual(
            (state.lane, state.lane_note), ("technical", "human lane: second check unreadable")
        )

    def test_a_non_human_lane_is_untouched(self):
        for lane in ("technical", "contested", "resolved", "unsure"):
            state = self.confirmed(lane, "docs")
            self.assertEqual((state.lane, state.lane_note), (lane, None))


if __name__ == "__main__":
    unittest.main()
