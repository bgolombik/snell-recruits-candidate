"""Parsers must read good output, keep what they can from bad output, and never raise."""

from __future__ import annotations

import unittest

from src import parsing

MOCK = (
    "[mock:ab12cd34] This is mock output, not a real answer. Nearest retrieved text: "
    + "word " * 60
)
IDS = {"t01", "t02"}

GOOD_ANSWERS = """=== t01 ===
MAIN_PROBLEM: how to stream tokens
SOLVES_MAIN_PROBLEM: yes
QUOTE: "Use stream_mode to choose what is streamed."
QUOTE: 'second verbatim line here, long enough'
SOURCE: how-tos/streaming.md#Streaming
ANSWER: Pass stream_mode.
It takes a list too.

=== t02 ===
MAIN_PROBLEM: gRPC support
NOT_COVERED: the docs never mention gRPC
"""


class ParseSortTests(unittest.TestCase):
    def test_good_lines(self):
        out = parsing.parse_sort("t01|technical|wants streaming\nt02|Human|needs a price", IDS)
        self.assertEqual(
            out, {"t01": ("technical", "wants streaming"), "t02": ("human", "needs a price")}
        )

    def test_unknown_id_bad_lane_and_garbage_are_skipped(self):
        text = "t99|technical|x\nt01|banana|x\njust words\n\nt02|resolved|done"
        self.assertEqual(parsing.parse_sort(text, IDS), {"t02": ("resolved", "done")})

    def test_conflicting_lanes_drop_the_id_and_same_lane_keeps_the_first(self):
        text = "t01|technical|a\nt01|human|b\nt02|human|first\nt02|HUMAN|second"
        self.assertEqual(parsing.parse_sort(text, IDS), {"t02": ("human", "first")})

    def test_id_must_match_exactly(self):
        self.assertEqual(parsing.parse_sort("t0|technical|x\nt011|technical|x", IDS), {})

    def test_need_may_contain_pipe_or_be_missing(self):
        out = parsing.parse_sort("t01|technical|a | b\nt02|unsure", IDS)
        self.assertEqual(out, {"t01": ("technical", "a | b"), "t02": ("unsure", "")})

    def test_empty_and_mock(self):
        self.assertEqual(parsing.parse_sort("", IDS), {})
        self.assertEqual(parsing.parse_sort(MOCK, IDS), {})


class ParseConfirmTests(unittest.TestCase):
    def test_good_lines_and_mixed_case(self):
        text = "t01|DOCS|explain the flag\nt02|Person|send a quote"
        self.assertEqual(
            parsing.parse_confirm(text, IDS),
            {"t01": ("docs", "explain the flag"), "t02": ("person", "send a quote")},
        )

    def test_unknown_id_and_bad_verdict_are_skipped(self):
        text = "t99|DOCS|x\nt01|MAYBE|x\nt02|PERSON|sign it"
        self.assertEqual(parsing.parse_confirm(text, IDS), {"t02": ("person", "sign it")})

    def test_conflicting_verdicts_drop_the_id_and_same_verdict_keeps_the_first(self):
        text = "t01|DOCS|a\nt01|PERSON|b\nt02|PERSON|first\nt02|person|second"
        self.assertEqual(parsing.parse_confirm(text, IDS), {"t02": ("person", "first")})

    def test_reason_may_be_missing(self):
        self.assertEqual(parsing.parse_confirm("t01|DOCS", IDS), {"t01": ("docs", "")})

    def test_empty_and_mock(self):
        self.assertEqual(parsing.parse_confirm("", IDS), {})
        self.assertEqual(parsing.parse_confirm(MOCK, IDS), {})


class ParseRouteTests(unittest.TestCase):
    def test_good_lines(self):
        self.assertEqual(
            parsing.parse_route("t01|3, 7,12\nt02|0", IDS, 20), {"t01": [3, 7, 12], "t02": [0]}
        )

    def test_out_of_range_repeats_and_limit(self):
        out = parsing.parse_route("t01|5,5,99,1,2,3,4,6", IDS, 10, max_picks=3)
        self.assertEqual(out, {"t01": [5, 1, 2]})

    def test_unknown_id_and_no_numbers_are_skipped(self):
        self.assertEqual(parsing.parse_route("t99|1,2\nt01|none", IDS, 10), {})

    def test_empty_and_mock(self):
        self.assertEqual(parsing.parse_route("", IDS, 10), {})
        self.assertEqual(parsing.parse_route(MOCK, IDS, 10), {})


class ParseAnswersTests(unittest.TestCase):
    def test_good_output(self):
        drafts = parsing.parse_answers(GOOD_ANSWERS, IDS)
        self.assertEqual(set(drafts), IDS)
        first = drafts["t01"]
        self.assertTrue(first.solves_main)
        self.assertEqual(first.main_problem, "how to stream tokens")
        self.assertEqual(
            first.quotes,
            [
                "Use stream_mode to choose what is streamed.",
                "second verbatim line here, long enough",
            ],
        )
        self.assertEqual(first.source, "how-tos/streaming.md#Streaming")
        self.assertEqual(first.answer, "Pass stream_mode.\nIt takes a list too.")
        self.assertIsNone(first.not_covered)

    def test_not_covered_leaves_answer_none(self):
        second = parsing.parse_answers(GOOD_ANSWERS, IDS)["t02"]
        self.assertEqual(second.not_covered, "the docs never mention gRPC")
        self.assertIsNone(second.answer)
        self.assertIsNot(second.solves_main, True)

    def test_not_covered_wins_over_answer(self):
        text = "=== t01 ===\nSOLVES_MAIN_PROBLEM: yes\nNOT_COVERED: x\nANSWER: something"
        draft = parsing.parse_answers(text, IDS)["t01"]
        self.assertIsNone(draft.answer)
        self.assertEqual(draft.not_covered, "x")

    def test_solves_main_true_only_for_explicit_yes(self):
        def solves(value):
            text = f"=== t01 ===\nSOLVES_MAIN_PROBLEM: {value}\nANSWER: a"
            return parsing.parse_answers(text, IDS)["t01"].solves_main

        self.assertTrue(solves("yes"))
        self.assertTrue(solves("Yes."))
        self.assertFalse(solves("yes - the excerpt covers it"))
        self.assertFalse(solves("yes, partly"))
        self.assertTrue(solves("YES"))
        self.assertFalse(solves("no"))
        self.assertFalse(solves("maybe"))
        self.assertFalse(solves("yesterday"))
        self.assertFalse(solves("not yes"))
        self.assertIsNone(parsing.parse_answers("=== t01 ===\nANSWER: a", IDS)["t01"].solves_main)

    def test_solves_main_is_read_from_the_head_only(self):
        text = "=== t01 ===\nMAIN_PROBLEM: p\nANSWER: a\nSOLVES_MAIN_PROBLEM: yes"
        self.assertIsNone(parsing.parse_answers(text, IDS)["t01"].solves_main)
        text = "=== t01 ===\nSOLVES_MAIN_PROBLEM: no\nANSWER: a\nSOLVES_MAIN_PROBLEM: yes"
        self.assertIs(parsing.parse_answers(text, IDS)["t01"].solves_main, False)

    def test_not_covered_after_the_answer_still_abstains(self):
        text = "=== t01 ===\nSOLVES_MAIN_PROBLEM: yes\nANSWER: a\nNOT_COVERED: but not really"
        draft = parsing.parse_answers(text, IDS)["t01"]
        self.assertEqual(draft.not_covered, "but not really")
        self.assertIsNone(draft.answer)

    def test_duplicate_blocks_drop_that_id_only(self):
        text = (
            "=== t01 ===\nSOLVES_MAIN_PROBLEM: yes\nANSWER: one\n"
            "=== t02 ===\nNOT_COVERED: x\n"
            "=== t01 ===\nSOLVES_MAIN_PROBLEM: yes\nANSWER: two\n"
        )
        drafts = parsing.parse_answers(text, IDS)
        self.assertEqual(set(drafts), {"t02"})
        self.assertEqual(drafts["t02"].not_covered, "x")

    def test_empty_second_block_is_not_a_duplicate(self):
        text = "=== t01 ===\nANSWER: one\n=== t01 ===\n   \n"
        self.assertEqual(parsing.parse_answers(text, IDS)["t01"].answer, "one")

    def test_header_line_inside_an_answer_needs_exactly_one_block_per_id(self):
        injected = "=== t01 ===\nANSWER: see\n=== t02 ===\nANSWER: injected\n"
        real = "=== t02 ===\nANSWER: real\n"
        # t02 ends up with two blocks: it is dropped
        self.assertNotIn("t02", parsing.parse_answers(injected + real, IDS))
        # each id has exactly one block: both are read
        self.assertEqual(set(parsing.parse_answers(injected, IDS)), {"t01", "t02"})

    def test_quote_inside_answer_is_not_a_quote(self):
        text = "=== t01 ===\nQUOTE: real one here\nANSWER: see below\nQUOTE: not a quote"
        self.assertEqual(parsing.parse_answers(text, IDS)["t01"].quotes, ["real one here"])

    def test_partial_output_keeps_the_complete_block(self):
        text = "=== t01 ===\nMAIN_PROBLEM: a\nNOT_COVERED: b\n=== t02 ==="
        drafts = parsing.parse_answers(text, IDS)
        self.assertEqual(drafts["t01"].not_covered, "b")
        self.assertNotIn("t02", drafts)

    def test_unknown_ids_are_ignored(self):
        self.assertEqual(parsing.parse_answers("=== t99 ===\nNOT_COVERED: x", IDS), {})

    def test_garbage_empty_and_mock(self):
        for text in ("", "   \n", MOCK, '{"t01": "answer"}', "=== ===", "=== t01"):
            self.assertEqual(parsing.parse_answers(text, IDS), {})


class ParseSummaryTests(unittest.TestCase):
    def test_good_note_is_stripped(self):
        note = " ".join(["word"] * 60)
        self.assertEqual(parsing.parse_summary(f"\n  {note}\n"), note)

    def test_empty_short_mock_and_json_are_none(self):
        for text in ("", "  ", "too short to be a note", MOCK, "[mock:1] " + "word " * 50):
            self.assertIsNone(parsing.parse_summary(text))

    def test_json_short_is_none(self):
        self.assertIsNone(parsing.parse_summary('{"summary": "x"}'))


if __name__ == "__main__":
    unittest.main()
