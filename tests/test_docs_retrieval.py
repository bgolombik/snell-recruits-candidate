"""Chunker, BM25, quote matching and vocabulary checks. Offline and fast."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from src.docs import MAX_CHUNK_CHARS, Chunk, load_docs
from src.retrieval import (
    Bm25Index,
    QuoteIndex,
    absent_words,
    normalize,
    section_index,
    tokens,
)

REAL_DOCS = pathlib.Path(__file__).resolve().parent.parent / "docs"

PAGE = """intro line

# Top

top text

## Middle

middle text

```sh
# not a heading
## still not a heading
```

### Leaf

leaf text

## Sibling

sibling text
"""


def chunks_from(files: dict[str, str]) -> list[Chunk]:
    """Write ``files`` to a temp docs folder and chunk it."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for name, text in files.items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        return load_docs(root)


class ChunkerTests(unittest.TestCase):
    def test_heading_trail_and_preamble(self) -> None:
        chunks = chunks_from({"a.md": PAGE})
        self.assertEqual(
            [c.heading for c in chunks],
            ["", "Top", "Top > Middle", "Top > Middle > Leaf", "Top > Sibling"],
        )

    def test_headings_inside_fences_do_not_split(self) -> None:
        chunks = chunks_from({"a.md": PAGE})
        middle = next(c for c in chunks if c.heading == "Top > Middle")
        self.assertIn("## still not a heading", middle.text)
        self.assertFalse(any(c.heading.endswith("still not a heading") for c in chunks))

    def test_citation_and_paths(self) -> None:
        chunks = chunks_from({"sub/b.md": "# Title\n\nbody"})
        self.assertEqual(chunks[0].citation, "sub/b.md#Title")
        self.assertEqual(Chunk("x.md", "", "t").citation, "x.md")

    def test_snapshot_page_is_skipped(self) -> None:
        chunks = chunks_from({"SNAPSHOT.md": "# Meta\n\ntext", "a.md": "# A\n\ntext"})
        self.assertEqual({c.path for c in chunks}, {"a.md"})

    def test_long_section_splits_at_blank_lines_outside_fences(self) -> None:
        fence = "```py\n" + "x = 1\n\n" * 40 + "```"  # blank lines inside the fence
        paragraph = "word " * 300
        body = f"{paragraph}\n\n{paragraph}\n\n{fence}\n\n{paragraph}\n\n{paragraph}"
        chunks = chunks_from({"a.md": "# Long\n\n" + body})
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertEqual(chunk.text.count("```") % 2, 0, "a part cut a fence in half")
        self.assertEqual(
            sum(len(c.text.split()) for c in chunks), len(("# Long\n\n" + body).split())
        )

    def test_real_docs_chunk_count_and_size(self) -> None:
        chunks = load_docs(REAL_DOCS)
        self.assertGreater(len(chunks), 300)
        self.assertNotIn("SNAPSHOT.md", {c.path for c in chunks})
        self.assertTrue(all(c.text.strip() for c in chunks))
        self.assertTrue(all(c.text.count("```") % 2 == 0 for c in chunks))
        self.assertLess(max(len(c.text) for c in chunks), 4 * MAX_CHUNK_CHARS)


class TokenTests(unittest.TestCase):
    def test_identifiers_keep_whole_and_parts(self) -> None:
        self.assertEqual(
            tokens("add_conditional_edges"),
            ["add_conditional_edges", "add", "conditional", "edges"],
        )
        self.assertEqual(tokens("StateGraph"), ["stategraph", "state", "graph"])

    def test_stopwords_and_short_words_dropped(self) -> None:
        self.assertEqual(tokens("How do I x it"), [])


class Bm25Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.chunks = [
            Chunk("a.md", "Cooking", "boil water and add pasta"),
            Chunk(
                "b.md", "Checkpointing", "use a checkpointer to persist thread state between runs"
            ),
            Chunk("c.md", "Gardening", "water the plants daily"),
        ]
        self.index = Bm25Index(self.chunks)

    def test_obvious_match_ranks_first(self) -> None:
        results = self.index.search("how do I persist state with a checkpointer", k=3)
        self.assertEqual(results[0][1], 1)

    def test_only_matching_chunks_returned_best_first(self) -> None:
        results = self.index.search("water", k=3)
        self.assertEqual({i for _, i in results}, {0, 2})
        self.assertGreaterEqual(results[0][0], results[1][0])

    def test_k_limits_and_no_match_is_empty(self) -> None:
        self.assertEqual(len(self.index.search("water", k=1)), 1)
        self.assertEqual(self.index.search("zzzzqqqq"), [])

    def test_ties_break_by_chunk_index(self) -> None:
        twins = Bm25Index([Chunk("a.md", "", "alpha beta"), Chunk("a.md", "", "alpha beta")])
        self.assertEqual([i for _, i in twins.search("alpha")], [0, 1])

    def test_vocab_covers_path_heading_and_text(self) -> None:
        for word in ("cooking", "pasta", "checkpointer"):
            self.assertIn(word, self.index.vocab)

    def test_empty_corpus_is_safe(self) -> None:
        self.assertEqual(Bm25Index([]).search("anything"), [])

    def test_real_docs_find_checkpointer_page(self) -> None:
        chunks = load_docs(REAL_DOCS)
        top = Bm25Index(chunks).search("how do I use a checkpointer to persist state", k=3)
        self.assertTrue(any("checkpoint" in chunks[i].citation.lower() for _, i in top))


class QuoteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = QuoteIndex(
            [
                Chunk("a.md", "One", "Use **`add_edge`** to connect two nodes\nin the graph."),
                Chunk("a.md", "Two", "The checkpointer saves state after every step."),
                Chunk("b.md", "Other", "Something else entirely, with “curly” quotes."),
            ]
        )

    def test_true_quote_found(self) -> None:
        self.assertEqual(self.index.find("The checkpointer saves state after every step."), "a.md")

    def test_markdown_whitespace_and_case_tolerated(self) -> None:
        self.assertEqual(self.index.find("use add_edge to connect two nodes in the graph"), "a.md")

    def test_quote_may_span_chunks_of_one_page(self) -> None:
        self.assertEqual(self.index.find("in the graph. The checkpointer saves state"), "a.md")

    def test_curly_quotes_unified(self) -> None:
        self.assertEqual(self.index.find('entirely, with "curly" quotes'), "b.md")

    def test_altered_quote_not_found(self) -> None:
        self.assertIsNone(self.index.find("The checkpointer saves state after each step."))

    def test_short_quote_rejected(self) -> None:
        self.assertIsNone(self.index.find("add_edge"))
        self.assertEqual(self.index.find("add_edge", min_len=5), "a.md")

    def test_normalize(self) -> None:
        self.assertEqual(normalize("  **Hi**  `there`\n’x’ "), "hi there 'x'")


class VocabularyTests(unittest.TestCase):
    def test_absent_words_sorted_unique_and_filtered(self) -> None:
        vocab = {"state", "graph"}
        words = absent_words("Zebra zebra state graph apple the ab", vocab)
        self.assertEqual(words, ["apple", "zebra"])

    def test_min_len_applies(self) -> None:
        self.assertEqual(absent_words("abc abcd", set(), min_len=4), ["abcd"])

    def test_section_index_lines(self) -> None:
        chunks = [Chunk("a.md", "H", "t"), Chunk("b.md", "", "t")]
        self.assertEqual(section_index(chunks), "0. a.md#H\n1. b.md")


if __name__ == "__main__":
    unittest.main()
