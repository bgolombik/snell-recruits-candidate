"""Finding documentation: BM25 search, quote checking, vocabulary checks.

Two ideas drive the design. Questions quote identifiers (``add_conditional_edges``,
``StateGraph``), so tokens keep the whole identifier and also its parts. And
an answer is trusted only if its quotes appear in the docs, so quote matching
works on normalised text that ignores markdown and quote style.
"""

from __future__ import annotations

import collections
import math
import re

from .docs import Chunk

#: Words too common to carry signal. Domain words (graph, state) stay in.
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "get",
        "got",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "up",
        "us",
        "use",
        "used",
        "using",
        "want",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "am",
        "been",
        "being",
        "did",
        "doing",
        "had",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "just",
        "more",
        "most",
        "only",
        "other",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "some",
        "such",
        "too",
        "very",
        "were",
        "while",
        "about",
        "after",
        "again",
        "all",
        "also",
        "any",
        "because",
        "before",
        "between",
        "both",
        "each",
        "few",
        "further",
        "once",
        "through",
        "under",
        "until",
        "im",
        "ive",
        "dont",
        "doesnt",
    }
)
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CAMEL_PART = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")
QUOTE_MARKS = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})
MARKDOWN_NOISE = re.compile(r"[`*]")
WHITESPACE = re.compile(r"\s+")


def tokens(text: str) -> list[str]:
    """Lower-cased words; an identifier also yields its snake_case and camelCase parts."""
    out: list[str] = []
    for word in WORD.findall(text):
        low = word.lower()
        if len(low) < 2 or low in STOPWORDS:
            continue
        out.append(low)
        parts = [p.lower() for seg in word.split("_") for p in CAMEL_PART.findall(seg)]
        if len(parts) > 1:
            out += [p for p in parts if len(p) > 1 and p not in STOPWORDS]
    return out


def normalize(text: str) -> str:
    """Make text comparable: plain quotes, no backticks or asterisks, one space, lower case."""
    text = MARKDOWN_NOISE.sub("", text.translate(QUOTE_MARKS))
    return WHITESPACE.sub(" ", text).strip().lower()


def _document_text(chunk: Chunk) -> str:
    """What BM25 sees for a chunk: path words, the heading (twice, to weight it), the body."""
    return f"{chunk.path.replace('/', ' ')} {chunk.heading} {chunk.heading} {chunk.text}"


class Bm25Index:
    """Okapi BM25 over chunks. Built once per run; the corpus is a few hundred chunks."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._term_counts = [collections.Counter(tokens(_document_text(c))) for c in chunks]
        self._lengths = [sum(counts.values()) for counts in self._term_counts]
        self._avg_length = sum(self._lengths) / len(chunks) if chunks else 0.0
        doc_freq: collections.Counter = collections.Counter()
        for counts in self._term_counts:
            doc_freq.update(counts.keys())
        n = len(chunks)
        self._idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in doc_freq.items()}
        self.vocab: set[str] = set(doc_freq)

    def search(self, query: str, k: int = 3) -> list[tuple[float, int]]:
        """Return up to ``k`` ``(score, chunk index)`` pairs, best first, ties by index.

        Chunks that share no token with the query are never returned.
        """
        query_terms = set(tokens(query))
        scored = []
        for index, counts in enumerate(self._term_counts):
            score = self._score(query_terms, counts, self._lengths[index])
            if score:
                scored.append((score, index))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return scored[:k]

    def _score(self, query_terms: set[str], counts: collections.Counter, length: int) -> float:
        """BM25 score of one chunk. Repeated query words count once."""
        norm = 1 - self.b + self.b * length / self._avg_length
        score = 0.0
        for term in query_terms:
            freq = counts.get(term, 0)
            if freq:
                score += self._idf[term] * freq * (self.k1 + 1) / (freq + self.k1 * norm)
        return score


def absent_words(text: str, vocab: set[str], min_len: int = 4) -> list[str]:
    """Words in ``text`` that appear nowhere in the docs.

    A question about a feature the docs never mention is a strong hint that the
    docs cannot answer it, so the answer prompt shows these words to the model.
    """
    return sorted({t for t in tokens(text) if len(t) >= min_len and t not in vocab})


def section_index(chunks: list[Chunk]) -> str:
    """One numbered line per chunk, so a model can pick sections by number."""
    return "\n".join(f"{i}. {c.citation}" for i, c in enumerate(chunks))


class QuoteIndex:
    """Checks that a quoted passage really occurs in the docs."""

    def __init__(self, chunks: list[Chunk]) -> None:
        by_path: dict[str, list[str]] = {}
        for chunk in chunks:
            by_path.setdefault(chunk.path, []).append(chunk.text)
        self._pages = {path: normalize("\n".join(texts)) for path, texts in by_path.items()}

    def find(self, quote: str, min_len: int = 20) -> str | None:
        """Path of the first page containing the quote, or None.

        Quotes shorter than ``min_len`` normalised characters match too easily
        to prove anything, so they return None.
        """
        wanted = normalize(quote)
        if len(wanted) < min_len:
            return None
        for path, text in self._pages.items():
            if wanted in text:
                return path
        return None
