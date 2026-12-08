"""Loading the docs snapshot as heading-aware chunks.

One chunk is one section of a page, so a citation (``path#heading``) points at
text a reader can find. Searching the chunks lives in ``src/retrieval.py``.
"""

from __future__ import annotations

import pathlib
import re
from dataclasses import dataclass

#: Sections longer than this are split, but only at blank lines outside fences.
MAX_CHUNK_CHARS = 4500
HEADING_DEPTH = 3
HEADING = re.compile(rf"^(#{{1,{HEADING_DEPTH}}}) (.+)")
#: Pages that describe the snapshot itself, not the product. Never cite them.
SKIPPED_PAGES = ("SNAPSHOT.md",)


@dataclass(frozen=True)
class Chunk:
    """One retrievable slice of the snapshot."""

    path: str
    heading: str
    text: str

    @property
    def citation(self) -> str:
        return f"{self.path}#{self.heading}" if self.heading else self.path


def _is_fence(line: str) -> bool:
    """True for a line that opens or closes a fenced code block."""
    return line.strip().startswith("```")


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Cut a page into ``(heading trail, body)`` pairs at #, ## and ### headings.

    Lines inside code fences are never headings: a ``# comment`` in a shell
    snippet must not start a new section. The trail ("A > B > C") keeps the
    parent headings so a short subsection still says what it belongs to.
    """
    sections: list[tuple[str, str]] = []
    trail = [""] * HEADING_DEPTH
    buf: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append((" > ".join(h for h in trail if h), body))

    for line in text.split("\n"):
        if _is_fence(line):
            in_fence = not in_fence
        match = None if in_fence else HEADING.match(line)
        if match:
            flush()
            buf = []
            level = len(match.group(1)) - 1
            trail[level] = match.group(2).strip()
            trail[level + 1 :] = [""] * (HEADING_DEPTH - level - 1)
        buf.append(line)
    flush()
    return sections


def _split_long(body: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split an oversized section at blank lines that are outside code fences.

    A part ends at the first such blank line after it passes ``max_chars``, so
    a code block or table is never cut in half. A section with no safe split
    point stays whole.
    """
    parts: list[str] = []
    current: list[str] = []
    size = 0
    in_fence = False
    for line in body.split("\n"):
        if _is_fence(line):
            in_fence = not in_fence
        current.append(line)
        size += len(line) + 1
        if not in_fence and not line.strip() and size > max_chars:
            parts.append("\n".join(current).strip())
            current, size = [], 0
    parts.append("\n".join(current).strip())
    return [p for p in parts if p]


def load_docs(docs_dir: pathlib.Path) -> list[Chunk]:
    """Chunk every markdown page under ``docs_dir``, in sorted path order."""
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.rglob("*.md")):
        rel = str(path.relative_to(docs_dir))
        if rel in SKIPPED_PAGES:
            continue
        for heading, body in _split_sections(path.read_text(encoding="utf-8")):
            chunks += [Chunk(rel, heading, part) for part in _split_long(body)]
    return chunks


def thread_text(thread: dict) -> str:
    """Flatten a thread into one searchable / promptable string."""
    parts = [thread["title"]]
    parts += [f"{c['author']}: {c['body']}" for c in thread["comments"]]
    return "\n\n".join(parts)
