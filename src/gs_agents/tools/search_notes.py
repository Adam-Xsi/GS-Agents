"""Notes search tool over a local folder of Markdown files.

The search is a simple keyword match: a section scores by how many distinct
query terms it contains, with a bonus for terms found in its heading. Only
files inside the notes folder are read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_WORD = re.compile(r"[\w]+", re.UNICODE)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "to", "what",
    "when", "where", "which", "why", "with",
}


class NotesSearchError(ValueError):
    """Raised when the query or the notes folder is invalid."""


@dataclass
class Section:
    file: str
    heading: str
    text: str


def tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def split_sections(path: Path, root: Path) -> list[Section]:
    sections: list[Section] = []
    heading = path.stem
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        # Sections without body text (for example a title followed by a subheading) carry no information.
        if text:
            sections.append(Section(str(path.relative_to(root)), heading, text))

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.lstrip().startswith("#"):
            flush()
            heading = line.lstrip("#").strip()
            buffer = []
        else:
            buffer.append(line)
    flush()
    return sections


class NotesSearch:
    """Keyword search over Markdown notes in one folder."""

    def __init__(self, notes_dir: str | Path, max_results: int = 3, snippet_chars: int = 280) -> None:
        self.root = Path(notes_dir).resolve()
        self.max_results = max_results
        self.snippet_chars = snippet_chars

    def _files(self) -> list[Path]:
        if not self.root.is_dir():
            raise NotesSearchError(f"notes folder not found: {self.root}")
        files = []
        for path in sorted(self.root.rglob("*.md")):
            resolved = path.resolve()
            # Skip symlinks that point outside the notes folder.
            if resolved.is_file() and self.root in resolved.parents:
                files.append(resolved)
        return files

    def search(self, query: str, max_results: int | None = None) -> list[tuple[float, Section]]:
        if not isinstance(query, str) or not query.strip():
            raise NotesSearchError("query must be a non-empty string")
        terms = {t for t in tokenize(query) if t not in _STOPWORDS} or set(tokenize(query))
        limit = max_results if max_results is not None else self.max_results
        scored: list[tuple[float, Section]] = []
        for path in self._files():
            for section in split_sections(path, self.root):
                body = set(tokenize(section.text))
                head = set(tokenize(section.heading))
                score = sum(1.0 for t in terms if t in body) + sum(1.5 for t in terms if t in head)
                if score > 0:
                    scored.append((score, section))
        scored.sort(key=lambda item: (-item[0], item[1].file, item[1].heading))
        return scored[: max(1, int(limit))]

    def __call__(self, query: str, max_results: int | None = None) -> str:
        hits = self.search(query, max_results)
        if not hits:
            return f"No notes matched '{query}'."
        lines = []
        for _, section in hits:
            snippet = " ".join(section.text.split())
            if len(snippet) > self.snippet_chars:
                snippet = snippet[: self.snippet_chars - 3] + "..."
            lines.append(f"[{section.file} > {section.heading}] {snippet}")
        return "\n".join(lines)
