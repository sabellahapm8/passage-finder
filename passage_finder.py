"""Passage Finder: find the most relevant passages in a document for a question.

A small, dependency-free TF-IDF search tool. It is a classic information
retrieval method, not a large language model: it ranks the paragraphs of a
document by how well their wording matches your question, and cites the
paragraph number so you can verify every result in the original text.

Everything runs locally. No document ever leaves your machine.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "was", "what", "when", "where", "which", "who", "why",
    "with",
}

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


@dataclass
class Passage:
    """One ranked paragraph from the document."""

    paragraph: int  # 1-based paragraph number in the original document
    score: float  # cosine similarity, 0..1
    text: str
    matched_terms: list[str]
    sentence: int = 1  # 1-based sentence number within the paragraph
    sentence_text: str = ""  # the best-matching sentence, verbatim
    source: str = ""  # document name when searching several documents

    @property
    def citation(self) -> str:
        """Compact, verifiable citation, e.g. ``P2.S1`` or ``notes.txt:P2.S1``."""
        prefix = f"{self.source}:" if self.source else ""
        return f"{prefix}P{self.paragraph}.S{self.sentence}"


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens with common English stop words removed."""
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP_WORDS]


def split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph into sentences, keeping terminal punctuation."""
    parts = re.findall(r"[^.!?]+(?:[.!?]+|$)", paragraph.strip())
    return [part.strip() for part in parts if part.strip()]


def _stem(term: str) -> str:
    """Very light suffix stripping, used only to pick the cited sentence.

    Lets ``open`` match ``opens`` and ``Sundays`` match ``Sunday`` without
    changing the TF-IDF paragraph scores.
    """
    for suffix in ("ing", "ed", "es", "s"):
        if term.endswith(suffix) and len(term) - len(suffix) >= 3:
            return term[: -len(suffix)]
    return term


def best_sentence(paragraph: str, query_terms: list[str]) -> tuple[int, str]:
    """Return (1-based index, text) of the sentence matching the query best."""
    sentences = split_sentences(paragraph) or [paragraph.strip()]
    query = {_stem(term) for term in query_terms}
    scored = []
    for index, sentence in enumerate(sentences):
        tokens = tokenize(sentence)
        hits = len(query & {_stem(t) for t in tokens})
        # Pinpoint citations favour the densest matching sentence on ties,
        # so a short specific sentence beats a long general one.
        density = hits / max(len(tokens), 1)
        scored.append((hits, density, -index, index, sentence))
    _, _, _, index, sentence = max(scored)
    return index + 1, sentence


def split_paragraphs(document: str) -> list[str]:
    """Split a document into non-empty paragraphs on blank lines."""
    return [p.strip() for p in re.split(r"\n\s*\n", document) if p.strip()]


def find_passages(document: str, question: str, top_k: int = 3) -> list[Passage]:
    """Rank one document's paragraphs; see find_passages_in_documents."""
    return find_passages_in_documents([("", document)], question, top_k=top_k)


def find_passages_in_documents(
    documents: list[tuple[str, str]], question: str, top_k: int = 3
) -> list[Passage]:
    """Rank paragraphs across several named documents for a question.

    ``documents`` is a list of ``(source_name, text)`` pairs. Paragraph
    numbers restart in each document and citations carry the source name
    (``notes.txt:P2.S1``). IDF is computed over every paragraph of every
    document, so scores stay comparable across files instead of each file
    being scored on its own scale.

    Returns at most ``top_k`` passages with a positive score, best first.
    Returns an empty list when there are no usable terms or no match.
    """
    entries: list[tuple[str, int, str]] = []  # (source, paragraph no, text)
    for source, document in documents:
        for number, paragraph in enumerate(split_paragraphs(document), start=1):
            entries.append((source, number, paragraph))
    paragraphs = [text for _, _, text in entries]
    query_terms = tokenize(question)
    if not paragraphs or not query_terms or top_k < 1:
        return []

    doc_tokens = [tokenize(p) for p in paragraphs]
    n_docs = len(paragraphs)

    # Inverse document frequency with +1 smoothing.
    doc_freq: Counter[str] = Counter()
    for tokens in doc_tokens:
        doc_freq.update(set(tokens))

    def idf(term: str) -> float:
        return math.log((n_docs + 1) / (doc_freq.get(term, 0) + 1)) + 1.0

    def vector(tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        total = max(len(tokens), 1)
        return {term: (count / total) * idf(term) for term, count in counts.items()}

    query_vec = vector(query_terms)
    query_norm = math.sqrt(sum(v * v for v in query_vec.values()))
    if query_norm == 0:
        return []

    results: list[Passage] = []
    for index, tokens in enumerate(doc_tokens):
        if not tokens:
            continue
        doc_vec = vector(tokens)
        doc_norm = math.sqrt(sum(v * v for v in doc_vec.values()))
        if doc_norm == 0:
            continue
        shared = set(query_vec) & set(doc_vec)
        if not shared:
            continue
        dot = sum(query_vec[t] * doc_vec[t] for t in shared)
        score = dot / (query_norm * doc_norm)
        if score > 0:
            sentence_no, sentence_text = best_sentence(paragraphs[index], query_terms)
            results.append(
                Passage(
                    paragraph=entries[index][1],
                    score=round(score, 4),
                    text=paragraphs[index],
                    matched_terms=sorted(shared),
                    sentence=sentence_no,
                    sentence_text=sentence_text,
                    source=entries[index][0],
                )
            )

    results.sort(key=lambda p: (-p.score, p.source, p.paragraph))
    return results[:top_k]


def format_text(question: str, passages: list[Passage]) -> str:
    lines = [f"Question: {question}", ""]
    if not passages:
        lines.append("No matching passages found. Try different keywords.")
        return "\n".join(lines)
    for rank, passage in enumerate(passages, start=1):
        where = f"{passage.source}, paragraph" if passage.source else "Paragraph"
        lines.append(
            f"{rank}. [{passage.citation}] {where} {passage.paragraph}, "
            f"sentence {passage.sentence} "
            f"(score {passage.score:.4f}, matched: {', '.join(passage.matched_terms)})"
        )
        lines.append(f"   {passage.sentence_text or passage.text}")
        lines.append("")
    return "\n".join(lines).rstrip()


def format_memory_note(question: str, passages: list[Passage]) -> str:
    """Export results as a structured, traceable memory note (Markdown).

    Five fields per result -- question, citation, matched terms, score and
    verbatim excerpt -- so a saved note stays compact yet every claim can
    be checked against the original document.
    """
    lines = ["# Memory note", "", f"- **Question:** {question}"]
    if not passages:
        lines.append("- **Result:** No matching passages found.")
        return "\n".join(lines)
    for passage in passages:
        lines += [
            "",
            f"## [{passage.citation}]",
            f"- **Citation:** "
            + (f"{passage.source}, paragraph" if passage.source else "Paragraph")
            + f" {passage.paragraph}, sentence {passage.sentence}",
            f"- **Matched terms:** {', '.join(passage.matched_terms)}",
            f"- **Score:** {passage.score:.4f}",
            f"- **Excerpt:** {passage.sentence_text or passage.text}",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Find the most relevant passages in a document for a question."
    )
    parser.add_argument(
        "files", nargs="*",
        help="Text files to search together (default: stdin). "
        "With several files, citations include the file name.",
    )
    parser.add_argument("-q", "--question", required=True, help="Your question")
    parser.add_argument("-k", "--top", type=int, default=3, help="Passages to return")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    parser.add_argument(
        "--memory-note", action="store_true",
        help="Output a structured Markdown memory note with sentence citations",
    )
    args = parser.parse_args(argv)

    if args.files:
        import os

        documents = []
        for path in args.files:
            with open(path, encoding="utf-8") as handle:
                # A single file keeps the short [P2.S2] citation form;
                # several files are named so results stay traceable.
                name = os.path.basename(path) if len(args.files) > 1 else ""
                documents.append((name, handle.read()))
        passages = find_passages_in_documents(documents, args.question, top_k=args.top)
    else:
        passages = find_passages(sys.stdin.read(), args.question, top_k=args.top)
    if args.memory_note:
        print(format_memory_note(args.question, passages))
    elif args.json:
        rows = [{**p.__dict__, "citation": p.citation} for p in passages]
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        print(format_text(args.question, passages))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
