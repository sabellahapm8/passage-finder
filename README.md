# Passage Finder

**Find the answer inside any document — with sentence-level citations you can verify.**

Paste a document, ask a question, and Passage Finder returns the most relevant passages, each cited to the exact sentence (for example `[P2.S2]` = paragraph 2, sentence 2). It runs entirely on your own machine: no uploads, no API keys, no dependencies.

▶ **Live demo:** https://huggingface.co/spaces/sabellahapm8/passage-finder

## What's new in v0.3

- **Search several documents at once.** Pass multiple files to the CLI (`python3 passage_finder.py notes.txt policy.md --question "..."`) or select several `.txt` / `.md` files in the demo. Citations then name the source file, e.g. `[policy.md:P2.S2]`, and paragraph numbers restart in each file. IDF is computed across all documents together, so scores stay comparable between files. A single document keeps the short `[P2.S2]` form.

## What's new in v0.2

- **Sentence-level citations.** Results now pinpoint the best-matching sentence inside each paragraph, shown as `[P<paragraph>.S<sentence>]`, instead of only naming the paragraph.
- **Memory-note export.** `--memory-note` (CLI) or **Download memory note** (demo) saves results as a compact, structured Markdown note with five traceable fields per result: question, citation, matched terms, score, and the verbatim excerpt — so anything you save can be checked against the source later. See [`memory-note-example.md`](memory-note-example.md).
- JSON output now includes the `citation` field.

## Why

Long documents — policies, manuals, reports, terms of service — bury the one paragraph you actually need. Passage Finder ranks every paragraph by how well it matches your question, so you read three cited passages instead of thirty pages.

Unlike a chatbot, it never invents an answer. It shows you the exact source text and where it came from, so every result can be checked.

## Quick start

### In the browser

Open the [live demo](https://huggingface.co/spaces/sabellahapm8/passage-finder), paste your document (or load one or more `.txt` / `.md` files to search together), type a question, and click **Find passages**. A sample document is preloaded so you can try it in one click. You can download the results as a Markdown report or as a structured memory note.

### Command line (Python 3.9+, no dependencies)

```bash
python3 passage_finder.py sample_document.txt --question "How do I request a refund?"
```

Output:

```text
Question: How do I request a refund?

1. [P2.S2] Paragraph 2, sentence 2 (score 0.1836, matched: refund, request)
   To request a refund, keep your receipt and contact the support team with your order number.
```

Save a traceable memory note instead:

```bash
python3 passage_finder.py sample_document.txt --question "How do I request a refund?" --memory-note
```

Options: `--top N` controls how many passages are returned, `--json` outputs machine-readable JSON (including `citation` and `source`), `--memory-note` outputs the structured Markdown note, several files are searched together with file-named citations, and omitting files reads the document from stdin.

## How it works

Passage Finder uses **TF-IDF cosine similarity**, a classic information-retrieval method from the same family that powers search engines:

1. The document is split into paragraphs.
2. Each paragraph and your question become TF-IDF term vectors (common English stop words removed).
3. Paragraphs are ranked by cosine similarity to the question, with matched terms listed for transparency.
4. Inside each ranked paragraph, the sentence matching your question most densely is pinpointed for the `[P.S]` citation (light suffix matching lets "open" match "opens").

The web demo (`index.html`) implements the same algorithm in plain JavaScript and produces identical scores and citations; the Python version is a small CLI around the same logic.

## Honest limitations

- This is keyword-based retrieval, **not a large language model**. It finds passages that share wording with your question; it does not understand synonyms deeply or generate answers. If a document says "reimbursement" and you ask about "refunds", add both words to your question.
- Tokenization is tuned for English text.
- Paragraphs are the unit of retrieval; the sentence citation pinpoints the best-matching sentence, but ranking is still paragraph-level.

## Tests

```bash
python3 -m unittest -v
```

The 18 tests cover ranking correctness, sentence citations, multi-document search with source-named citations, memory-note export, score ordering, top-k limits, and empty/no-match edge cases.

## License

MIT — see [`LICENSE`](LICENSE).
