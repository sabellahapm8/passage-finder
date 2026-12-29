# Passage Finder

**Find the answer inside any document — with citations you can verify.**

Paste a document, ask a question, and Passage Finder returns the most relevant paragraphs, each cited by paragraph number. It runs entirely on your own machine: no uploads, no API keys, no dependencies.

▶ **Live demo:** https://huggingface.co/spaces/sabellahapm8/passage-finder

## Why

Long documents — policies, manuals, reports, terms of service — bury the one paragraph you actually need. Passage Finder ranks every paragraph by how well it matches your question, so you read three cited passages instead of thirty pages.

Unlike a chatbot, it never invents an answer. It shows you the exact source text and where it came from, so every result can be checked.

## Quick start

### In the browser

Open the [live demo](https://huggingface.co/spaces/sabellahapm8/passage-finder), paste your document (or load a `.txt` / `.md` file), type a question, and click **Find passages**. A sample document is preloaded so you can try it in one click. You can download the results as a Markdown report.

### Command line (Python 3.9+, no dependencies)

```bash
python3 passage_finder.py sample_document.txt --question "How do I request a refund?"
```

Output:

```text
Question: How do I request a refund?

1. Paragraph 2 (score 0.1836, matched: refund, request)
   Refunds are available within thirty days of purchase. To request a refund, keep your receipt and contact the support team with your order number. Approved refunds are paid back to the original payment method within five business days.
```

Options: `--top N` controls how many passages are returned, `--json` outputs machine-readable JSON, and omitting the file reads the document from stdin.

## How it works

Passage Finder uses **TF-IDF cosine similarity**, a classic information-retrieval method from the same family that powers search engines:

1. The document is split into paragraphs.
2. Each paragraph and your question become TF-IDF term vectors (common English stop words removed).
3. Paragraphs are ranked by cosine similarity to the question, with matched terms listed for transparency.

The web demo (`index.html`) implements the same algorithm in plain JavaScript; the Python version is a small CLI around the same logic.

## Honest limitations

- This is keyword-based retrieval, **not a large language model**. It finds passages that share wording with your question; it does not understand synonyms deeply or generate answers. If a document says "reimbursement" and you ask about "refunds", add both words to your question.
- Tokenization is tuned for English text.
- Paragraphs are the unit of retrieval, so very long paragraphs return more text than you may need.

## Tests

```bash
python3 -m unittest -v
```

The test suite covers ranking correctness, score ordering, top-k limits, and empty/no-match edge cases.

## Privacy

Everything runs locally — in your browser for the demo, on your machine for the CLI. Your documents are never sent anywhere.

## License

MIT — see [LICENSE](LICENSE).
