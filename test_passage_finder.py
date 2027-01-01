"""Tests for Passage Finder. Run with: python3 -m unittest -v"""

import unittest

from passage_finder import find_passages, find_passages_in_documents, format_memory_note, split_paragraphs, split_sentences, tokenize

DOCUMENT = """The city library opens at nine in the morning and closes at eight in the evening on weekdays.

Refunds are available within thirty days of purchase. To request a refund, keep your receipt and contact the support team with your order number.

The hiking trail starts behind the visitor center and climbs two hundred meters to a viewpoint over the lake.

Our support team answers email within one business day. For urgent billing questions, call the phone number on your invoice."""


class TokenizeTests(unittest.TestCase):
    def test_removes_stop_words_and_lowercases(self):
        self.assertEqual(tokenize("What is the Refund Policy?"), ["refund", "policy"])

    def test_empty_text(self):
        self.assertEqual(tokenize(""), [])


class SplitParagraphsTests(unittest.TestCase):
    def test_splits_on_blank_lines(self):
        self.assertEqual(len(split_paragraphs(DOCUMENT)), 4)

    def test_ignores_extra_blank_lines(self):
        self.assertEqual(split_paragraphs("\n\nHello.\n\n\nWorld.\n"), ["Hello.", "World."])


class FindPassagesTests(unittest.TestCase):
    def test_most_relevant_paragraph_ranks_first(self):
        results = find_passages(DOCUMENT, "How do I request a refund?")
        self.assertTrue(results)
        self.assertEqual(results[0].paragraph, 2)
        self.assertIn("refund", results[0].matched_terms)

    def test_scores_are_between_zero_and_one_and_sorted(self):
        results = find_passages(DOCUMENT, "support team contact", top_k=4)
        scores = [r.score for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0 < s <= 1 for s in scores))

    def test_top_k_limits_results(self):
        results = find_passages(DOCUMENT, "support", top_k=1)
        self.assertEqual(len(results), 1)

    def test_no_match_returns_empty(self):
        self.assertEqual(find_passages(DOCUMENT, "quantum entanglement"), [])

    def test_empty_document_returns_empty(self):
        self.assertEqual(find_passages("", "anything"), [])

    def test_empty_question_returns_empty(self):
        self.assertEqual(find_passages(DOCUMENT, "   "), [])

    def test_stop_word_only_question_returns_empty(self):
        self.assertEqual(find_passages(DOCUMENT, "what is the"), [])


class SentenceCitationTests(unittest.TestCase):
    def test_split_sentences(self):
        self.assertEqual(
            split_sentences("First one. Second one! Third?"),
            ["First one.", "Second one!", "Third?"],
        )

    def test_citation_points_to_best_sentence(self):
        results = find_passages(DOCUMENT, "How do I request a refund?")
        self.assertEqual(results[0].citation, "P2.S2")
        self.assertIn("request a refund", results[0].sentence_text)

    def test_memory_note_has_five_traceable_fields(self):
        results = find_passages(DOCUMENT, "How do I request a refund?")
        note = format_memory_note("How do I request a refund?", results)
        for field in ("**Question:**", "[P2.S2]", "**Matched terms:**", "**Score:**", "**Excerpt:**"):
            self.assertIn(field, note)


class MultiDocumentTests(unittest.TestCase):
    DOCS = [
        ("library.txt", "The city library opens at nine. On Sundays it opens at noon."),
        ("refunds.txt", "Refunds are available within thirty days. To request a refund, keep your receipt."),
    ]

    def test_citation_names_the_source_file(self):
        results = find_passages_in_documents(self.DOCS, "How do I request a refund?")
        self.assertEqual(results[0].source, "refunds.txt")
        self.assertEqual(results[0].citation, "refunds.txt:P1.S2")

    def test_paragraph_numbers_restart_per_document(self):
        results = find_passages_in_documents(self.DOCS, "library Sundays noon refund receipt", top_k=2)
        self.assertEqual({r.paragraph for r in results}, {1})
        self.assertEqual({r.source for r in results}, {"library.txt", "refunds.txt"})

    def test_single_unnamed_document_keeps_short_citation(self):
        results = find_passages_in_documents([("", DOCUMENT)], "How do I request a refund?")
        self.assertEqual(results[0].citation, "P2.S2")

    def test_memory_note_citation_includes_source(self):
        results = find_passages_in_documents(self.DOCS, "request a refund")
        self.assertIn("[refunds.txt:P1.S2]", format_memory_note("request a refund", results))


if __name__ == "__main__":
    unittest.main()
