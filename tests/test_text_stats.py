import io
import json
import math
import os
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import text_stats as ts  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def run(*args, stdin=None):
    buf = io.StringIO()
    old = sys.stdin
    if stdin is not None:
        sys.stdin = io.StringIO(stdin)
    try:
        with redirect_stdout(buf):
            rc = ts.main(list(args))
    finally:
        sys.stdin = old
    return rc, buf.getvalue()


class Tokens(unittest.TestCase):
    def test_words_lowercase_and_keep_contractions(self):
        self.assertEqual(ts.words("Don't STOP the well-known show"), ["don't", "stop", "the", "well-known", "show"])

    def test_curly_apostrophe_normalized(self):
        self.assertEqual(ts.words("it\u2019s"), ["it's"])

    def test_sentences_basic(self):
        self.assertEqual(ts.sentences("One two. Three four! Five six?"), ["One two.", "Three four!", "Five six?"])

    def test_sentences_keep_abbreviations(self):
        s = ts.sentences("Dr. Smith met Mr. Jones at 5 p.m. on Friday. Then they left.")
        self.assertEqual(len(s), 2)

    def test_sentences_initials_and_pronoun_i(self):
        self.assertEqual(len(ts.sentences("J. R. Tolkien wrote it. So did I. We read it.")), 3)

    def test_sentences_blank_line_ends_sentence(self):
        self.assertEqual(ts.sentences("A heading\n\nThe body text here."), ["A heading", "The body text here."])

    def test_sentences_closing_quote(self):
        self.assertEqual(ts.sentences('He said "stop." She did.'), ['He said "stop."', "She did."])

    def test_empty_text(self):
        self.assertEqual(ts.sentences("   \n "), [])
        self.assertEqual(ts.words(""), [])


class Syllables(unittest.TestCase):
    def test_known_words(self):
        for w, n in [("cat", 1), ("table", 2), ("banana", 3), ("readability", 5), ("the", 1), ("make", 1)]:
            self.assertEqual(ts.syllables(w), n, w)

    def test_non_alpha_is_zero(self):
        self.assertEqual(ts.syllables("123"), 0)


class Burstiness(unittest.TestCase):
    def test_uniform_lengths(self):
        b = ts.burstiness([10, 10, 10, 10])
        self.assertEqual(b["std"], 0)
        self.assertEqual(b["cv"], 0)
        self.assertEqual(b["burstiness_index"], -1.0)

    def test_values(self):
        b = ts.burstiness([2, 4, 4, 4, 5, 5, 7, 9])
        self.assertEqual(b["mean"], 5)
        self.assertEqual(b["std"], 2)
        self.assertEqual(b["cv"], 0.4)
        self.assertAlmostEqual(b["burstiness_index"], (2 - 5) / (2 + 5), places=4)
        self.assertEqual(b["median"], 4.5)

    def test_varied_text_is_burstier_than_even_text(self):
        even = "The cat sat on the mat today. " * 6
        varied = "Stop. The old house by the river had stood empty for more than forty long and quiet years. Why? Nobody in the village could say for sure, and nobody asked twice. Rain."
        self.assertGreater(ts.analyze(varied)["sentence_length"]["cv"], ts.analyze(even)["sentence_length"]["cv"])

    def test_short_and_long_share(self):
        b = ts.burstiness([3, 40, 10, 5])
        self.assertEqual(b["short_share"], 0.5)
        self.assertEqual(b["long_share"], 0.25)

    def test_empty(self):
        self.assertEqual(ts.burstiness([])["sentences"], 0)


class Vocabulary(unittest.TestCase):
    def test_ttr(self):
        v = ts.vocabulary(["a", "b", "a", "c"])
        self.assertEqual(v["ttr"], 0.75)
        self.assertEqual(v["root_ttr"], round(3 / 2, 4))
        self.assertEqual(v["hapax_share"], round(2 / 3, 4))

    def test_mattr_short_text_equals_ttr(self):
        toks = ["x", "y", "x"]
        self.assertAlmostEqual(ts.mattr(toks, 50), 2 / 3)

    def test_mattr_sliding_window(self):
        toks = ["a", "b", "a", "b", "c"]
        # windows of 2: ab ba ab bc -> all 2 unique -> 1.0
        self.assertAlmostEqual(ts.mattr(toks, 2), 1.0)
        toks = ["a", "a", "a", "b"]
        # windows of 2: aa aa ab -> 0.5 0.5 1.0
        self.assertAlmostEqual(ts.mattr(toks, 2), 2 / 3)

    def test_mattr_is_stable_for_long_repetitive_text(self):
        text = ("alpha beta gamma delta " * 200).split()
        self.assertAlmostEqual(ts.mattr(text, 50), 4 / 50)


class Density(unittest.TestCase):
    def test_lexical_density(self):
        self.assertEqual(ts.lexical_density(ts.words("The quick fox jumps over the lazy dog")), round(5 / 8, 4))

    def test_numbers_are_not_content(self):
        self.assertEqual(ts.lexical_density(["2024", "report"]), 0.5)

    def test_empty(self):
        self.assertEqual(ts.lexical_density([]), 0.0)


class NGrams(unittest.TestCase):
    def test_repeat_rate(self):
        g = ts.ngram_repetition("a b a b a b".split(), 2)
        self.assertEqual(g["total"], 5)
        self.assertEqual(g["unique"], 2)
        self.assertEqual(g["repeat_rate"], 0.6)
        self.assertEqual(g["top"][0], {"ngram": "a b", "count": 3})

    def test_no_repeats(self):
        g = ts.ngram_repetition("one two three four".split(), 3)
        self.assertEqual(g["repeat_rate"], 0.0)
        self.assertEqual(g["top"], [])

    def test_too_short(self):
        self.assertEqual(ts.ngram_repetition(["one"], 3)["total"], 0)


class Entropy(unittest.TestCase):
    def test_uniform_distribution(self):
        e = ts.entropy(["a", "b", "c", "d"])
        self.assertEqual(e["word_entropy_bits"], 2.0)
        self.assertEqual(e["unigram_self_perplexity"], 4.0)
        self.assertEqual(e["normalized_entropy"], 1.0)

    def test_single_word(self):
        e = ts.entropy(["a", "a", "a"])
        self.assertEqual(e["word_entropy_bits"], 0.0)
        self.assertEqual(e["unigram_self_perplexity"], 1.0)


class Readability(unittest.TestCase):
    def test_formula(self):
        toks = ts.words("The cat sat on the mat.")
        r = ts.readability(toks, 1)
        expected = 206.835 - 1.015 * 6 - 84.6 * (6 / 6)
        self.assertAlmostEqual(r["flesch_reading_ease"], round(expected, 2))
        self.assertEqual(r["band"], "very easy")

    def test_harder_text_scores_lower(self):
        easy = ts.analyze("The dog ran. The cat sat. We had fun.")
        hard = ts.analyze("Institutional responsibilities necessitate comprehensive organizational documentation procedures.")
        self.assertLess(hard["readability"]["flesch_reading_ease"], easy["readability"]["flesch_reading_ease"])
        self.assertGreater(hard["readability"]["flesch_kincaid_grade"], easy["readability"]["flesch_kincaid_grade"])

    def test_bands(self):
        self.assertEqual(ts.flesch_band(95), "very easy")
        self.assertEqual(ts.flesch_band(65), "plain English")
        self.assertEqual(ts.flesch_band(10), "very difficult")


class Cli(unittest.TestCase):
    def test_json_from_text(self):
        rc, out = run("--text", "One sentence here. Another one there.", "--format", "json")
        self.assertEqual(rc, 0)
        d = json.loads(out)
        self.assertEqual(d["source"], "text")
        self.assertEqual(d["sentence_length"]["sentences"], 2)
        self.assertIn("Not an AI detector", d["note"])

    def test_stdin_text_format(self):
        rc, out = run(stdin="Hello there. General Kenobi.")
        self.assertEqual(rc, 0)
        self.assertTrue(out.startswith("stdin"))
        self.assertIn("burstiness", out)

    def test_multiple_files_markdown(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.txt"), os.path.join(d, "b.txt")
            open(a, "w").write("First file. Short.")
            open(b, "w").write("Second file is here.")
            rc, out = run(a, b, "--format", "markdown")
            self.assertEqual(rc, 0)
            self.assertEqual(out.count("| Metric | Value |"), 2)
            rc, out = run(a, b, "--format", "json")
            self.assertEqual(len(json.loads(out)), 2)

    def test_custom_ngrams(self):
        rc, out = run("--text", "a b c a b c", "--ngrams", "1,4", "--format", "json")
        self.assertEqual([g["n"] for g in json.loads(out)["ngram_repetition"]], [1, 4])

    def test_bad_arguments(self):
        with self.assertRaises(SystemExit):
            run("--text", "x", "--ngrams", "0")
        with self.assertRaises(SystemExit):
            run("--text", "x", "--window", "1")

    def test_missing_file(self):
        rc, _ = run("/nonexistent/file.txt")
        self.assertEqual(rc, 2)

    def test_example_files(self):
        for name in sorted(os.listdir(os.path.join(ROOT, "examples"))):
            if name.endswith(".txt"):
                r = ts.analyze(open(os.path.join(ROOT, "examples", name)).read())
                self.assertGreater(r["vocabulary"]["words"], 50, name)


class Style(unittest.TestCase):
    def test_no_long_dashes_and_honest_readme(self):
        for f in ("README.md", "text_stats.py"):
            t = open(os.path.join(ROOT, f), encoding="utf-8").read()
            self.assertIsNone(re.search("[\u2013\u2014]", t), f)
        readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
        self.assertIn("not an AI detector", readme)
        self.assertIn("utm_campaign=text-burstiness-stats", readme)


if __name__ == "__main__":
    unittest.main()
