# text-burstiness-perplexity-stats

A small command line tool that measures the style of a text: how much sentence length varies (burstiness), how varied the vocabulary is, how dense it is with content words, how often phrases repeat, the entropy of its word distribution and how easy it is to read.

It is meant for editors, content teams and writers who want numbers to talk about a draft: "every sentence here is 11 words long", "this page repeats the same three phrases", "the grade level jumped after the rewrite".

**This is not an AI detector.** The tool reports descriptive statistics. It does not classify a text, does not estimate who or what wrote it, and its output should not be used as evidence of authorship. Human writing can be uniform and machine writing can be varied.

Python 3.10+, standard library only, one file, no network access.

## Install

```
pip install git+https://github.com/blureshot/text-burstiness-perplexity-stats@v1.0.0
```

or just download `text_stats.py` and run it with `python3`.

## Use

```
text-stats draft.txt
text-stats a.txt b.txt --format markdown > report.md
cat page.txt | text-stats --format json
text-stats --text "Short one. Then a much longer sentence follows it here." --ngrams 2,3,4
```

Output for `examples/`:

```
examples/uniform.txt
  sentences 10, words 107
  sentence length mean 10.70, std 1.19, CV 0.111, burstiness -0.800
  TTR 0.710, MATTR 0.777, lexical density 0.570
  2-gram repeat 0.038  3-gram repeat 0.000
  word entropy 5.923 bits, unigram self-perplexity 60.7
  Flesch 66.3 (plain English), grade 6.7

examples/varied.txt
  sentences 9, words 118
  sentence length mean 13.11, std 11.66, CV 0.889, burstiness -0.059
  TTR 0.754, MATTR 0.824, lexical density 0.449
  2-gram repeat 0.026  3-gram repeat 0.000
  word entropy 6.136 bits, unigram self-perplexity 70.3
  Flesch 79.5 (fairly easy), grade 5.4
```

Options: `--format text|json|markdown`, `--window N` (MATTR window, default 50), `--ngrams 2,3` (n-gram sizes), `--text STRING`. With no files it reads stdin.

## Metrics

| Metric | How it is computed |
|---|---|
| Sentence length mean, median, std | Words per sentence. Sentences end on `.`, `!`, `?` or a blank line; common abbreviations (Dr., Mr., e.g., p.m.) and initials do not end a sentence. Std is the population standard deviation |
| CV | std / mean of sentence length |
| Burstiness index | (std - mean) / (std + mean), from -1 (every sentence the same length) toward 1 (very uneven). The Goh and Barabasi burstiness parameter applied to sentence lengths |
| Short / long share | Share of sentences with 8 words or fewer / 30 words or more |
| TTR | unique words / words. Falls as texts get longer, so compare texts of similar length |
| Root TTR | unique words / sqrt(words) (Guiraud's index) |
| MATTR | Moving-average TTR over a sliding window of 50 words. Less sensitive to length than TTR |
| Hapax share | Share of distinct words that appear exactly once |
| Lexical density | Share of words that are not function words (articles, pronouns, prepositions, conjunctions, auxiliaries). The list is in `FUNCTION_WORDS` |
| n-gram repeat rate | 1 - unique n-grams / all n-grams. 0 means no word sequence of that length appears twice. The most repeated phrases are listed |
| Word entropy | Shannon entropy of the text's own word frequencies, in bits |
| Unigram self-perplexity | 2 ^ word entropy. It is computed from the text's own word counts, so it is a measure of vocabulary spread. It is **not** the perplexity of a language model and says nothing about how predictable the text is to one |
| Flesch reading ease | 206.835 - 1.015 × words per sentence - 84.6 × syllables per word |
| Flesch-Kincaid grade | 0.39 × words per sentence + 11.8 × syllables per word - 15.59 |

Syllables are counted with a vowel-group heuristic, so readability scores can differ slightly from other tools. Tokenization and the function word list are built for English.

## Use from Python

```python
import text_stats
r = text_stats.analyze(open("draft.txt").read())
print(r["sentence_length"]["cv"], r["vocabulary"]["mattr"], r["readability"]["flesch_reading_ease"])
```

## Tests

```
python -m unittest discover -s tests -v
```

## Related

If you need an AI probability score for a text, with sentence highlights and these kinds of statistics side by side, [aintAI](https://aintai.io/?utm_source=github&utm_campaign=text-burstiness-stats) is an AI text detector with free daily checks. Like any detector, its score is a probability, not proof.

## License

MIT
