#!/usr/bin/env python3
"""Transparent style statistics for a piece of English text.

Sentence-length burstiness, vocabulary variety, lexical density, n-gram
repetition, word entropy and Flesch readability. Standard library only.

These are descriptive numbers about writing style. They are not a detector
and they do not say who or what wrote a text.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter

__version__ = "1.0.0"

# Function words (articles, pronouns, prepositions, conjunctions, auxiliaries,
# common adverbs). Words outside this list count as content words.
FUNCTION_WORDS = frozenset("""
a about above across after again against all almost along also although always am among an and another any anybody
anyone anything are around as at be became because been before behind being below beside besides between beyond both
but by can cannot could did do does doing done down during each either else enough even ever every everybody everyone
everything few for from had has have having he her here hers herself him himself his how however i if in inside into
is it its itself just least less many may me might mine more most much must my myself near neither never no nobody
none nor not nothing now of off often on once one only onto or other others otherwise our ours ourselves out outside
over own per perhaps quite rather same shall she should since so some somebody someone something sometimes still such
than that the their theirs them themselves then there these they this those though through throughout thus till to
too toward towards under unless until up upon us very via was we were what whatever when whenever where whereas
wherever whether which while who whoever whom whose why will with within without would yet you your yours yourself
yourselves isn't aren't wasn't weren't don't doesn't didn't won't wouldn't can't couldn't shouldn't i'm you're he's
she's it's we're they're i've you've we've they've i'd you'd he'd she'd we'd they'd i'll you'll he'll she'll we'll
they'll that's there's here's what's let's
""".split())

ABBREVIATIONS = frozenset("""
mr mrs ms dr prof sr jr st vs etc e.g i.e inc ltd co corp no fig approx dept est jan feb mar apr jun jul aug sep sept
oct nov dec u.s u.k a.m p.m
""".split())

WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\u2019][A-Za-z]+)*(?:-[A-Za-z0-9]+)*")
SENT_END_RE = re.compile(r"([.!?]+)([\"')\]\u201d\u2019]*)(\s+|$)")


def words(text: str) -> list[str]:
    """Lowercased word tokens. Hyphenated words and contractions stay whole."""
    return [w.lower().replace("\u2019", "'") for w in WORD_RE.findall(text)]


def sentences(text: str) -> list[str]:
    """Split text into sentences on . ! ? and blank lines, keeping common abbreviations."""
    out: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = " ".join(block.split())
        if not block:
            continue
        start = 0
        for m in SENT_END_RE.finditer(block):
            end = m.end(2)
            candidate = block[start:end]
            if m.group(1) == ".":
                last = candidate[:-1].rstrip("\"')]").split()
                tail = last[-1].lower().rstrip(".") if last else ""
                nxt = block[m.end():m.end() + 1]
                if tail in ABBREVIATIONS or (re.fullmatch(r"[a-z]", tail) and tail not in ("i", "a")):
                    continue
                if nxt and nxt.islower():
                    continue
            if words(candidate):
                out.append(candidate.strip())
            start = m.end()
        rest = block[start:].strip()
        if words(rest):
            out.append(rest)
    return out


def syllables(word: str) -> int:
    """Heuristic English syllable count (vowel groups with common corrections)."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|[^laeiouy]ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    k = len(s) // 2
    return float(s[k]) if len(s) % 2 else (s[k - 1] + s[k]) / 2


def burstiness(lengths: list[int]) -> dict:
    """Sentence length spread. B = (std - mean) / (std + mean), from -1 (even) to 1 (bursty)."""
    m, s = _mean(lengths), _std(lengths)
    return {
        "sentences": len(lengths),
        "mean": round(m, 3),
        "median": round(_median(lengths), 3),
        "std": round(s, 3),
        "cv": round(s / m, 4) if m else 0.0,
        "burstiness_index": round((s - m) / (s + m), 4) if (s + m) else 0.0,
        "min": min(lengths) if lengths else 0,
        "max": max(lengths) if lengths else 0,
        "short_share": round(sum(1 for x in lengths if x <= 8) / len(lengths), 4) if lengths else 0.0,
        "long_share": round(sum(1 for x in lengths if x >= 30) / len(lengths), 4) if lengths else 0.0,
    }


def mattr(tokens: list[str], window: int = 50) -> float:
    """Moving-average type-token ratio. Equals plain TTR when the text is shorter than the window."""
    if not tokens:
        return 0.0
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    counts = Counter(tokens[:window])
    total = len(counts) / window
    n = 1
    for i in range(window, len(tokens)):
        out_w, in_w = tokens[i - window], tokens[i]
        counts[out_w] -= 1
        if counts[out_w] == 0:
            del counts[out_w]
        counts[in_w] += 1
        total += len(counts) / window
        n += 1
    return total / n


def vocabulary(tokens: list[str], window: int = 50) -> dict:
    n = len(tokens)
    counts = Counter(tokens)
    v = len(counts)
    hapax = sum(1 for c in counts.values() if c == 1)
    return {
        "words": n,
        "unique_words": v,
        "ttr": round(v / n, 4) if n else 0.0,
        "root_ttr": round(v / math.sqrt(n), 4) if n else 0.0,
        "mattr": round(mattr(tokens, window), 4),
        "mattr_window": window,
        "hapax_share": round(hapax / v, 4) if v else 0.0,
    }


def lexical_density(tokens: list[str]) -> float:
    """Share of content words (anything not in FUNCTION_WORDS and not a pure number)."""
    if not tokens:
        return 0.0
    content = sum(1 for t in tokens if t not in FUNCTION_WORDS and not t.isdigit())
    return round(content / len(tokens), 4)


def ngram_repetition(tokens: list[str], n: int) -> dict:
    """Share of n-gram occurrences that repeat an n-gram already seen in the text."""
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    if not grams:
        return {"n": n, "total": 0, "unique": 0, "repeat_rate": 0.0, "top": []}
    c = Counter(grams)
    top = [{"ngram": " ".join(g), "count": k} for g, k in c.most_common(5) if k > 1]
    return {
        "n": n,
        "total": len(grams),
        "unique": len(c),
        "repeat_rate": round(1 - len(c) / len(grams), 4),
        "top": top,
    }


def entropy(tokens: list[str]) -> dict:
    """Shannon entropy of the word distribution and the matching unigram self-perplexity (2 ** H).

    This is computed from the text's own word frequencies. It is not the
    perplexity of a language model.
    """
    if not tokens:
        return {"word_entropy_bits": 0.0, "unigram_self_perplexity": 0.0, "normalized_entropy": 0.0}
    n = len(tokens)
    c = Counter(tokens)
    h = -sum(k / n * math.log2(k / n) for k in c.values())
    hmax = math.log2(len(c)) if len(c) > 1 else 0.0
    return {
        "word_entropy_bits": round(h, 4),
        "unigram_self_perplexity": round(2 ** h, 3),
        "normalized_entropy": round(h / hmax, 4) if hmax else 0.0,
    }


def readability(tokens: list[str], n_sentences: int) -> dict:
    n = len(tokens)
    if not n or not n_sentences:
        return {"syllables": 0, "flesch_reading_ease": 0.0, "flesch_kincaid_grade": 0.0, "band": "n/a"}
    syl = sum(syllables(t) for t in tokens)
    wps = n / n_sentences
    spw = syl / n
    fre = 206.835 - 1.015 * wps - 84.6 * spw
    fk = 0.39 * wps + 11.8 * spw - 15.59
    return {
        "syllables": syl,
        "flesch_reading_ease": round(fre, 2),
        "flesch_kincaid_grade": round(fk, 2),
        "band": flesch_band(fre),
    }


def flesch_band(score: float) -> str:
    for limit, name in ((90, "very easy"), (80, "easy"), (70, "fairly easy"), (60, "plain English"),
                        (50, "fairly difficult"), (30, "difficult")):
        if score >= limit:
            return name
    return "very difficult"


def analyze(text: str, window: int = 50, ngrams=(2, 3)) -> dict:
    sents = sentences(text)
    lengths = [len(words(s)) for s in sents]
    tokens = words(text)
    return {
        "characters": len(text),
        "sentence_length": burstiness(lengths),
        "vocabulary": vocabulary(tokens, window),
        "lexical_density": lexical_density(tokens),
        "ngram_repetition": [ngram_repetition(tokens, n) for n in ngrams],
        "entropy": entropy(tokens),
        "readability": readability(tokens, len(sents)),
        "note": "Descriptive style statistics. Not an AI detector and not evidence of authorship.",
    }


def to_markdown(name: str, r: dict) -> str:
    sl, v, e, rd = r["sentence_length"], r["vocabulary"], r["entropy"], r["readability"]
    rows = [
        ("Sentences", sl["sentences"]),
        ("Words", v["words"]),
        ("Sentence length mean / median", "%s / %s" % (sl["mean"], sl["median"])),
        ("Sentence length std", sl["std"]),
        ("Sentence length CV", sl["cv"]),
        ("Burstiness index (-1 even, 1 bursty)", sl["burstiness_index"]),
        ("Shortest / longest sentence", "%s / %s" % (sl["min"], sl["max"])),
        ("Type-token ratio (TTR)", v["ttr"]),
        ("Root TTR", v["root_ttr"]),
        ("MATTR (window %d)" % v["mattr_window"], v["mattr"]),
        ("Lexical density", r["lexical_density"]),
    ]
    for g in r["ngram_repetition"]:
        rows.append(("%d-gram repeat rate" % g["n"], g["repeat_rate"]))
    rows += [
        ("Word entropy, bits", e["word_entropy_bits"]),
        ("Unigram self-perplexity", e["unigram_self_perplexity"]),
        ("Flesch reading ease", "%s (%s)" % (rd["flesch_reading_ease"], rd["band"])),
        ("Flesch-Kincaid grade", rd["flesch_kincaid_grade"]),
    ]
    out = ["## %s" % name, "", "| Metric | Value |", "|---|---:|"]
    out += ["| %s | %s |" % (k, val) for k, val in rows]
    top = [x for g in r["ngram_repetition"] for x in g["top"]]
    if top:
        out += ["", "Most repeated phrases: " + ", ".join("`%s` x%d" % (x["ngram"], x["count"]) for x in top[:6])]
    out += ["", "_%s_" % r["note"], ""]
    return "\n".join(out)


def to_text(name: str, r: dict) -> str:
    sl, v, e, rd = r["sentence_length"], r["vocabulary"], r["entropy"], r["readability"]
    reps = "  ".join("%d-gram repeat %.3f" % (g["n"], g["repeat_rate"]) for g in r["ngram_repetition"])
    return "\n".join([
        name,
        "  sentences %d, words %d" % (sl["sentences"], v["words"]),
        "  sentence length mean %.2f, std %.2f, CV %.3f, burstiness %.3f" % (sl["mean"], sl["std"], sl["cv"], sl["burstiness_index"]),
        "  TTR %.3f, MATTR %.3f, lexical density %.3f" % (v["ttr"], v["mattr"], r["lexical_density"]),
        "  " + reps,
        "  word entropy %.3f bits, unigram self-perplexity %.1f" % (e["word_entropy_bits"], e["unigram_self_perplexity"]),
        "  Flesch %.1f (%s), grade %.1f" % (rd["flesch_reading_ease"], rd["band"], rd["flesch_kincaid_grade"]),
        "",
    ])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="text-stats", description="Transparent style statistics for English text. Not an AI detector.")
    p.add_argument("files", nargs="*", help="Text files to analyze. Use - or nothing to read stdin.")
    p.add_argument("--text", help="Analyze this string instead of files.")
    p.add_argument("--format", choices=["text", "json", "markdown"], default="text")
    p.add_argument("--window", type=int, default=50, help="MATTR window in words (default 50).")
    p.add_argument("--ngrams", default="2,3", help="Comma-separated n-gram sizes (default 2,3).")
    p.add_argument("--version", action="version", version="%(prog)s " + __version__)
    a = p.parse_args(argv)
    try:
        ngrams = tuple(int(x) for x in a.ngrams.split(",") if x.strip())
        if not ngrams or min(ngrams) < 1:
            raise ValueError
    except ValueError:
        p.error("--ngrams must be positive integers, for example 2,3")
    if a.window < 2:
        p.error("--window must be at least 2")

    inputs = []
    if a.text is not None:
        inputs.append(("text", a.text))
    for f in a.files or ([] if a.text is not None else ["-"]):
        if f == "-":
            inputs.append(("stdin", sys.stdin.read()))
        else:
            try:
                with open(f, encoding="utf-8", errors="replace") as fh:
                    inputs.append((f, fh.read()))
            except OSError as exc:
                print("text-stats: %s" % exc, file=sys.stderr)
                return 2

    results = [(name, analyze(t, a.window, ngrams)) for name, t in inputs]
    if a.format == "json":
        payload = [dict(source=n, **r) for n, r in results]
        print(json.dumps(payload[0] if len(payload) == 1 else payload, indent=2))
    elif a.format == "markdown":
        print("\n".join(to_markdown(n, r) for n, r in results))
    else:
        print("\n".join(to_text(n, r) for n, r in results), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
