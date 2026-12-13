import re
from collections import Counter
from math import log1p, log2


def lexical_features(text):
    words = re.findall(r"[^\W\d_]+", text.casefold())
    counts = Counter(words)
    n = max(len(words), 1)
    pairs = list(zip(words, words[1:]))
    frequencies = [count / n for count in counts.values()]

    return {
        "log_word_count": log1p(len(words)),
        "mean_word_length": sum(map(len, words)) / n,
        "long_word_share": sum(len(word) >= 8 for word in words) / n,
        "unique_word_share": len(counts) / n,
        "top_word_share": max(frequencies, default=0),
        "word_entropy": -sum(p * log2(p) for p in frequencies),
        "repeated_bigram_share": (len(pairs) - len(set(pairs))) / max(len(pairs), 1),
        "digit_share": sum(c.isdigit() for c in text) / max(len(text), 1),
        "uppercase_share": sum(c.isupper() for c in text) / max(len(text), 1),
    }
