import re
from math import log1p
from statistics import mean, pstdev


def structural_features(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    lengths = [len(s.split()) for s in sentences if s.strip()] or [0]
    n = max(len(lines), 1)
    scale = 1000 / max(len(text), 1)

    return {
        "log_char_count": log1p(len(text)),
        "mean_sentence_words": mean(lengths),
        "std_sentence_words": pstdev(lengths),
        "mean_line_length": sum(map(len, lines)) / n,
        "repeated_line_share": (len(lines) - len(set(lines))) / n,
        "heading_share": sum(bool(re.match(r"#{1,6}\s", line)) for line in lines) / n,
        "list_share": sum(bool(re.match(r"(?:[-*+]|\d+[.)])\s", line)) for line in lines) / n,
        "blank_lines": len(re.findall(r"\n[ \t]*\n", text)) * scale,
        "bold_markers": text.count("**") * scale,
        "pipes": text.count("|") * scale,
        "links": len(re.findall(r"https?://", text, re.I)) * scale,
    }
