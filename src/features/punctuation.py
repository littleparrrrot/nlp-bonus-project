import re


def punctuation_features(text):
    scale = 1000 / max(len(text), 1)
    return {
        "commas": text.count(",") * scale,
        "periods": text.count(".") * scale,
        "questions": text.count("?") * scale,
        "exclamations": text.count("!") * scale,
        "colons": text.count(":") * scale,
        "semicolons": text.count(";") * scale,
        "hyphens": text.count("-") * scale,
        "em_dashes": text.count("\N{EM DASH}") * scale,
        "parentheses": text.count("(") * scale,
        "repeated_marks": len(re.findall(r"[.!?]{2,}", text)) * scale,
    }
