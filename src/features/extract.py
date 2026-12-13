import pandas as pd

from .lexical import lexical_features
from .punctuation import punctuation_features
from .structural import structural_features


def extract_features(texts: pd.Series) -> pd.DataFrame:
    groups = {
        "lexical": lexical_features,
        "punctuation": punctuation_features,
        "structural": structural_features,
    }
    frames = []
    for group, extract in groups.items():
        frame = pd.DataFrame(texts.map(extract).tolist(), index=texts.index)
        frames.append(frame.add_prefix(f"{group}_"))
    return pd.concat(frames, axis=1)
