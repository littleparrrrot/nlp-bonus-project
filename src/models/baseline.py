import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from official.baseline_tfidf import MAX_CHARS


def text_length(text):
    return text.str.len().to_numpy().reshape(-1, 1)


def build_model(name):
    if name == "length":
        return make_pipeline(FunctionTransformer(text_length), StandardScaler(),
                             LogisticRegression(class_weight="balanced"))
    if name == "tfidf":
        return make_pipeline(
            FunctionTransformer(lambda text: text.str[:MAX_CHARS]),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=300000,
                            sublinear_tf=True, min_df=3),
            LogisticRegression(C=4, max_iter=2000, class_weight="balanced"),
        )
    raise ValueError(name)


def fit_predict(name, train, val, test):
    model = build_model(name)
    model.fit(train.text, train.label)
    scores = model.decision_function(val.text)
    candidates = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 197)))
    threshold = max(candidates, key=lambda t: f1_score(val.label, scores >= t))
    scores = model.decision_function(test.text)
    predictions = pd.DataFrame({"id": test.id, "score": scores, "pred": (scores >= threshold).astype(int)})
    return predictions, float(threshold)
