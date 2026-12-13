import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

from official.baseline_tfidf import MAX_CHARS
from src.models.baseline import build_model


def fit_detector(data):
    chars = build_model("tfidf")[-2]
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100000, sublinear_tf=True)
    classifier = LinearSVC(class_weight="balanced", dual=True, random_state=0, max_iter=5000)
    model = make_pipeline(make_union(chars, words), classifier)
    return model.fit(data.text.str[:MAX_CHARS], data.label)


def scores(model, texts):
    return model.decision_function([text[:MAX_CHARS] for text in texts])


def choose_threshold(model, val):
    precision, recall, thresholds = precision_recall_curve(val.label, scores(model, val.text))
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[f1[:-1].argmax()])
