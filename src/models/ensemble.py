import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.sparse import hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from official.baseline_tfidf import MAX_CHARS
from official.evaluate import evaluate
from src.models.baseline import build_model


def blend(logreg, boosting, weight):
    return (1 - weight) * logreg + weight * boosting


def model_scores(train, documents, features, methods):
    y = train.label
    scores = pd.DataFrame(index=documents.index)
    baseline = build_model("tfidf")
    vectorizer = baseline[:-1]
    chars = vectorizer.fit_transform(train.text)
    new_chars = vectorizer.transform(documents.text)
    classifier = baseline[-1].fit(chars, y)
    scores["logreg"] = classifier.predict_proba(new_chars)[:, 1]

    if "svm" in methods:
        svm = LinearSVC(class_weight="balanced", dual=True, random_state=0, max_iter=5000)
        scores["svm"] = svm.fit(chars, y).decision_function(new_chars)

    x = features.loc[train.index]
    new_x = features.loc[documents.index]
    if "words" in methods:
        words = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100000, sublinear_tf=True)
        word_train = words.fit_transform(train.text.str[:MAX_CHARS])
        word_new = words.transform(documents.text.str[:MAX_CHARS])
        model = LogisticRegression(alpha=0.25, class_weight="balanced", max_iter=2000)
        model.fit(hstack([chars, word_train]), y)
        scores["words"] = model.predict_proba(hstack([new_chars, word_new]))[:, 1]

    if "combined" in methods:
        scaler = StandardScaler().fit(x)
        scaled = scaler.transform(x) / np.sqrt(x.shape[1])
        new_scaled = scaler.transform(new_x) / np.sqrt(x.shape[1])
        model = LogisticRegression(alpha=0.25, class_weight="balanced", max_iter=2000)
        model.fit(hstack([chars, scaled]), y)
        scores["combined"] = model.predict_proba(hstack([new_chars, new_scaled]))[:, 1]

    if "hist" in methods:
        hist = HistGradientBoostingClassifier(max_leaf_nodes=15, max_iter=120, learning_rate=0.08,
                                              l2_regularization=1, early_stopping=False, random_state=0)
        scores["hist"] = hist.fit(x, y).predict_proba(new_x)[:, 1]

    if "catboost" in methods:
        cat = CatBoostClassifier(iterations=400, depth=6, learning_rate=0.06, random_seed=0,
                                 thread_count=2, verbose=False, allow_writing_files=False)
        scores["catboost"] = cat.fit(x, y).predict_proba(new_x)[:, 1]
    return scores


def compare(train, val, test, features, methods):
    with threadpool_limits(limits=2):
        scores = model_scores(train, pd.concat([val, test]), features, methods)
    grid = pd.DataFrame(index=pd.Index(np.arange(11) / 10, name="weight"))
    weights = {}
    for name in ("hist", "catboost"):
        if name not in methods:
            continue
        grid[name] = [
            average_precision_score(val.label, blend(scores.loc[val.index, "logreg"],
                                                     scores.loc[val.index, name], w))
            for w in grid.index
        ]
        key = f"logreg + {name}"
        weights[key] = grid[name].idxmax()
        scores[key] = blend(scores.logreg, scores[name], weights[key])

    rows = []
    for name, score in scores.items():
        precision, recall, thresholds = precision_recall_curve(val.label, score.loc[val.index])
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        threshold = thresholds[f1[:-1].argmax()]
        for split, frame in (("val", val), ("test", test)):
            values = score.loc[frame.index]
            preds = pd.DataFrame({"id": frame.id, "score": values, "pred": (values >= threshold).astype(int)})
            metrics = evaluate(frame, preds, n_boot=0)
            rows.append(dict(model=name, split=split, weight=weights.get(name),
                             threshold=threshold, **metrics))
    return pd.DataFrame(rows), grid
