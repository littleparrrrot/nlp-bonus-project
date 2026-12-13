from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import StratifiedGroupKFold


def document_groups(df):
    hosts = df.url.map(lambda url: (urlsplit(url).hostname or "").removeprefix("www."))
    hosts = hosts.where(hosts.ne(""), df.id)
    first = df.groupby(hosts).id.transform("first")
    links = pd.Index(df.id).get_indexer(first)
    sites = coo_matrix((np.ones(len(df)), (np.arange(len(df)), links)), shape=(len(df), len(df)))

    vectorizer = HashingVectorizer(ngram_range=(3, 3), binary=True, alternate_sign=False,
                                   n_features=2**22, dtype=np.float32)
    vectors = vectorizer.transform(df.text)
    similar = vectors @ vectors.T
    similar.data[similar.data < 0.85] = 0
    similar.eliminate_zeros()
    _, groups = connected_components(sites + similar, directed=False)
    return groups


def split_documents(df):
    groups = document_groups(df)
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=0)
    split = np.full(len(df), "train", dtype=object)
    for i, (_, rows) in enumerate(folds.split(df, df.generator, groups)):
        if i < 6:
            split[rows] = "val" if i < 3 else "test"
    return df.assign(group_id=groups, split=split)


def holdout(df, generator=None):
    if generator is None:
        return tuple(df[df.split == part] for part in ("train", "val", "test"))

    test = df[(df.generator == generator) | ((df.split == "test") & (df.label == 0))]
    available = df[~df.group_id.isin(test.group_id)]
    return available[available.split == "train"], available[available.split == "val"], test
