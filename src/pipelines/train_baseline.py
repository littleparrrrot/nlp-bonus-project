import json
from pathlib import Path
from time import perf_counter

import pandas as pd
from threadpoolctl import threadpool_limits

from official.evaluate import evaluate
from src.data.split import holdout, split_documents
from src.models.baseline import fit_predict


def run():
    df = split_documents(pd.read_parquet("data/input/public.parquet"))
    output = Path("data/output/baselines")
    output.mkdir(parents=True, exist_ok=True)
    df[["id", "group_id", "split"]].to_csv(output / "split.csv", index=False)
    print(pd.crosstab(df.split, df.label), flush=True)
    generators = sorted(df.loc[df.label == 1, "generator"].unique())
    results = []
    for generator in [None, *generators]:
        train, val, test = holdout(df, generator)
        for name in ("length", "tfidf"):
            start = perf_counter()
            preds, threshold = fit_predict(name, train, val, test)
            seconds = perf_counter() - start
            metrics = evaluate(test, preds, n_boot=0 if generator else 1000)
            results.append(dict(model=name, excluded=generator, threshold=threshold,
                                seconds=seconds, **metrics))
            if generator is None:
                preds.to_csv(output / f"{name}.csv", index=False)
            print(generator or "test", name, round(metrics["pr_auc"], 4), round(seconds, 1), flush=True)
    (output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
