from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd

from src.data.split import holdout, split_documents
from src.models.detector import choose_threshold, fit_detector


def main():
    start = perf_counter()
    data = split_documents(pd.read_parquet("data/input/public.parquet"))
    train, val, _ = holdout(data)
    threshold = choose_threshold(fit_detector(train), val)
    model = fit_detector(data)
    path = Path("models/detector.joblib")
    path.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold}, path)
    print(f"{path} threshold={threshold:.8f} seconds={perf_counter() - start:.1f}")


if __name__ == "__main__":
    main()
