import argparse
import csv
import json
from itertools import batched
from pathlib import Path

import joblib

from src.models.detector import scores


def predict(source, destination, weights):
    detector = joblib.load(weights)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8-sig") as src, destination.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["id", "score", "pred"])
        documents = (json.loads(line) for line in src if line.strip())
        for batch in batched(documents, 128):
            values = scores(detector["model"], (doc["text"] for doc in batch))
            for doc, score in zip(batch, values, strict=True):
                writer.writerow([str(doc["id"]), score, int(score >= detector["threshold"])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path(__file__).parent / "models/detector.joblib")
    args = parser.parse_args()
    predict(args.input, args.output, args.model)
