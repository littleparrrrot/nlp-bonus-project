"""Подготовка входа для разметки публичной выборки."""

import argparse
from pathlib import Path

import pandas as pd


def export_documents(source: Path, destination: Path) -> None:
    documents = pd.read_parquet(source, columns=["id", "text"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    documents.to_json(destination, orient="records", lines=True, force_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/input/public.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/public.jsonl"))
    args = parser.parse_args()
    export_documents(args.input, args.output)
