import gzip
import re
import zlib
from time import sleep
from urllib.error import HTTPError, URLError
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy.stats import beta

from src.data.split import holdout, split_documents
from src.models.detector import choose_threshold, fit_detector, scores


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/processed/crawl"
BASE = "https://data.commoncrawl.org/"
CRAWLS = ["2020-24", "2021-25", "2022-27", "2023-23", "2024-26", "2025-26", "2026-25"]
OFFSETS = {0: 12_000_000, 7: 35_000_000, 17: 58_000_000}
SIZE = 4_000_000


def fetch(request):
    for attempt in range(5):
        try:
            return urlopen(request, timeout=60)
        except (URLError, TimeoutError) as error:
            if attempt == 4 or isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504):
                raise
            print("Retry", error, flush=True)
            sleep(3 * (attempt + 1))


def records(data):
    pos = 0
    while (start := data.find(b"\x1f\x8b\x08", pos)) >= 0:
        pos = start + 3
        decoder = zlib.decompressobj(31)
        try:
            block = decoder.decompress(memoryview(data)[start:start + 65536], 8_000_000)
            end = min(start + 65536, len(data))
            while not decoder.eof and end < len(data) and len(block) < 8_000_000:
                block += decoder.decompress(data[end:end + 65536], 8_000_000 - len(block))
                end = min(end + 65536, len(data))
        except zlib.error:
            continue
        if not decoder.eof:
            continue
        pos = end - len(decoder.unused_data)
        header, _, body = block.partition(b"\r\n\r\n")
        meta = dict(line.split(": ", 1) for line in header.decode("utf-8", "replace").splitlines()
                    if ": " in line)
        if meta.get("WARC-Type") == "conversion":
            yield meta, body.decode("utf-8", "replace").strip()


def sample(path, offset, year):
    request = Request(BASE + path, headers={"Range": f"bytes={offset}-{offset + SIZE - 1}"})
    with fetch(request) as response:
        if response.status != 206:
            raise ValueError(f"Expected byte range for {path}")
        data = response.read(SIZE)
    for meta, text in records(data):
        language = meta.get("WARC-Identified-Content-Language", "").split(",")[0].strip()
        lang = {"rus": "ru", "eng": "en"}.get(language)
        if not lang or len(text) < 200 or not meta["WARC-Date"].startswith(str(year)):
            continue
        url = meta["WARC-Target-URI"]
        domain = (urlsplit(url).hostname or "").removeprefix("www.")
        if not domain:
            continue
        digest = sha256(re.sub(r"\s+", " ", text.casefold()).encode()).hexdigest()
        yield dict(year=year, lang=lang, domain=domain, url=url, digest=digest,
                   text=text[:10000], archive=path, offset=offset, record=meta["WARC-Record-ID"])


def collect(crawl):
    year = int(crawl[:4])
    target = CACHE / f"{crawl}.parquet"
    if not target.exists():
        with fetch(f"{BASE}crawl-data/CC-MAIN-{crawl}/wet.paths.gz") as response:
            paths = gzip.GzipFile(fileobj=response)
            selected = {i: paths.readline().decode().strip() for i in range(max(OFFSETS) + 1)}
        rows = []
        for i, offset in OFFSETS.items():
            rows.extend(sample(selected[i], offset, year))
        if not rows:
            raise ValueError(f"No usable records in {crawl}")
        pd.DataFrame(rows).drop_duplicates("url").drop_duplicates("digest").to_parquet(target, index=False)
    frame = pd.read_parquet(target)
    print(crawl, frame.lang.value_counts().to_dict(), flush=True)
    return frame


def corpus():
    CACHE.mkdir(parents=True, exist_ok=True)
    return pd.concat([collect(c) for c in CRAWLS], ignore_index=True)


def classify(pages):
    data = split_documents(pd.read_parquet(ROOT / "data/input/public.parquet"))
    train, val, test = holdout(data)
    model = fit_detector(train)
    threshold = choose_threshold(model, val)
    calibration = test.assign(pred=scores(model, test.text) >= threshold)
    values = np.concatenate([scores(model, pages.text.iloc[i:i + 256]) for i in range(0, len(pages), 256)])
    return pages.assign(pred=values >= threshold), calibration, threshold


def bounds(values):
    n, k = len(values), int(values.sum())
    tail = 0.05 / 6
    low = beta.ppf(tail, k, n - k + 1) if k else 0
    high = beta.ppf(1 - tail, k + 1, n - k) if k < n else 1
    return values.mean(), low, high


def shares(pages, calibration):
    rows = []
    for lang, group in pages.groupby("lang"):
        subset = calibration[calibration.lang == lang]
        fp, fp_low, fp_high = bounds(subset.loc[subset.label == 0, "pred"])
        tp, tp_low, tp_high = bounds(subset.loc[subset.label == 1, "pred"])
        if tp <= fp:
            raise ValueError(f"No separation for {lang}")
        top = group.domain.value_counts().head(10).index
        selected = pd.concat([group.assign(domain="ALL"), group[group.domain.isin(top)]])
        for (year, domain), part in selected.groupby(["year", "domain"]):
            q, q_low, q_high = bounds(part.pred)
            estimate = np.clip((q - fp) / (tp - fp), 0, 1)
            if tp_low > fp_high:
                low = np.clip((q_low - fp_high) / (tp_high - fp_high), 0, 1)
                high = np.clip((q_high - fp_low) / (tp_low - fp_low), 0, 1)
            else:
                low, high = 0, 1
            rows.append(dict(year=year, lang=lang, domain=domain, n_docs=len(part),
                             raw_share=q, corrected_share=estimate, ci_low=low, ci_high=high))
    return pd.DataFrame(rows).sort_values(["year", "lang", "domain"]).reset_index(drop=True)


if __name__ == "__main__":
    pages, calibration, threshold = classify(corpus())
    result = shares(pages, calibration)
    result.to_csv(ROOT / "cc_share.csv", index=False)
    print(result[result.domain == "ALL"].to_string(index=False))
