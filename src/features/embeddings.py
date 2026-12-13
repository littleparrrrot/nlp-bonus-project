from hashlib import sha256
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
WEIGHTS = "onnx/model_quint8_avx2.onnx"
ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models/minilm"


def download_model():
    from huggingface_hub import hf_hub_download

    for filename in ("tokenizer.json", WEIGHTS):
        hf_hub_download(MODEL, filename, revision=REVISION, local_dir=MODEL_DIR)


def encode(texts, max_tokens=128, windows=False):
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    if windows:
        tokenizer.no_truncation()
    else:
        tokenizer.enable_truncation(max_length=max_tokens)
    tokenizer.no_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(MODEL_DIR / WEIGHTS), options, providers=["CPUExecutionProvider"])
    def hidden_states(token_ids):
        ids = np.asarray([token_ids], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
        return session.run(["last_hidden_state"], inputs)[0][0]

    vectors = np.empty((len(texts), 1152 if windows else 384), dtype=np.float32)
    for i, text in enumerate(texts):
        if not windows:
            vectors[i] = hidden_states(tokenizer.encode(text[:10000]).ids).mean(axis=0)
            continue
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        width = max_tokens - 2
        starts = np.linspace(0, max(0, len(ids) - width), min(3, max(1, (len(ids) + width - 1) // width)), dtype=int)
        chunks = [hidden_states([0, *ids[start:start + width], 2]) for start in starts]
        tokens = np.concatenate(chunks)
        vectors[i] = np.concatenate([tokens.mean(axis=0), tokens.std(axis=0), tokens.max(axis=0)])
    if windows:
        return vectors
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def cached_embeddings(texts, max_tokens=128, windows=False):
    mode = "windows-v1" if windows else "mean-v1"
    digest = sha256(f"{REVISION}:{WEIGHTS}:{max_tokens}:{mode}".encode())
    for text in texts:
        digest.update(sha256(text.encode("utf-8")).digest())
    path = ROOT / "data/processed" / f"minilm_{digest.hexdigest()[:16]}.npy"
    if path.exists():
        return np.load(path, allow_pickle=False)
    vectors = encode(texts, max_tokens, windows)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors
