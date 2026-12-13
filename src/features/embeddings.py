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
E5_MODEL = "intfloat/multilingual-e5-small"
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
E5_WEIGHTS = "onnx/model_qint8_avx512_vnni.onnx"
E5_DIR = ROOT / "models/e5"


def download_model(e5=False):
    from huggingface_hub import hf_hub_download

    for filename in ("tokenizer.json", E5_WEIGHTS if e5 else WEIGHTS):
        hf_hub_download(E5_MODEL if e5 else MODEL, filename, revision=E5_REVISION if e5 else REVISION,
                        local_dir=E5_DIR if e5 else MODEL_DIR)


def encode(texts, max_tokens=128, windows=False, e5=False):
    folder = E5_DIR if e5 else MODEL_DIR
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    if windows:
        tokenizer.no_truncation()
    else:
        tokenizer.enable_truncation(max_length=max_tokens)
    tokenizer.no_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(folder / (E5_WEIGHTS if e5 else WEIGHTS)), options,
                                   providers=["CPUExecutionProvider"])

    def hidden_states(token_ids):
        ids = np.asarray([token_ids], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
        return session.run(["last_hidden_state"], inputs)[0][0]

    vectors = np.empty((len(texts), 1152 if windows else 384), dtype=np.float32)
    prefix = tokenizer.encode("query:", add_special_tokens=False).ids if e5 else []
    for i, text in enumerate(texts):
        if e5 and not windows:
            text = "query: " + text
        if not windows:
            vectors[i] = hidden_states(tokenizer.encode(text[:10000]).ids).mean(axis=0)
            continue
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        width = max_tokens - 2 - len(prefix)
        starts = np.linspace(0, max(0, len(ids) - width), min(3, max(1, (len(ids) + width - 1) // width)), dtype=int)
        chunks = [hidden_states([0, *prefix, *ids[start:start + width], 2]) for start in starts]
        tokens = np.concatenate(chunks)
        vectors[i] = np.concatenate([tokens.mean(axis=0), tokens.std(axis=0), tokens.max(axis=0)])
    if windows:
        return vectors
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def cached_embeddings(texts, max_tokens=128, windows=False, e5=False):
    mode = "windows-v1" if windows else "mean-v1"
    if windows and e5:
        mode = "windows-prefix-v2"
    model = f"{E5_REVISION}:{E5_WEIGHTS}:query" if e5 else f"{REVISION}:{WEIGHTS}"
    digest = sha256(f"{model}:{max_tokens}:{mode}".encode())
    for text in texts:
        digest.update(sha256(text.encode("utf-8")).digest())
    name = "e5" if e5 else "minilm"
    path = ROOT / "data/processed" / f"{name}_{digest.hexdigest()[:16]}.npy"
    if path.exists():
        return np.load(path, allow_pickle=False)
    vectors = encode(texts, max_tokens, windows, e5)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors
