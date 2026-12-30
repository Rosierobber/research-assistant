"""Turns text into numbers for meaning search: the small all-MiniLM-L6-v2 model on the CPU.

It is the same model, from the same download address and with the same checksum, as ChromaDB's own default. ChromaDB
pads every text to 256 tokens, which wastes most of the time on short sentences; here texts of
similar length go together and are padded only to the longest one.
"""
from __future__ import annotations

import hashlib
import tarfile
import urllib.request
from pathlib import Path

URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
DEFAULT_DIR = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
MAX_TOKENS = 256


class EmbedderUnavailable(RuntimeError):
    """The model could not be loaded. The message says why in plain words."""


def _download(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "onnx.tar.gz"
    try:
        with urllib.request.urlopen(URL, timeout=60) as r, open(archive, "wb") as fh:
            while block := r.read(1 << 20):
                fh.write(block)
    except OSError as exc:
        archive.unlink(missing_ok=True)
        raise EmbedderUnavailable("The meaning-search model (83 MB) could not be downloaded. Word search still "
                                  "works; the app tries again at the next start.") from exc
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        archive.unlink()
        raise EmbedderUnavailable("The meaning-search model download was damaged and was not used.")
    with tarfile.open(archive) as tar:
        tar.extractall(folder, filter="data")
    archive.unlink()


class Embedder:
    def __init__(self, folder: Path = DEFAULT_DIR):
        try:
            import numpy
            import onnxruntime
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise EmbedderUnavailable("Meaning search is not installed. Word search still works.") from exc
        if not (folder / "onnx" / "model.onnx").exists():
            _download(folder)
        self.np = numpy
        self.tokenizer = Tokenizer.from_file(str(folder / "onnx" / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.tokenizer.no_padding()
        opts = onnxruntime.SessionOptions()
        opts.log_severity_level = 3
        self.session = onnxruntime.InferenceSession(str(folder / "onnx" / "model.onnx"), opts,
                                                    providers=["CPUExecutionProvider"])

    def __call__(self, texts: list[str], batch: int = 32) -> list[list[float]]:
        np = self.np
        encoded = self.tokenizer.encode_batch(list(texts))
        order = sorted(range(len(texts)), key=lambda i: len(encoded[i].ids))
        out: list = [None] * len(texts)
        for start in range(0, len(order), batch):
            part = order[start:start + batch]
            width = max(len(encoded[i].ids) for i in part)
            ids = np.zeros((len(part), width), dtype=np.int64)
            mask = np.zeros_like(ids)
            for row, i in enumerate(part):
                n = len(encoded[i].ids)
                ids[row, :n] = encoded[i].ids
                mask[row, :n] = 1
            hidden = self.session.run(None, {"input_ids": ids, "attention_mask": mask,
                                             "token_type_ids": np.zeros_like(ids)})[0]
            m = mask[:, :, None].astype(np.float32)
            mean = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            mean /= np.clip(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12, None)
            for row, i in enumerate(part):
                out[i] = mean[row].tolist()
        return out
