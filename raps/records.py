"""Experiment records, including per-sample resumable online generation."""

import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

MODELS = ("qwen35_27b", "qwen35_35b_a3b", "glm47_flash", "ministral3_14b")
QUANTIZERS = ("gptq", "awq")


def pretrained(quantization, model):
    if quantization not in QUANTIZERS or model not in MODELS:
        raise ValueError((quantization, model))
    heads = Path(__file__).parent / "heads"
    path = heads / quantization / (model + ".json")
    if sha(path) != read(heads / "manifest.json")[quantization + "/" + model]["sha256"]:
        raise ValueError("Frozen head failed checksum")
    return path


def feature_matrix(path, rows):
    with np.load(path) as z:
        vectors = dict(zip(z["keys"], z["vectors"], strict=True))
    return np.asarray([vectors[r["question_sha256"]] for r in rows])


def read(p):
    return json.loads(Path(p).read_text())


def save(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2, default=str) + "\n")
    tmp.replace(p)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def append(p, r):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def journal(p, key):
    result = {}
    if Path(p).exists():
        for line in Path(p).read_text().splitlines():
            r = json.loads(line)
            k = key(r)
            if k in result:
                raise RuntimeError("Duplicate journal record: " + str(k))
            result[k] = r
    return result


def compressed_read(p):
    result = {}
    if p.exists():
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                assert r["sample_id"] not in result
                result[r["sample_id"]] = r
    return result


def compressed_append(p, r):
    # Each record is an independent gzip member; completed samples survive restarts.
    with p.open("ab") as f:
        f.write(gzip.compress((json.dumps(r, ensure_ascii=False) + "\n").encode(), compresslevel=1))
        f.flush()
        os.fsync(f.fileno())
