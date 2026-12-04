"""Corpora, the document-level split and the character vocabulary.

`video_corpus()` reproduces the corpus of the "Let's Build a Tiny LLM" Short
(github.com/waleedmousa/lets-build-it, MIT): Python's pydoc topics, lowercased, whitespace
collapsed, and filtered to a–z, space, full stop and comma. Its size depends on the Python
version, because the manual changes between versions.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

KEEP = "abcdefghijklmnopqrstuvwxyz .,"


def clean_video(text: str) -> str:
    """The video's cleaning, in its order: lowercase, collapse whitespace, then filter."""
    text = " ".join(text.lower().split())
    return "".join(c for c in text if c in KEEP)


def pydoc_topics() -> dict[str, str]:
    import pydoc_data.topics as docs
    return dict(docs.topics)


def video_corpus() -> str:
    """Exactly the video's training text: all topics joined, then cleaned."""
    return clean_video(" ".join(pydoc_topics().values()))


@dataclass(frozen=True)
class Vocab:
    chars: str

    @classmethod
    def from_text(cls, text: str) -> "Vocab":
        return cls("".join(sorted(set(text))))

    def __len__(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        index = {c: i for i, c in enumerate(self.chars)}
        missing = set(text) - index.keys()
        if missing:
            raise ValueError(f"Characters outside the vocabulary: {sorted(missing)[:10]}")
        return [index[c] for c in text]

    def decode(self, ids) -> str:
        return "".join(self.chars[int(i)] for i in ids)


def as_long_tensor(ids):
    """Token ids (list, NumPy array or tensor) as a new int64 tensor, without a Python-list detour."""
    import numpy as np
    import torch
    if isinstance(ids, torch.Tensor):
        return ids.long()
    if isinstance(ids, np.ndarray):
        return torch.from_numpy(ids.astype(np.int64))
    return torch.tensor(ids, dtype=torch.long)


class ByteVocab:
    """Byte-level tokens: 256 ids, any text. Decoding replaces bytes cut mid-character."""

    def __len__(self) -> int:
        return 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids) -> str:
        return bytes(int(i) for i in ids).decode("utf-8", errors="replace")


def split_documents(docs: dict[str, str], seed: int = 0, val: float = 0.1, test: float = 0.1) -> dict[str, list[str]]:
    """Assign whole documents to test, validation and train.

    Names are shuffled with `seed`; test is filled first, then validation, each until it
    reaches its share of characters. Every document lands in exactly one split.
    """
    names = sorted(docs)
    random.Random(seed).shuffle(names)
    total = sum(len(docs[n]) for n in names)
    splits = {"test": [], "val": [], "train": []}
    sizes = {"test": 0, "val": 0}
    for name in names:
        for part, share in (("test", test), ("val", val)):
            if sizes[part] < share * total:
                splits[part].append(name)
                sizes[part] += len(docs[name])
                break
        else:
            splits["train"].append(name)
    return splits


def pydoc_split(seed: int = 0) -> tuple[dict[str, str], dict]:
    """The pydoc topics, each cleaned like the video, split by whole topic.

    Returns ({split: text}, manifest). Topics are joined with a space, as in the video."""
    topics = {name: clean_video(text) for name, text in pydoc_topics().items()}
    topics = {name: text for name, text in topics.items() if text}
    splits = split_documents(topics, seed)
    texts = {part: " ".join(topics[n] for n in names) for part, names in splits.items()}
    manifest = {
        "corpus": "pydoc_data.topics, video cleaning", "seed": seed, "unit": "whole topic",
        "documents": {part: names for part, names in splits.items()},
        "characters": {part: len(text) for part, text in texts.items()},
        "sha256": {part: hashlib.sha256(text.encode()).hexdigest() for part, text in texts.items()},
    }
    return texts, manifest


def manifest_json(manifest: dict) -> str:
    return json.dumps(manifest, indent=2, sort_keys=True)
