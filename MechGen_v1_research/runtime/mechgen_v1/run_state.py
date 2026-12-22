"""Minimal checkpoint validation for MechGen v1.0 inference."""
from __future__ import annotations

import hashlib

import torch

FORMAT = "mechgen-phase3-v1"
ARCH = ("d_model", "n_layers", "n_heads", "minimality")


def file_sha(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def architecture(args, saved=None) -> None:
    defaults = dict(d_model=512, n_layers=8, n_heads=16, minimality=False)
    for key in ARCH:
        value = getattr(args, key)
        if saved is not None:
            if key not in saved or (value is not None and value != saved[key]):
                raise ValueError(f"checkpoint config mismatch {key}: {value} / {saved.get(key)}")
            value = saved[key]
        setattr(args, key, defaults[key] if value is None else value)


def read_checkpoint(path, args, *, resume: bool = False) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing model weights: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or not {"model", "cfg", "epoch", "step"} <= ck.keys():
        raise ValueError("checkpoint missing model or cfg")
    if resume and ck.get("format") != FORMAT:
        raise ValueError("checkpoint lacks resume state")
    architecture(args, ck["cfg"])
    return ck
