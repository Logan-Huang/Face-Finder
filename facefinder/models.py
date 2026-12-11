"""Fetch the two ONNX models: a face detector and a face recognizer.

This is the only network access the app ever makes: a one-time *download* of
public model weights. Photos are never sent anywhere.
"""

from __future__ import annotations

import hashlib
import os
import ssl
import urllib.request
from pathlib import Path
from typing import Callable

import certifi

# InsightFace's "buffalo_l" models (https://github.com/deepinsight/insightface/releases/tag/v0.7),
# fetched one file at a time from the copy the Immich photo app keeps on Hugging Face; the checksums
# are those of the files in InsightFace's own release. InsightFace offers its trained models for
# non-commercial use: see https://github.com/deepinsight/insightface/tree/master/python-package#license
_BUFFALO_L = "https://huggingface.co/immich-app/buffalo_l/resolve/main"

# name -> (filename, url, sha256)
MODELS = {
    # SCRFD-10G face detector (det_10g.onnx)
    "detector": (
        "scrfd_10g.onnx",
        f"{_BUFFALO_L}/detection/model.onnx",
        "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    ),
    # ArcFace ResNet-50 face recognizer, trained on WebFace600K (w600k_r50.onnx)
    "recognizer": (
        "arcface_r50_webface600k.onnx",
        f"{_BUFFALO_L}/recognition/model.onnx",
        "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
    ),
}


def default_model_dir() -> Path:
    env = os.environ.get("FACEFINDER_MODELS")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "face-finder"


def ensure_models(model_dir: str | Path | None = None, log: Callable[[str], None] = print) -> dict[str, Path]:
    """Return {name: path} for every model, downloading any that are missing or corrupt."""
    directory = Path(model_dir) if model_dir else default_model_dir()
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, (filename, url, sha256) in MODELS.items():
        path = directory / filename
        if not path.exists() or _sha256(path) != sha256:
            log(f"Downloading {filename} (one-time setup)...")
            _download(url, path, sha256)
        paths[name] = path
    return paths


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path, sha256: str) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, context=context, timeout=60) as response, tmp.open("wb") as out:
        for chunk in iter(lambda: response.read(1 << 20), b""):
            out.write(chunk)
    if _sha256(tmp) != sha256:
        tmp.unlink()
        raise RuntimeError(f"Checksum mismatch for {dest.name}; refusing to use it. Try again later.")
    tmp.replace(dest)
