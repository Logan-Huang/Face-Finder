"""Face detection, embedding and matching, all on-device via OpenCV.

Pipeline per photo:
  1. decode (JPEG/PNG/HEIC/...) and apply the EXIF rotation
  2. YuNet finds every face and its 5 landmarks (on a downscaled copy, for speed)
  3. each face is aligned from the full-resolution photo and SFace turns it into a
     128-number "faceprint" (embedding)
  4. a face matches the person when its cosine similarity to the average of their
     reference faceprints is at or above the threshold
"""

from __future__ import annotations

import base64
import io
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageOps

from .models import ensure_models

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # HEIC support is optional
    pass

try:
    import rawpy
except ImportError:  # camera RAW support is optional
    rawpy = None

# OpenCV 5 warns that its new graph engine ignores compute targets; that's harmless noise.
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

# Cosine-similarity cut-off. OpenCV suggests 0.363 for SFace; on our labelled test set
# (scripts/make_test_photos.py) 0.40 cut wrong matches from 15 to 2 while finding 3% fewer photos.
MATCH_THRESHOLD = 0.40

# Camera RAW files (Canon, Nikon, Sony, Adobe DNG, Fujifilm, Olympus, Panasonic, Pentax, Samsung).
RAW_EXTENSIONS = {
    ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".sr2", ".srf", ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw",
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif",
} | RAW_EXTENSIONS

# Faces are detected on a copy no larger than this; 1600px keeps small faces in group shots.
DETECT_MAX_SIDE = 1600

# Phone cameras now reach 200 MP; these are the user's own files, so allow them.
Image.MAX_IMAGE_PIXELS = 400_000_000


@dataclass
class Face:
    box: tuple[float, float, float, float]  # x, y, width, height in pixels
    confidence: float  # detector confidence that this is a face
    embedding: np.ndarray  # unit-length faceprint

    @property
    def area(self) -> float:
        return self.box[2] * self.box[3]


class PhotoError(Exception):
    """A photo that couldn't be read or analysed."""


def load_image(source: str | Path | BinaryIO, name: str | None = None) -> np.ndarray:
    """Decode a photo into an upright BGR array. Raises PhotoError if it isn't an image.

    `name` is the photo's file name, for streams that don't know their own: a RAW file is
    recognised by its extension, never by sniffing (see open_photo).
    """
    img = open_photo(source, name)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def open_photo(source: str | Path | BinaryIO, name: str | None = None, draft_side: int | None = None) -> Image.Image:
    """An upright RGB picture of the photo. Shared by face finding and the page's previews.

    RAW is chosen by file extension because Pillow happily opens many RAW formats as TIFF and
    returns only a tiny embedded thumbnail, which would quietly ruin the results.
    `draft_side` lets JPEGs decode at reduced size (much faster) when only a preview is needed.
    """
    if name is None and isinstance(source, (str, Path)):
        name = str(source)
    try:
        if name is not None and Path(name).suffix.lower() in RAW_EXTENSIONS:
            return _open_raw(source, min(draft_side or DETECT_MAX_SIDE, DETECT_MAX_SIDE), draft_side)
        with Image.open(source) as img:
            if draft_side:
                img.draft("RGB", (draft_side, draft_side))
            return ImageOps.exif_transpose(img).convert("RGB")
    except PhotoError:
        raise
    except Exception as exc:
        raise PhotoError(f"not a readable image ({exc.__class__.__name__})") from exc


# LibRaw's rotation code (raw.sizes.flip) -> the Pillow transpose that makes the picture upright.
_FLIP_TO_TRANSPOSE = {
    3: Image.Transpose.ROTATE_180,
    5: Image.Transpose.ROTATE_90,  # Pillow's 90 is counter-clockwise
    6: Image.Transpose.ROTATE_270,
}


def _open_raw(source: str | Path | BinaryIO, min_side: int, draft_side: int | None = None) -> Image.Image:
    if rawpy is None:
        raise PhotoError("camera RAW files can't be read on this computer (the 'rawpy' package isn't installed)")
    with rawpy.imread(str(source) if isinstance(source, (str, Path)) else source) as raw:
        preview = _raw_preview(raw, min_side, draft_side)
        if preview is not None:
            return preview
        # No usable preview: develop the sensor data at half size (4x fewer pixels, still plenty
        # for finding faces). postprocess already turns the picture upright.
        rgb = raw.postprocess(use_camera_wb=True, half_size=True, output_bps=8)
        return Image.fromarray(rgb)


def _raw_preview(raw, min_side: int, draft_side: int | None = None) -> Image.Image | None:
    """The camera's own JPEG preview, upright, if it's big enough; otherwise None.

    It is about ten times faster than developing the RAW. Previews usually say nothing about
    rotation, so we apply the camera's rotation ourselves - unless the preview carries its own
    EXIF orientation, which would then be rotated twice.
    """
    try:
        thumb = raw.extract_thumb()
        if thumb.format != rawpy.ThumbFormat.JPEG:
            return None
        img = Image.open(io.BytesIO(thumb.data))
        if max(img.size) < min_side:
            return None
        if draft_side:
            img.draft("RGB", (draft_side, draft_side))
        if img.getexif().get(0x0112, 1) != 1:
            img = ImageOps.exif_transpose(img)
        elif raw.sizes.flip in _FLIP_TO_TRANSPOSE:
            img = img.transpose(_FLIP_TO_TRANSPOSE[raw.sizes.flip])
        return img.convert("RGB")
    except Exception:  # no preview, or one we can't read: develop the RAW instead
        return None


class FaceEngine:
    def __init__(self, model_dir: str | Path | None = None, min_confidence: float = 0.8):
        paths = ensure_models(model_dir)
        self._detector = cv2.FaceDetectorYN.create(
            str(paths["detector"]), "", (320, 320), min_confidence, 0.3, 5000
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(paths["recognizer"]), "")
        # OpenCV networks hold per-call state, so one photo at a time per engine.
        self._lock = threading.Lock()

    def faces(self, img: np.ndarray) -> list[Face]:
        """Find every face in a BGR image and compute its faceprint."""
        try:
            return self._faces(img)
        except cv2.error as exc:
            raise PhotoError("face detection failed on this image") from exc

    def _faces(self, img: np.ndarray) -> list[Face]:
        h, w = img.shape[:2]
        scale = min(1.0, DETECT_MAX_SIDE / max(h, w))
        small = img if scale == 1.0 else cv2.resize(
            img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
        )
        with self._lock:
            self._detector.setInputSize((small.shape[1], small.shape[0]))
            _, rows = self._detector.detect(small)
            if rows is None:
                return []
            found = []
            for row in rows:
                row = row.copy()
                row[:14] /= scale  # box + landmarks back to full-resolution pixels
                aligned = self._recognizer.alignCrop(img, row)
                embedding = self._recognizer.feature(aligned).flatten().astype(np.float32)
                embedding /= np.linalg.norm(embedding) or 1.0
                x, y, bw, bh = (float(v) for v in row[:4])
                found.append(Face((x, y, bw, bh), float(row[14]), embedding))
            return found


def average_faceprint(references: np.ndarray) -> np.ndarray:
    """A person's example faceprints blended into one unit-length faceprint."""
    centre = np.asarray(references, np.float32).mean(axis=0)
    return centre / (np.linalg.norm(centre) or 1.0)


def similarity(faces: list[Face], references: np.ndarray) -> list[float]:
    """For each face, its cosine similarity to the average of the reference faceprints.

    Scoring a face against whichever example it is closest to gives a stranger one more chance to
    match with every example added. On the five-person test set, 20 examples of one person made 47
    wrong matches that way and 9 against their average (scripts/compare_matching.py).
    """
    if not faces or len(references) == 0:
        return [0.0] * len(faces)
    sims = np.stack([f.embedding for f in faces]) @ average_faceprint(references)
    return [float(s) for s in sims]


def reference_face(faces: list[Face]) -> Face | None:
    """The face to learn from in a reference photo: the largest one."""
    return max(faces, key=lambda f: f.area, default=None)


def thumbnail_data_url(img: np.ndarray, max_side: int = 480) -> str:
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise ValueError("could not encode thumbnail")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


@dataclass(frozen=True)
class PhotoRef:
    """A photo on disk, or one member of a .zip (read in memory, never extracted)."""

    path: Path  # the file, or the .zip holding it
    member: str | None = None

    @property
    def label(self) -> str:
        return str(self.path) if self.member is None else f"{self.path}/{self.member}"


def zip_member_is_photo(name: str) -> bool:
    parts = name.split("/")
    if name.endswith("/") or parts[0] == "__MACOSX" or any(p.startswith(".") for p in parts):
        return False
    return Path(name).suffix.lower() in IMAGE_EXTENSIONS


def list_photos(paths: list[Path], recursive: bool = False, on_bad_zip=None) -> list[PhotoRef]:
    """Photos from files, folders and .zip archives (also those found inside folders).

    `recursive` only controls folders; inside a zip every folder is searched.
    `on_bad_zip(path, exc)` is called for archives that can't be opened.
    """
    photos: list[PhotoRef] = []

    def add_zip(path: Path) -> None:
        try:
            with zipfile.ZipFile(path) as zf:
                photos.extend(PhotoRef(path, i.filename) for i in zf.infolist() if zip_member_is_photo(i.filename))
        except Exception as exc:
            if on_bad_zip:
                on_bad_zip(path, exc)

    for path in paths:
        path = path.expanduser()
        if path.is_dir():
            children = path.rglob("*") if recursive else path.iterdir()
            for child in sorted(children):
                hidden = any(part.startswith(".") for part in child.relative_to(path).parts)
                if not child.is_file() or hidden:
                    continue
                if child.suffix.lower() == ".zip":
                    add_zip(child)
                elif child.suffix.lower() in IMAGE_EXTENSIONS:
                    photos.append(PhotoRef(child))
        elif path.is_file():
            if path.suffix.lower() == ".zip":
                add_zip(path)
            else:
                photos.append(PhotoRef(path))
    return photos
