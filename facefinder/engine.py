"""Face detection, embedding and matching, all on-device via OpenCV.

Pipeline per photo:
  1. decode (JPEG/PNG/HEIC/...) and apply the EXIF rotation. A big JPEG is first decoded at
     1/2, 1/4 or 1/8 size, just big enough for step 2, which is several times faster
  2. SCRFD finds every face and its 5 landmarks (eyes, nose, mouth corners) on a copy fitted
     into DETECT_SIDE x DETECT_SIDE pixels
  3. each face is straightened onto ArcFace's 112x112 template, and ArcFace turns it into a
     512-number "faceprint" (embedding). A JPEG is decoded again, larger, when a face needs
     more detail than the reduced copy has (see FaceEngine.find_faces)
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

# Cosine-similarity cut-off. On Labeled Faces in the Wild (scripts/lfw_test.py) about 1 in 30,000
# pairs of photos of different people score this much; on the labelled test set
# (scripts/make_test_photos.py) it made no wrong matches. See "Measuring accuracy" in the README.
MATCH_THRESHOLD = 0.30
# The page's Looser-Stricter slider spans this.
THRESHOLD_RANGE = (0.15, 0.60)

# Camera RAW files (Canon, Nikon, Sony, Adobe DNG, Fujifilm, Olympus, Panasonic, Pentax, Samsung).
RAW_EXTENSIONS = {
    ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".sr2", ".srf", ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw",
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif",
} | RAW_EXTENSIONS

# Faces are detected on a copy that fits in a square this size (photos are never enlarged).
DETECT_SIDE = 640
DETECT_CONFIDENCE = 0.5  # SCRFD's own default
DETECT_OVERLAP = 0.4  # boxes overlapping more than this are one face
# RAW files are read through their embedded preview when it is at least this big.
RAW_PREVIEW_MIN_SIDE = 1600

# Where ArcFace expects the eyes, nose tip and mouth corners in its 112x112 input.
ARCFACE_LANDMARKS = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                              [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
FACE_SIZE = 112
EMBED_BATCH = 16  # faces sent through the recognizer at once
# JPEGs can be decoded at these fractions of their size, for a fraction of the work.
JPEG_REDUCTIONS = (8, 4, 2)
# A face is cropped from a reduced decode only if it still covers at least this many photo pixels
# per pixel of the 112x112 crop. Then the crop is shrunk with area averaging, just as it is from
# the full-size photo. On 12-megapixel portraits the faceprints stayed at cosine 0.994 on average
# to the full-size ones, and the labelled test set scored the same (see the README).
DETAIL_MARGIN = 2.0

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
            return _open_raw(source, min(draft_side or RAW_PREVIEW_MIN_SIDE, RAW_PREVIEW_MIN_SIDE), draft_side)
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
    def __init__(self, model_dir: str | Path | None = None, min_confidence: float = DETECT_CONFIDENCE):
        paths = ensure_models(model_dir)
        self._detector = cv2.dnn.readNetFromONNX(str(paths["detector"]))
        self._detector_outputs = self._detector.getUnconnectedOutLayersNames()
        self._recognizer = cv2.dnn.readNetFromONNX(str(paths["recognizer"]))
        self._min_confidence = min_confidence
        # OpenCV networks hold per-call state, so one photo at a time per engine.
        self._lock = threading.Lock()

    def faces(self, img: np.ndarray) -> list[Face]:
        """Find every face in a BGR image and compute its faceprint."""
        try:
            with self._lock:
                rows = self._detect(img)
                if not len(rows):
                    return []
                embeddings = self._embed([align_face(img, row[4:14].reshape(5, 2)) for row in rows])
        except cv2.error as exc:
            raise PhotoError("face detection failed on this image") from exc
        return _faces(rows, embeddings)

    def find_faces(self, source: str | Path | BinaryIO, name: str | None = None) -> tuple[np.ndarray, list[Face]]:
        """Decode a photo and find its faces, reading a big JPEG only as large as its faces need.

        Returns the picture as decoded (upright BGR; the face boxes are in its pixels) and the faces.

        A 12-megapixel JPEG decodes about 5x faster at 1/4 size, which still gives the detector
        all the pixels it uses. A photo with no faces, or only big ones, is finished from that copy.
        One with a smaller face is decoded again, as large as that face needs (see DETAIL_MARGIN).
        Decoding happens outside the engine's lock, so another thread's photo can use the models
        meanwhile.
        """
        photo = _Photo(source, name)
        img = photo.decode(photo.reduction_for(DETECT_SIDE))
        try:
            with self._lock:
                rows = self._detect(img)
            if not len(rows):
                return img, []
            bigger = photo.reduction_for_faces(img, rows)
            if bigger is not None:
                larger = photo.decode(bigger)
                rows[:, 0:14:2] *= larger.shape[1] / img.shape[1]  # x and widths
                rows[:, 1:14:2] *= larger.shape[0] / img.shape[0]  # y and heights
                img = larger
            crops = [align_face(img, row[4:14].reshape(5, 2)) for row in rows]
            with self._lock:
                embeddings = self._embed(crops)
        except cv2.error as exc:
            raise PhotoError("face detection failed on this image") from exc
        return img, _faces(rows, embeddings)

    def _detect(self, img: np.ndarray) -> np.ndarray:
        """Rows of x, y, w, h, 5 landmarks as x,y pairs, confidence; in the pixels of `img`."""
        h, w = img.shape[:2]
        scale = min(1.0, DETECT_SIDE / max(h, w))
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        small = img if scale == 1.0 else cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        # The network needs sides that are multiples of 32: pad right and bottom with black.
        canvas = np.zeros(((nh + 31) // 32 * 32, (nw + 31) // 32 * 32, 3), np.uint8)
        canvas[:nh, :nw] = small
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128, (canvas.shape[1], canvas.shape[0]), (127.5,) * 3, swapRB=True)
        self._detector.setInput(blob)
        outputs = self._detector.forward(self._detector_outputs)
        rows = decode_scrfd(outputs, canvas.shape[:2], self._min_confidence)
        rows[:, :14] /= scale  # back to full-resolution pixels
        return rows

    def _embed(self, crops: list[np.ndarray]) -> np.ndarray:
        """Unit-length faceprints of aligned 112x112 BGR face crops."""
        out = []
        for i in range(0, len(crops), EMBED_BATCH):
            blob = cv2.dnn.blobFromImages(crops[i:i + EMBED_BATCH], 1 / 127.5, (FACE_SIZE, FACE_SIZE),
                                          (127.5,) * 3, swapRB=True)
            self._recognizer.setInput(blob)
            out.append(self._recognizer.forward().reshape(len(blob), -1))
        embeddings = np.concatenate(out).astype(np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / np.where(norms == 0, 1, norms)


def _faces(rows: np.ndarray, embeddings: np.ndarray) -> list[Face]:
    return [Face(tuple(float(v) for v in row[:4]), float(row[14]), e) for row, e in zip(rows, embeddings)]


class _Photo:
    """One photo's bytes, decodable at full size or, for a JPEG, at 1/2, 1/4 or 1/8 of it."""

    def __init__(self, source: str | Path | BinaryIO, name: str | None = None):
        if name is None and isinstance(source, (str, Path)):
            name = str(source)
        self.name = name
        try:
            self.data = Path(source).read_bytes() if isinstance(source, (str, Path)) else source.read()
        except OSError as exc:
            raise PhotoError(f"not a readable image ({exc.__class__.__name__})") from exc
        self.long_side = 0  # of the full-size picture; 0 when it can't be decoded reduced
        if name is None or Path(name).suffix.lower() not in RAW_EXTENSIONS:
            try:
                with Image.open(io.BytesIO(self.data)) as img:
                    if img.format == "JPEG":
                        self.long_side = max(img.size)
            except Exception:
                pass  # open_photo reports it

    def reduction_for(self, side: int) -> int:
        """The biggest reduction that keeps the picture's long side at least `side` pixels."""
        return next((r for r in JPEG_REDUCTIONS if self.long_side // r >= side), 1)

    def reduction_for_faces(self, img: np.ndarray, rows: np.ndarray) -> int | None:
        """A smaller reduction than `img` was decoded at, if some face there lacks detail; else None."""
        size = max(img.shape[:2]) / self.long_side if self.long_side else 1.0  # img's size, 1 = full
        if size >= 1.0:
            return None
        # A face scaled by s into the crop has 1/s photo pixels per crop pixel; at `size` * k it
        # would have k/s. So the picture must be this big for every face to have DETAIL_MARGIN.
        needed = size * DETAIL_MARGIN * max(crop_scale(row[4:14].reshape(5, 2)) for row in rows)
        if needed <= size:
            return None
        return next((r for r in JPEG_REDUCTIONS if needed <= 1 / r), 1)

    def decode(self, reduction: int) -> np.ndarray:
        """The photo upright in BGR, at 1/reduction of its size (JPEG only; others decode in full)."""
        if reduction == 1 or not self.long_side:
            img = open_photo(io.BytesIO(self.data), self.name)
        else:
            try:
                with Image.open(io.BytesIO(self.data)) as pic:
                    w, h = pic.size
                    # Pillow decodes at the biggest reduction that keeps both sides at least this big.
                    pic.draft("RGB", (max(1, w // reduction), max(1, h // reduction)))
                    img = ImageOps.exif_transpose(pic).convert("RGB")
            except Exception as exc:
                raise PhotoError(f"not a readable image ({exc.__class__.__name__})") from exc
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def crop_scale(landmarks: np.ndarray) -> float:
    """How much a face is scaled to fit ArcFace's 112x112 crop: 0.25 means shrunk to a quarter
    (the photo has 4x the detail the crop can hold), 2 means enlarged to twice its size."""
    matrix = similarity_transform(np.asarray(landmarks, np.float32), ARCFACE_LANDMARKS)
    return float(np.sqrt(abs(np.linalg.det(matrix[:, :2]))))


def decode_scrfd(outputs: list[np.ndarray], canvas_hw: tuple[int, int], min_confidence: float) -> np.ndarray:
    """Turn SCRFD's raw outputs into face rows (x, y, w, h, 10 landmark coordinates, confidence).

    SCRFD predicts at three scales (strides 8, 16, 32 pixels), two anchors per grid cell. For each
    scale it outputs a confidence per anchor, distances from the anchor to the box's four sides,
    and offsets of the five landmarks, all in units of the stride. Outputs are told apart by shape.
    """
    h, w = canvas_hw
    by_stride: dict[int, dict[int, np.ndarray]] = {}
    for out in outputs:
        out = out.reshape(-1, out.shape[-1])
        for stride in (8, 16, 32):
            cells = (h // stride) * (w // stride)
            if out.shape[0] % cells == 0 and out.shape[0] // cells in (1, 2):
                by_stride.setdefault(stride, {})[out.shape[1]] = out
                break
    boxes, landmarks, scores = [], [], []
    for stride, parts in by_stride.items():
        score = parts[1].ravel()
        keep = np.flatnonzero(score >= min_confidence)
        if not len(keep):
            continue
        gh, gw = h // stride, w // stride
        anchors = len(score) // (gh * gw)
        ys, xs = np.mgrid[:gh, :gw]
        centres = np.repeat(np.stack([xs.ravel(), ys.ravel()], 1) * stride, anchors, axis=0)[keep].astype(np.float32)
        d = parts[4][keep] * stride
        boxes.append(np.concatenate([centres - d[:, :2], centres + d[:, 2:]], 1))
        landmarks.append((parts[10][keep] * stride).reshape(-1, 5, 2) + centres[:, None, :])
        scores.append(score[keep])
    if not scores:
        return np.zeros((0, 15), np.float32)
    boxes, landmarks, scores = np.concatenate(boxes), np.concatenate(landmarks), np.concatenate(scores)
    xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], 1)
    keep = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), min_confidence, DETECT_OVERLAP), int).ravel()
    keep = keep[np.argsort(-scores[keep])]
    return np.concatenate([xywh[keep], landmarks[keep].reshape(-1, 10), scores[keep, None]], 1).astype(np.float32)


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The rotation + uniform scale + shift (2x3 matrix) that best maps points `src` onto `dst`.

    Least squares, as in Umeyama (1991); this is how ArcFace's training faces were aligned.
    """
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    mean_s, mean_d = src.mean(0), dst.mean(0)
    s, d = src - mean_s, dst - mean_d
    u, sig, vt = np.linalg.svd(d.T @ s / len(src))
    flip = np.diag([1.0, -1.0 if np.linalg.det(u) * np.linalg.det(vt) < 0 else 1.0])
    rotation = u @ flip @ vt
    scale = (sig * np.diag(flip)).sum() / (s ** 2).sum() * len(src)
    shift = mean_d - scale * rotation @ mean_s
    return np.hstack([scale * rotation, shift[:, None]]).astype(np.float32)


def align_face(img: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """A 112x112 crop with the face's eyes, nose and mouth where ArcFace expects them.

    A big face is first shrunk with area averaging, since warping straight down from many times
    the size skips pixels and leaves a grainy, aliased crop.
    """
    landmarks = np.asarray(landmarks, np.float32)
    matrix = similarity_transform(landmarks, ARCFACE_LANDMARKS)
    scale = float(np.sqrt(abs(np.linalg.det(matrix[:, :2]))))
    if scale < 0.5:
        # Shrink just the region around the face to ~1.5x the final size, then warp from that.
        centre, spread = landmarks.mean(0), np.ptp(landmarks, axis=0).max() * 2.5 + 1
        x0, y0 = np.maximum(0, np.floor(centre - spread)).astype(int)
        x1, y1 = np.minimum(img.shape[1::-1], np.ceil(centre + spread)).astype(int)
        f = scale * 1.5
        region = img[y0:y1, x0:x1]
        small = cv2.resize(region, (max(1, round(region.shape[1] * f)), max(1, round(region.shape[0] * f))),
                           interpolation=cv2.INTER_AREA)
        landmarks = (landmarks - (x0, y0)) * (small.shape[1] / region.shape[1], small.shape[0] / region.shape[0])
        img, matrix = small, similarity_transform(landmarks, ARCFACE_LANDMARKS)
    return cv2.warpAffine(img, matrix, (FACE_SIZE, FACE_SIZE), flags=cv2.INTER_LINEAR, borderValue=0)


def average_faceprint(references: np.ndarray) -> np.ndarray:
    """A person's example faceprints blended into one unit-length faceprint."""
    centre = np.asarray(references, np.float32).mean(axis=0)
    return centre / (np.linalg.norm(centre) or 1.0)


def similarity(faces: list[Face], references: np.ndarray) -> list[float]:
    """For each face, its cosine similarity to the average of the reference faceprints.

    Scoring a face against whichever example it is closest to gives a stranger one more chance to
    match with every example added. On the five-person test set, with the earlier SFace model, 20
    examples of one person made 47 wrong matches that way and 9 against their average
    (scripts/compare_matching.py).
    """
    if not faces or len(references) == 0:
        return [0.0] * len(faces)
    sims = np.stack([f.embedding for f in faces]) @ average_faceprint(references)
    return [float(s) for s in sims]


def odd_examples(references: np.ndarray, threshold: float = MATCH_THRESHOLD) -> list[int]:
    """Example faceprints that don't look like the person's other examples, so may be someone else.

    Each example is scored like a library photo, against the average of the others. The least alike
    is set aside while it scores below `threshold`, and the rest are checked again. Two examples
    that don't match each other are both returned: there is no telling which one is wrong.

    On Labeled Faces in the Wild, with 3 examples of a person this flagged a genuine one in 0.2% of
    random sets, and caught 99.98% of photos of a stranger and 73% of photos of a sibling or parent.
    One unnoticed photo of someone else can otherwise bring in many of that person's photos.
    """
    prints = np.asarray(references, np.float32)
    rest, odd = list(range(len(prints))), []
    while len(rest) >= 3:
        scores = [prints[i] @ average_faceprint(prints[[j for j in rest if j != i]]) for i in rest]
        worst = int(np.argmin(scores))
        if scores[worst] >= threshold:
            break
        odd.append(rest.pop(worst))
    if len(rest) == 2 and prints[rest[0]] @ prints[rest[1]] < threshold:
        odd += rest
    return sorted(odd)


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
