import io

import cv2
import numpy as np
import pytest
from PIL import Image

from facefinder.cli import _unique_path
from facefinder.engine import (
    MATCH_THRESHOLD, RAW_EXTENSIONS, Face, PhotoError, list_photos, load_image, reference_face, similarity,
    zip_member_is_photo,
)
from facefinder.web import _unique_name


def jpeg_bytes(size, left="red", right="blue", orientation=None):
    """A JPEG that is `left` on its left half and `right` on its right half, so rotations can be told apart."""
    img = Image.new("RGB", size, right)
    img.paste(Image.new("RGB", (size[0] // 2, size[1]), left), (0, 0))
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    return buf.getvalue()


def _face(vec, box=(0, 0, 10, 10)):
    v = np.asarray(vec, np.float32)
    return Face(box, 0.9, v / np.linalg.norm(v))


def test_similarity_is_to_the_average_of_the_references():
    faces = [_face([1, 0, 0]), _face([0, 1, 0]), _face([0, 0, 1]), _face([1, 1, 0])]
    refs = np.stack([_face([1, 0, 0]).embedding, _face([0, 1, 0]).embedding])
    scores = similarity(faces, refs)
    # The two examples blend into one faceprint halfway between them. A face identical to one
    # example no longer scores 1.0 (the closest example doesn't win on its own)...
    assert scores[0] == pytest.approx(np.sqrt(0.5))
    assert scores[1] == pytest.approx(np.sqrt(0.5))
    assert scores[2] == pytest.approx(0.0)
    # ...and a face halfway between them scores highest.
    assert scores[3] == pytest.approx(1.0)


def test_similarity_with_one_reference_is_plain_cosine():
    faces = [_face([1, 0, 0]), _face([1, 1, 0]), _face([0, 0, 1])]
    scores = similarity(faces, np.stack([_face([1, 0, 0]).embedding]))
    assert scores == pytest.approx([1.0, np.sqrt(0.5), 0.0])


def test_one_odd_example_counts_for_less_the_more_examples_agree():
    """One example is someone else's face (a wrong photo in the folder, say).

    A stranger identical to the odd one would score 1.0 if the closest example counted. Against
    the average it scores far less, and less still the more examples agree: with five agreeing
    examples it stays under the cut-off, while a face like those five still matches.
    """
    odd = [0, 1, 0]
    agree = [[1, 0, 0], [1, 0.1, 0], [1, 0, 0.1], [1, 0.1, 0.1], [1, 0.05, 0]]
    probes = [_face(odd), _face([1, 0.05, 0.05])]
    stranger_vs_4, _ = similarity(probes, np.stack([_face(v).embedding for v in agree[:3] + [odd]]))
    stranger_vs_6, person = similarity(probes, np.stack([_face(v).embedding for v in agree + [odd]]))
    assert stranger_vs_4 == pytest.approx(0.345, abs=0.001)
    assert stranger_vs_6 == pytest.approx(0.243, abs=0.001)
    assert stranger_vs_6 < MATCH_THRESHOLD < person


def test_similarity_handles_empty_inputs():
    assert similarity([], np.zeros((1, 3))) == []
    assert similarity([_face([1, 0])], np.zeros((0, 2))) == [0.0]


def test_reference_face_is_largest():
    small, big = _face([1, 0], (0, 0, 10, 10)), _face([0, 1], (50, 50, 40, 30))
    assert reference_face([small, big]) is big
    assert reference_face([]) is None


def test_load_image_applies_exif_rotation():
    img = Image.new("RGB", (40, 20), "red")
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways; viewers rotate it 90 degrees
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    buf.seek(0)
    assert load_image(buf).shape == (40, 20, 3)


def test_load_image_handles_alpha_and_grayscale():
    for mode in ("RGBA", "L", "P"):
        buf = io.BytesIO()
        Image.new(mode, (8, 6)).save(buf, "PNG")
        buf.seek(0)
        assert load_image(buf).shape == (6, 8, 3)


def test_load_image_rejects_non_images():
    with pytest.raises(PhotoError):
        load_image(io.BytesIO(b"definitely not a photo"))


def test_load_image_reads_heic():
    pytest.importorskip("pillow_heif")
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), "blue").save(buf, "HEIF")
    buf.seek(0)
    assert load_image(buf).shape == (24, 32, 3)


def test_list_photos_skips_hidden_and_non_images(tmp_path):
    (tmp_path / "a.jpg").touch()
    (tmp_path / "b.HEIC").touch()
    (tmp_path / "notes.txt").touch()
    (tmp_path / ".hidden.jpg").touch()
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.png").touch()
    (tmp_path / ".thumbs").mkdir()
    (tmp_path / ".thumbs" / "d.jpg").touch()
    flat = {p.path.name for p in list_photos([tmp_path])}
    deep = {p.path.name for p in list_photos([tmp_path], recursive=True)}
    assert flat == {"a.jpg", "b.HEIC"}
    assert deep == {"a.jpg", "b.HEIC", "c.png"}


def test_unique_names():
    used: set[str] = set()
    assert [_unique_name(n, used) for n in ["a.jpg", "A.JPG", "a.jpg", "noext"]] == ["a.jpg", "A_1.JPG", "a_2.jpg", "noext"]


def test_unique_path(tmp_path):
    (tmp_path / "x.jpg").touch()
    assert _unique_path(tmp_path / "x.jpg").name == "x_1.jpg"
    assert _unique_path(tmp_path / "y.jpg").name == "y.jpg"


def test_raw_extensions_count_as_photos(tmp_path):
    assert ".cr2" in RAW_EXTENSIONS and ".nef" in RAW_EXTENSIONS and ".dng" in RAW_EXTENSIONS
    (tmp_path / "a.CR2").touch()
    (tmp_path / "b.nef").touch()
    assert {p.path.name for p in list_photos([tmp_path])} == {"a.CR2", "b.nef"}
    assert zip_member_is_photo("trip/IMG_1.CR2") and not zip_member_is_photo("trip/IMG_1.xmp")


def test_raw_uses_embedded_preview_when_big_enough(fake_rawpy):
    fake = fake_rawpy(preview=jpeg_bytes((1700, 100)))
    img = load_image(io.BytesIO(b"raw bytes"), "IMG_1.CR2")
    assert img.shape == (100, 1700, 3)
    assert not fake.postprocess_calls  # the slow development was skipped


def test_raw_develops_half_size_when_preview_is_small_or_missing(fake_rawpy):
    fake = fake_rawpy(preview=jpeg_bytes((160, 120)), developed=(60, 80))
    img = load_image(io.BytesIO(b"raw bytes"), "tiny.NEF")
    assert img.shape == (60, 80, 3) and tuple(img[0, 0]) == (0, 0, 255)  # BGR red, from the fake's RGB
    assert fake.postprocess_calls == [{"use_camera_wb": True, "half_size": True, "output_bps": 8}]
    fake = fake_rawpy(preview=None, developed=(30, 40))
    assert load_image(io.BytesIO(b"raw bytes"), "none.dng").shape == (30, 40, 3)
    assert len(fake.postprocess_calls) == 1


def _is(pixel, bgr):
    return all(abs(int(a) - b) <= 3 for a, b in zip(pixel, bgr))  # JPEG blurs colours slightly


def test_raw_preview_gets_the_cameras_rotation(fake_rawpy):
    red, blue = (0, 0, 255), (255, 0, 0)  # BGR. The preview is red on its left half, blue on its right.
    fake_rawpy(preview=jpeg_bytes((1700, 100)), flip=6)  # turned clockwise: the left edge ends up on top
    cw = load_image(io.BytesIO(b"x"), "a.cr2")
    assert cw.shape == (1700, 100, 3) and _is(cw[10, 50], red) and _is(cw[1690, 50], blue)
    fake_rawpy(preview=jpeg_bytes((1700, 100)), flip=5)  # counter-clockwise: the left edge goes to the bottom
    ccw = load_image(io.BytesIO(b"x"), "a.cr2")
    assert _is(ccw[10, 50], blue) and _is(ccw[1690, 50], red)
    fake_rawpy(preview=jpeg_bytes((1700, 100)), flip=3)  # upside down: red ends up on the right
    half_turn = load_image(io.BytesIO(b"x"), "a.cr2")
    assert half_turn.shape == (100, 1700, 3) and _is(half_turn[50, 10], blue) and _is(half_turn[50, 1690], red)


def test_raw_preview_with_its_own_orientation_is_not_rotated_twice(fake_rawpy):
    fake_rawpy(preview=jpeg_bytes((1700, 100), orientation=6), flip=6)
    assert load_image(io.BytesIO(b"x"), "a.cr2").shape == (1700, 100, 3)  # one turn, not two


def test_raw_is_chosen_by_extension_not_by_content(fake_rawpy, tmp_path):
    fake = fake_rawpy(preview=jpeg_bytes((1700, 100)))
    plain = io.BytesIO(jpeg_bytes((64, 48)))
    assert load_image(plain, "holiday.jpg").shape == (48, 64, 3)
    assert load_image(io.BytesIO(jpeg_bytes((64, 48)))).shape == (48, 64, 3)  # no name: ordinary image
    assert fake.opened == []
    path = tmp_path / "IMG_9.CR2"
    path.write_bytes(b"raw bytes")
    assert load_image(path).shape == (100, 1700, 3)  # a path knows its own name
    assert load_image(str(path)).shape == (100, 1700, 3)
    assert fake.opened == [str(path), str(path)]  # rawpy gets the path itself, not an open file
    stream = io.BytesIO(b"raw bytes")
    load_image(stream, "IMG_9.CR2")
    assert fake.opened[-1] is stream


def test_raw_without_rawpy_says_so(monkeypatch):
    monkeypatch.setattr("facefinder.engine.rawpy", None)
    with pytest.raises(PhotoError, match="rawpy"):
        load_image(io.BytesIO(b"x"), "a.CR2")


def test_unreadable_raw_is_a_photo_error(fake_rawpy):
    fake = fake_rawpy(preview=None)
    fake.imread = lambda source: (_ for _ in ()).throw(RuntimeError("corrupt"))
    with pytest.raises(PhotoError):
        load_image(io.BytesIO(b"x"), "a.CR2")


def test_similarity_transform_recovers_rotation_scale_and_shift():
    from facefinder.engine import ARCFACE_LANDMARKS, similarity_transform

    angle, scale, shift = np.deg2rad(20), 3.5, np.array([400.0, 250.0])
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    photo_points = ARCFACE_LANDMARKS @ (scale * rot).T + shift  # a tilted face, 3.5x template size
    matrix = similarity_transform(photo_points, ARCFACE_LANDMARKS)
    mapped = photo_points @ matrix[:, :2].T + matrix[:, 2]
    assert mapped == pytest.approx(ARCFACE_LANDMARKS, abs=1e-3)


@pytest.mark.parametrize("scale", [0.8, 6.0])  # a small face, and a big one that is shrunk first
def test_align_face_puts_the_landmarks_where_arcface_expects_them(scale):
    from facefinder.engine import ARCFACE_LANDMARKS, FACE_SIZE, align_face

    angle = np.deg2rad(-15)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = ARCFACE_LANDMARKS @ (scale * rot).T + [300, 320]
    img = np.zeros((1000, 1000, 3), np.uint8)
    for i, (x, y) in enumerate(points):
        cv2.circle(img, (round(x), round(y)), max(2, round(3 * scale)), (0, 40 * (i + 2), 255), -1)
    crop = align_face(img, points)
    assert crop.shape == (FACE_SIZE, FACE_SIZE, 3)
    for i, (x, y) in enumerate(ARCFACE_LANDMARKS):
        # Each dot's colour sits at its template position.
        assert crop[round(y), round(x), 1] == pytest.approx(40 * (i + 2), abs=25)


def test_decode_scrfd_turns_anchor_offsets_into_boxes_and_landmarks():
    from facefinder.engine import decode_scrfd

    h = w = 64  # stride 8: 8x8 cells, 16: 4x4, 32: 2x2; two anchors per cell
    outputs = []
    for stride in (8, 16, 32):
        n = (h // stride) * (w // stride) * 2
        outputs.append(np.zeros((n, 1), np.float32))
    for stride in (8, 16, 32):
        outputs.append(np.ones(((h // stride) * (w // stride) * 2, 4), np.float32))
    for stride in (8, 16, 32):
        outputs.append(np.zeros(((h // stride) * (w // stride) * 2, 10), np.float32))
    # One confident anchor: stride 16, cell (row 1, column 2), second anchor -> centre (32, 16).
    idx = (1 * 4 + 2) * 2 + 1
    outputs[1][idx] = 0.9
    outputs[4][idx] = [1.0, 0.5, 1.5, 2.0]  # distances to left, top, right, bottom, in strides
    outputs[7][idx] = [-0.5, 0, 0.5, 0, 0, 0.5, -0.25, 1, 0.25, 1]
    rows = decode_scrfd(outputs, (h, w), 0.5)
    assert rows.shape == (1, 15)
    x, y, bw, bh = rows[0, :4]
    assert (x, y, bw, bh) == pytest.approx((16, 8, 40, 40))
    assert rows[0, 4:14] == pytest.approx(np.array([24, 16, 40, 16, 32, 24, 28, 32, 36, 32]))
    assert rows[0, 14] == pytest.approx(0.9)
    # Shuffled outputs are told apart by their shapes.
    assert decode_scrfd(outputs[::-1], (h, w), 0.5) == pytest.approx(rows)
    assert len(decode_scrfd(outputs, (h, w), 0.95)) == 0


def _stub_engine(face_scale_in_detect_image):
    """A FaceEngine without models: it 'detects' one face whose landmarks are ArcFace's template
    enlarged `face_scale_in_detect_image` times, and records the size of every picture it sees."""
    import threading

    from facefinder.engine import ARCFACE_LANDMARKS, FaceEngine

    eng = FaceEngine.__new__(FaceEngine)
    eng._lock = threading.Lock()
    eng.seen = {"detect": [], "embed": 0}

    def detect(img):
        eng.seen["detect"].append(img.shape[:2])
        k = face_scale_in_detect_image
        landmarks = ARCFACE_LANDMARKS * k + 20
        return np.array([[20, 20, 112 * k, 112 * k, *landmarks.ravel(), 0.9]], np.float32)

    def embed(crops):
        eng.seen["embed"] += len(crops)
        return np.tile(np.eye(1, 4, dtype=np.float32), (len(crops), 1))

    eng._detect, eng._embed = detect, embed
    return eng


@pytest.mark.parametrize("face_scale, decoded_again_at", [
    (3.0, None),  # big face: 3 photo pixels per crop pixel at 1/4 size is detail to spare
    (1.0, (975, 1300)),  # 1 pixel per crop pixel at 1/4 size: decode again at 1/2 for 2
    (0.25, (1950, 2600)),  # tiny face: only the full photo has the most detail to offer
])
def test_find_faces_decodes_a_big_jpeg_small_and_again_only_as_large_as_a_face_needs(face_scale, decoded_again_at):
    eng = _stub_engine(face_scale)
    img, faces = eng.find_faces(io.BytesIO(jpeg_bytes((2600, 1950))))
    assert eng.seen["detect"] == [(488, 650)]  # 1/4 size: the detector's 640 pixels, and no more
    assert img.shape[:2] == (decoded_again_at or (488, 650))
    # The face box is in the pixels of the picture returned.
    factor = img.shape[1] / 650
    assert faces[0].box == pytest.approx((20 * factor, 20 * factor, 112 * face_scale * factor, 112 * face_scale * factor),
                                         rel=0.01)
    assert eng.seen["embed"] == 1


def test_find_faces_decodes_small_photos_and_non_jpegs_once_in_full():
    for data, fmt in ((jpeg_bytes((1200, 900)), "JPEG"), (None, "PNG")):
        if data is None:
            buf = io.BytesIO()
            Image.new("RGB", (2600, 1950), "red").save(buf, fmt)
            data = buf.getvalue()
        eng = _stub_engine(0.25)
        img, faces = eng.find_faces(io.BytesIO(data))
        assert eng.seen["detect"] == [img.shape[:2]] and img.shape[1] in (1200, 2600)


def test_find_faces_keeps_a_reduced_jpeg_upright():
    eng = _stub_engine(3.0)
    img, _ = eng.find_faces(io.BytesIO(jpeg_bytes((2600, 1950), orientation=6)))  # camera held upright
    assert img.shape[:2] == (650, 488)
    assert img[10, 244, 2] > 200 and img[-10, 244, 0] > 200  # red half on top, blue below


def test_find_faces_rejects_non_images_and_missing_files(tmp_path):
    eng = _stub_engine(1.0)
    with pytest.raises(PhotoError):
        eng.find_faces(io.BytesIO(b"definitely not a photo"))
    with pytest.raises(PhotoError):
        eng.find_faces(tmp_path / "gone.jpg")


def test_odd_examples_finds_the_one_photo_of_someone_else():
    from facefinder.engine import odd_examples

    rng = np.random.default_rng(0)
    person, stranger = rng.normal(size=64), rng.normal(size=64)

    def photo(of, noise=0.8):
        v = of / np.linalg.norm(of) + rng.normal(size=64) * noise / 8
        return v / np.linalg.norm(v)

    same = [photo(person) for _ in range(4)]
    assert odd_examples(np.stack(same)) == []
    assert odd_examples(np.stack([same[0], photo(stranger), same[1], same[2]])) == [1]
    # Two strangers among five: both found, one after the other.
    assert odd_examples(np.stack([photo(stranger), *same[:3], photo(rng.normal(size=64))])) == [0, 4]
    # With two examples, only that they disagree.
    assert odd_examples(np.stack([same[0], photo(stranger)])) == [0, 1]
    assert odd_examples(np.stack(same[:2])) == [] and odd_examples(np.stack(same[:1])) == []
