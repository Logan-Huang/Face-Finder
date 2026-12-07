import io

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


def test_one_odd_example_does_not_make_a_match_on_its_own():
    """Three examples agree and a fourth is someone else's face (a wrong photo in the folder, say).

    A stranger identical to the odd one would score 1.0 if the closest example counted. Against
    the average they stay under the cut-off, and a face like the other three still matches.
    """
    refs = np.stack([_face(v).embedding for v in ([1, 0, 0], [1, 0.1, 0], [1, 0, 0.1], [0, 1, 0])])
    stranger, person = similarity([_face([0, 1, 0]), _face([1, 0.05, 0.05])], refs)
    assert stranger == pytest.approx(0.345, abs=0.001)
    assert stranger < MATCH_THRESHOLD < person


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
