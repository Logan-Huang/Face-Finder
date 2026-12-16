import io
import json
import re
import zipfile

import numpy as np
import pytest
from PIL import Image

from facefinder.engine import IMAGE_EXTENSIONS, Face, PhotoError, load_image
from facefinder.web import _FaceMemory, _Remembered, create_app


class FakeEngine:
    """Stands in for the real models: a photo's colour decides whose 'face' it holds."""

    def faces(self, img):
        b, g, r = (int(c) for c in img[0, 0])
        if r > 200 and g > 200 and b > 200:
            raise PhotoError("face detection failed on this image")
        if r > 200:
            return [Face((10, 10, 20, 20), 0.99, np.array([1, 0], np.float32))]
        if g > 200:
            return [Face((0, 0, 5, 5), 0.99, np.array([0, 1], np.float32)),
                    Face((20, 5, 30, 30), 0.99, np.array([0.6, 0.8], np.float32))]
        return []

    def find_faces(self, source, name=None):
        img = load_image(source, name)
        return img, self.faces(img)


def _jpeg(color, size=(64, 48)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    buf.seek(0)
    return buf


def _client():
    return create_app(FakeEngine()).test_client()


def test_reference_offers_every_face_largest_first_and_reports_problems():
    resp = _client().post("/api/reference", data={"files": [
        (_jpeg("red"), "me.jpg"), (_jpeg("lime"), "group.jpg"), (_jpeg("blue"), "nobody.jpg"),
        (io.BytesIO(b"junk"), "broken.jpg"), (_jpeg("white"), "weird.jpg"),
    ]}).get_json()
    me, group = resp["refs"]
    assert [me["name"], group["name"]] == ["me.jpg", "group.jpg"]
    assert me["faces"][0]["box"] == [10 / 64, 10 / 48, 20 / 64, 20 / 48]
    assert me["faces"][0]["embedding"] == [1.0, 0.0]
    assert me["aspect"] == 64 / 48 and me["thumb"].startswith("data:image/jpeg;base64,")
    # Both faces of the group photo are offered, largest first, each with a close-up to click on.
    assert [f["embedding"] for f in group["faces"]] == [[0.6000000238418579, 0.800000011920929], [0.0, 1.0]]
    assert all(f["crop"].startswith("data:image/jpeg;base64,") for f in group["faces"])
    assert resp["errors"] == [
        "nobody.jpg: no face found",
        "broken.jpg: not a readable image (UnidentifiedImageError)",
        "weird.jpg: face detection failed on this image",
    ]


def test_scan_scores_every_face_against_every_person():
    client = _client()
    people = json.dumps([[[1.0, 0.0]], [[0.0, 1.0]]])  # person 1 looks like "red", person 2 like the small "lime" face
    hit = client.post("/api/scan", data={"file": (_jpeg("red"), "a.jpg"), "people": people}).get_json()
    assert hit["faces"][0]["scores"] == [1.0, 0.0]
    group = client.post("/api/scan", data={"file": (_jpeg("lime"), "b.jpg"), "people": people}).get_json()
    # Faceprints are kept at half precision, so scores can be off in the fourth decimal.
    assert [f["scores"] for f in group["faces"]] == [[0.0, 1.0], pytest.approx([0.6, 0.8], abs=1e-3)]
    empty = client.post("/api/scan", data={"file": (_jpeg("blue"), "c.jpg"), "people": people}).get_json()
    assert empty["faces"] == []
    bad = client.post("/api/scan", data={"file": (io.BytesIO(b"x"), "d.jpg"), "people": people}).get_json()
    assert "error" in bad
    failed = client.post("/api/scan", data={"file": (_jpeg("white"), "e.jpg"), "people": people}).get_json()
    assert failed["error"] == "face detection failed on this image"


def test_rejects_requests_addressed_to_other_hostnames():
    client = _client()
    assert client.get("/", headers={"Host": "127.0.0.1:8765"}).status_code == 200
    assert client.get("/", headers={"Host": "attacker.example:8765"}).status_code == 403


def test_zip_bundles_files_with_unique_names():
    resp = _client().post("/api/zip", data={"files": [
        (io.BytesIO(b"one"), "trip/IMG_1.jpg"), (io.BytesIO(b"two"), "party/IMG_1.jpg"),
    ]})
    assert resp.mimetype == "application/zip"
    with zipfile.ZipFile(io.BytesIO(resp.data)) as z:
        assert z.namelist() == ["IMG_1.jpg", "IMG_1_1.jpg"]
        assert z.read("IMG_1_1.jpg") == b"two"


def test_page_is_self_contained():
    html = _client().get("/").get_data(as_text=True)
    assert "Face Finder" in html
    assert "http://" not in html and "https://" not in html  # no CDNs, fonts or trackers


def test_page_accepts_the_same_photo_types_as_the_engine():
    # The page decides what counts as a photo before anything reaches the server, so a type missing
    # from its list is silently left out (this is how .CR2 files used to be skipped).
    html = _client().get("/").get_data(as_text=True)
    listed = re.search(r'const PHOTO_TYPES = "([^"]+)"', html).group(1).split()
    assert {"." + ext for ext in listed} == IMAGE_EXTENSIONS


def test_thumb_is_small_upright_jpeg():
    img = Image.new("RGB", (1200, 800), "red")
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    buf.seek(0)
    client = _client()
    resp = client.post("/api/thumb", data={"file": (buf, "big.jpg")})
    assert resp.mimetype == "image/jpeg"
    assert Image.open(io.BytesIO(resp.data)).size == (320, 480)  # rotated upright, longest side 480
    bad = client.post("/api/thumb", data={"file": (io.BytesIO(b"x"), "bad.jpg")})
    assert bad.status_code == 422


def test_scan_results_carry_no_thumbnail():
    people = json.dumps([[[1.0, 0.0]]])
    resp = _client().post("/api/scan", data={"file": (_jpeg("red"), "a.jpg"), "people": people}).get_json()
    assert "thumb" not in resp


def test_zip_puts_each_person_in_their_own_folder():
    resp = _client().post("/api/zip", data={
        "files": [(io.BytesIO(b"a"), "IMG_1.jpg"), (io.BytesIO(b"b"), "IMG_1.jpg"), (io.BytesIO(b"c"), "IMG_2.jpg")],
        "folders": ["Kanye", "Obama", "../../etc"],
    })
    with zipfile.ZipFile(io.BytesIO(resp.data)) as z:
        assert z.namelist() == ["Kanye/IMG_1.jpg", "Obama/IMG_1.jpg", "etc/IMG_2.jpg"]
        assert z.read("Obama/IMG_1.jpg") == b"b"


def test_raw_photos_work_in_reference_scan_and_thumb(fake_rawpy):
    fake = fake_rawpy(preview=None, developed=(48, 64), color=(255, 0, 0))  # develops to a red picture
    client = _client()
    ref = client.post("/api/reference", data={"files": [(io.BytesIO(b"raw"), "me.CR2")]}).get_json()
    assert ref["errors"] == [] and ref["refs"][0]["aspect"] == 64 / 48
    people = json.dumps([[[1.0, 0.0]]])
    scan = client.post("/api/scan", data={"file": (io.BytesIO(b"raw"), "a.NEF"), "people": people}).get_json()
    assert scan["faces"][0]["scores"] == [1.0]
    thumb = client.post("/api/thumb", data={"file": (io.BytesIO(b"raw"), "a.ARW"), "size": "64"})
    assert thumb.mimetype == "image/jpeg" and Image.open(io.BytesIO(thumb.data)).size == (64, 48)
    assert len(fake.opened) == 3
    assert client.post("/api/thumb", data={"file": (io.BytesIO(b"raw"), "a.jpg")}).status_code == 422  # jpg name: not RAW


def _big_jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (3000, 2000), "red").save(buf, "JPEG")
    return buf.getvalue()


def test_thumb_size_is_clamped_and_defaults_to_480():
    client, data = _client(), _big_jpeg()

    def longest(size):
        form = {"file": (io.BytesIO(data), "big.jpg")}
        if size is not None:
            form["size"] = size
        return max(Image.open(io.BytesIO(client.post("/api/thumb", data=form).data)).size)

    assert [longest(s) for s in (None, "1600", "160", "10", "-5", "5000", "abc", "", "nan", "inf", "700.9")] == [
        480, 1600, 160, 64, 64, 2048, 480, 480, 480, 480, 700]


def _scan(client, color, people, key=None, name="a.jpg"):
    form = {"file": (_jpeg(color), name), "people": json.dumps(people)}
    if key is not None:
        form["key"] = key
    return client.post("/api/scan", data=form).get_json()


def _rescore(client, keys, people):
    return client.post("/api/rescore", json={"keys": keys, "people": people}).get_json()["results"]


def test_rescore_gives_what_a_fresh_scan_would_for_new_people():
    client = _client()
    first = [[[1.0, 0.0]]]
    for color, key in (("red", "k-red"), ("lime", "k-lime"), ("blue", "k-blue")):
        assert "key" not in _scan(client, color, first, key)  # the scan's answer keeps its format
    new_people = [[[0.0, 1.0]], [[1.0, 0.0], [0.6, 0.8]]]  # a different cast, two people now
    results = _rescore(client, ["k-red", "k-lime", "k-blue"], new_people)
    for color, key in (("red", "k-red"), ("lime", "k-lime"), ("blue", "k-blue")):
        fresh = _scan(client, color, new_people)
        fresh.pop("name")
        assert results[key] == fresh
    assert results["k-blue"]["faces"] == []
    # The second person's two examples blend into one faceprint, (0.8944, 0.4472), and each face is
    # scored against that rather than against the closer example.
    assert [f["scores"] for f in results["k-lime"]["faces"]] == [
        [1.0, 0.4472], pytest.approx([0.8, 0.8944], abs=1e-3)]


def test_rescore_omits_unknown_keys_and_unreadable_photos():
    client = _client()
    people = [[[1.0, 0.0]]]
    _scan(client, "red", people, "good")
    assert _scan(client, "white", people, "failed")["error"]  # the engine fails on white photos
    assert "error" in client.post("/api/scan", data={
        "file": (io.BytesIO(b"x"), "d.jpg"), "people": json.dumps(people), "key": "junk"}).get_json()
    _scan(client, "blue", people, "empty")  # no faces is still a successful read
    _scan(client, "red", people)  # no key: not remembered
    results = _rescore(client, ["good", "failed", "junk", "empty", "never-seen", 7], people)
    assert set(results) == {"good", "empty"}
    assert results["empty"]["faces"] == [] and results["good"]["faces"][0]["scores"] == [1.0]


def test_rescore_rejects_malformed_bodies():
    client = _client()
    assert client.post("/api/rescore", data="nope").status_code == 400
    assert client.post("/api/rescore", json={"keys": "k", "people": []}).status_code == 400
    assert client.post("/api/rescore", json={"keys": []}).status_code == 400
    assert client.post("/api/rescore", json={"keys": [], "people": 5}).status_code == 400
    assert client.post("/api/rescore", json={"keys": [], "people": []}).get_json() == {"results": {}}


def test_face_memory_drops_oldest_first_when_full():
    memory = _FaceMemory(limit=2)
    for key in ("a", "b", "c"):
        memory.put(key, _Remembered(1.0, [], []))
    assert memory.get("a") is None and memory.get("b") and memory.get("c")
    memory.put("b", _Remembered(2.0, [], []))  # re-remembering makes it the newest
    memory.put("d", _Remembered(1.0, [], []))
    assert memory.get("c") is None and memory.get("b").aspect == 2.0 and memory.get("d")
