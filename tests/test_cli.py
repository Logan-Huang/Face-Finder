import csv
import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from facefinder import cli
from facefinder.engine import Face, load_image


class FakeEngine:
    """A photo's colour decides whose 'face' it holds: red is the target person, green someone else."""

    def faces(self, img):
        b, g, r = (int(c) for c in img[0, 0])
        if r > 200:
            return [Face((10, 10, 20, 20), 0.99, np.array([1, 0], np.float32))]
        if g > 200:
            return [Face((0, 0, 5, 5), 0.99, np.array([0, 1], np.float32))]
        return []

    def find_faces(self, source, name=None):
        img = load_image(source, name)
        return img, self.faces(img)


def _jpeg(color, size=(32, 24)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def fake_engine(monkeypatch):
    monkeypatch.setattr(cli, "FaceEngine", FakeEngine)


def _run(tmp_path, *args):
    (tmp_path / "ref.jpg").write_bytes(_jpeg("red"))
    return cli.main(["find", "--ref", str(tmp_path / "ref.jpg"), *map(str, args)])


def _make_zip(path, files):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_zip_input_skips_junk_and_labels_members(tmp_path, capsys):
    z = tmp_path / "trip.zip"
    _make_zip(z, {
        "a/red.jpg": _jpeg("red"), "a/b/green.jpg": _jpeg("lime"), "blue.png": _jpeg("blue"),
        "__MACOSX/a/._red.jpg": b"junk", ".hidden/red.jpg": _jpeg("red"), "a/notes.txt": b"hi",
        "a/": b"",
    })
    assert _run(tmp_path, z, "--csv", tmp_path / "out.csv") == 0
    out = capsys.readouterr()
    assert f"{z}/a/red.jpg" in out.out and "green" not in out.out
    assert "1 of 3 photo(s)" in out.err
    assert {r["photo"]: r["result"] for r in _rows(tmp_path / "out.csv")} == {
        f"{z}/a/red.jpg": "match", f"{z}/a/b/green.jpg": "no match", f"{z}/blue.png": "no match"}


def test_zip_inside_searched_folder(tmp_path, capsys):
    folder = tmp_path / "photos"
    (folder / "sub").mkdir(parents=True)
    _make_zip(folder / "sub" / "deep.zip", {"x.jpg": _jpeg("red")})
    _make_zip(folder / "top.zip", {"y.jpg": _jpeg("red")})
    (folder / "loose.jpg").write_bytes(_jpeg("red"))
    _run(tmp_path, folder)
    assert capsys.readouterr().out.count("MATCH") == 2
    _run(tmp_path, folder, "-r")
    assert capsys.readouterr().out.count("MATCH") == 3


def test_copy_to_from_zip_is_byte_identical_and_unique(tmp_path):
    red = _jpeg("red")
    z = tmp_path / "p.zip"
    _make_zip(z, {"one/a.jpg": red, "two/a.jpg": red + b"\0"})
    dest = tmp_path / "found"
    _run(tmp_path, z, "--copy-to", dest)
    assert sorted(p.name for p in dest.iterdir()) == ["a.jpg", "a_1.jpg"]
    assert (dest / "a.jpg").read_bytes() == red


def test_copy_to_regular_file(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    (folder / "me.jpg").write_bytes(_jpeg("red"))
    _run(tmp_path, folder, "--copy-to", tmp_path / "found")
    assert (tmp_path / "found" / "me.jpg").exists()


def test_resume_skips_done_and_appends_without_second_header(tmp_path, capsys):
    folder = tmp_path / "photos"
    folder.mkdir()
    (folder / "a.jpg").write_bytes(_jpeg("red"))
    (folder / "b.jpg").write_bytes(_jpeg("lime"))
    csv_path = tmp_path / "out.csv"
    _run(tmp_path, folder, "--csv", csv_path)
    (folder / "c.jpg").write_bytes(_jpeg("red"))
    capsys.readouterr()
    assert _run(tmp_path, folder, "--csv", csv_path, "--resume") == 0
    out = capsys.readouterr()
    assert "Resuming: 2 photo(s) already done" in out.err
    assert out.out.count("MATCH") == 1 and "c.jpg" in out.out
    assert [r["photo"].rsplit("/", 1)[1] for r in _rows(csv_path)] == ["a.jpg", "b.jpg", "c.jpg"]
    assert csv_path.read_text().count("photo,result") == 1


def test_resume_retries_photos_that_could_not_be_read(tmp_path, capsys):
    folder = tmp_path / "photos"
    folder.mkdir()
    (folder / "a.jpg").write_bytes(_jpeg("red"))
    (folder / "b.jpg").write_bytes(b"not reachable right now")  # e.g. a network drive dropped
    csv_path = tmp_path / "out.csv"
    _run(tmp_path, folder, "--csv", csv_path)
    assert {r["photo"].rsplit("/", 1)[1]: r["result"] for r in _rows(csv_path)} == {"a.jpg": "match", "b.jpg": "error"}

    (folder / "b.jpg").write_bytes(_jpeg("red"))  # the drive is back
    with csv_path.open("a") as f:
        f.write(f"{folder / 'c.jpg'},ma")  # a row cut off when the last run was interrupted
    (folder / "c.jpg").write_bytes(_jpeg("lime"))
    capsys.readouterr()
    assert _run(tmp_path, folder, "--csv", csv_path, "--resume") == 0
    out = capsys.readouterr()
    assert "Resuming: 1 photo(s) already done, trying 2 again that couldn't be read last time" in out.err
    assert "b.jpg" in out.out and "a.jpg" not in out.out  # only the retried photo is reported anew
    rows = {r["photo"].rsplit("/", 1)[1]: r["result"] for r in _rows(csv_path)}
    assert rows == {"a.jpg": "match", "b.jpg": "match", "c.jpg": "no match"}
    assert len(_rows(csv_path)) == 3 and csv_path.read_text().count("photo,result") == 1


def test_resume_requires_csv(tmp_path, capsys):
    assert _run(tmp_path, tmp_path, "--resume") == 2
    assert "--resume needs --csv" in capsys.readouterr().err


def test_corrupt_zip_does_not_abort(tmp_path, capsys):
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"this is not a zip")
    good = tmp_path / "good.jpg"
    good.write_bytes(_jpeg("red"))
    assert _run(tmp_path, bad, good) == 0
    out = capsys.readouterr()
    assert "bad.zip" in out.err and "good.jpg" in out.out


def test_encrypted_member_is_reported(tmp_path, capsys):
    z = tmp_path / "p.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("secret.jpg", _jpeg("red"))
        zf.getinfo("secret.jpg").flag_bits |= 0x1  # recorded in the central directory on close
        zf.writestr("ok.jpg", _jpeg("red"))
    assert _run(tmp_path, z, "--csv", tmp_path / "out.csv") == 0
    rows = {r["photo"].rsplit("/", 1)[1]: r for r in _rows(tmp_path / "out.csv")}
    assert rows["secret.jpg"]["result"] == "error" and rows["secret.jpg"]["error"] == "password-protected"
    assert rows["ok.jpg"]["result"] == "match"


def test_ctrl_c_stops_cleanly(tmp_path, capsys, monkeypatch):
    folder = tmp_path / "photos"
    folder.mkdir()
    for n in "abc":
        (folder / f"{n}.jpg").write_bytes(_jpeg("red"))

    class Interrupting(FakeEngine):
        def find_faces(self, source, name=None):
            if str(source).endswith("b.jpg"):  # stop during the 2nd photo
                raise KeyboardInterrupt
            return super().find_faces(source, name)

    monkeypatch.setattr(cli, "FaceEngine", Interrupting)
    assert _run(tmp_path, folder, "--csv", tmp_path / "out.csv") == 130
    err = capsys.readouterr().err
    assert "Stopped after 1 of 3 photos." in err and "--resume" in err
    assert len(_rows(tmp_path / "out.csv")) == 1


def test_raw_photos_in_a_zip_and_as_reference_are_recognised_by_name(tmp_path, capsys, fake_rawpy):
    fake = fake_rawpy(preview=None, developed=(24, 32), color=(255, 0, 0))  # every RAW develops to a red picture
    z = tmp_path / "shoot.zip"
    _make_zip(z, {"day1/IMG_1.CR2": b"raw bytes", "day1/IMG_2.jpg": _jpeg("lime"), "notes.xmp": b"x"})
    (tmp_path / "ref.CR2").write_bytes(b"raw bytes")
    assert cli.main(["find", "--ref", str(tmp_path / "ref.CR2"), str(z)]) == 0
    out = capsys.readouterr()
    assert f"{z}/day1/IMG_1.CR2" in out.out and "IMG_2" not in out.out
    assert "1 of 2 photo(s)" in out.err
    assert len(fake.opened) == 2  # the reference, and the zip member (read from memory, so a stream)
    assert isinstance(fake.opened[0], str) and not isinstance(fake.opened[1], str)


def test_photos_analysed_at_once_still_report_in_order(tmp_path, monkeypatch):
    import threading
    import time

    folder = tmp_path / "photos"
    folder.mkdir()
    for n, color in zip("abcde", ("red", "lime", "red", "blue", "red")):
        (folder / f"{n}.jpg").write_bytes(_jpeg(color))
    running, most = set(), [0]
    lock = threading.Lock()

    class Slow(FakeEngine):
        def find_faces(self, source, name=None):
            with lock:
                running.add(source)
                most[0] = max(most[0], len(running))
            time.sleep(0.15 if str(source).endswith("a.jpg") else 0.02)  # the first photo finishes last
            with lock:
                running.discard(source)
            return super().find_faces(source, name)

    monkeypatch.setattr(cli, "FaceEngine", Slow)
    assert _run(tmp_path, folder, "--csv", tmp_path / "out.csv") == 0
    rows = _rows(tmp_path / "out.csv")
    assert [r["photo"].rsplit("/", 1)[-1] for r in rows] == ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"]
    assert [r["result"] for r in rows] == ["match", "no match", "match", "no match", "match"]
    assert most[0] == cli.SCAN_THREADS


def test_copy_from_zip_keeps_its_date_after_the_next_zip_is_opened(tmp_path):
    import os
    import time

    first, second = tmp_path / "1.zip", tmp_path / "2.zip"
    with zipfile.ZipFile(first, "w") as zf:
        zf.writestr(zipfile.ZipInfo("old.jpg", date_time=(2001, 2, 3, 4, 5, 6)), _jpeg("red"))
    with zipfile.ZipFile(second, "w") as zf:
        zf.writestr(zipfile.ZipInfo("new.jpg", date_time=(2020, 1, 1, 0, 0, 0)), _jpeg("red"))
    _run(tmp_path, first, second, "--copy-to", tmp_path / "found")
    copied = os.path.getmtime(tmp_path / "found" / "old.jpg")
    assert time.localtime(copied)[:6] == (2001, 2, 3, 4, 5, 6)


def test_a_reference_unlike_the_others_is_pointed_out(tmp_path, capsys, monkeypatch):
    class Faces(FakeEngine):
        def faces(self, img):  # red: the person, from three slightly different angles; green: someone else
            b, g, r = (int(c) for c in img[0, 0])
            v = [1, 0.1 * (b // 60), 0] if r > 200 else [0, 0, 1]
            return [Face((0, 0, 9, 9), 0.99, np.array(v, np.float32) / np.linalg.norm(v))]

    monkeypatch.setattr(cli, "FaceEngine", Faces)
    refs = []
    for n, color in enumerate(((255, 0, 0), (255, 0, 70), (255, 0, 130), (0, 255, 0))):
        refs += ["--ref", str(tmp_path / f"r{n}.jpg")]
        (tmp_path / f"r{n}.jpg").write_bytes(_jpeg(color))
    (tmp_path / "photos").mkdir()
    assert cli.main(["find", *refs, str(tmp_path / "photos")]) == 1  # nothing to search; the note comes first
    err = capsys.readouterr().err
    assert f"reference {tmp_path / 'r3.jpg'} doesn't look like the other reference photos" in err
    assert "r0.jpg" not in err and "r1.jpg" not in err and "r2.jpg" not in err
