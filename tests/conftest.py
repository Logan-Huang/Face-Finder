from types import SimpleNamespace

import numpy as np
import pytest

from facefinder import engine


class FakeRawpy:
    """Stands in for rawpy: one pretend RAW file with a preview (or none), a flip code and a developed size."""

    ThumbFormat = SimpleNamespace(JPEG="jpeg", BITMAP="bitmap")

    def __init__(self, preview=None, flip=0, developed=(60, 80), color=(255, 0, 0)):
        self.preview, self.flip, self.developed, self.color = preview, flip, developed, color
        self.opened, self.postprocess_calls = [], []

    def imread(self, source):
        self.opened.append(source)
        return _FakeRaw(self)


class _FakeRaw:
    def __init__(self, owner):
        self._owner = owner
        self.sizes = SimpleNamespace(flip=owner.flip)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_thumb(self):
        if self._owner.preview is None:
            raise RuntimeError("no thumbnail")
        return SimpleNamespace(format=FakeRawpy.ThumbFormat.JPEG, data=self._owner.preview)

    def postprocess(self, **kwargs):
        self._owner.postprocess_calls.append(kwargs)
        h, w = self._owner.developed
        return np.full((h, w, 3), self._owner.color, np.uint8)  # RGB


@pytest.fixture
def fake_rawpy(monkeypatch):
    """Install a pretend rawpy: call it with the pretend file's details, get back the fake to inspect."""

    def install(**kwargs):
        fake = FakeRawpy(**kwargs)
        monkeypatch.setattr(engine, "rawpy", fake)
        return fake

    return install
