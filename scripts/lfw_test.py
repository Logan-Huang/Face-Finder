"""Strangers and look-alike relatives on all of Labeled Faces in the Wild, with the app's own engine.

    uv run --with pyarrow python scripts/lfw_test.py

Labeled Faces in the Wild (LFW) is 13,233 news photos of 5,749 people, each photo centred on the
person it is labelled with. It is the same download `make_test_photos.py fetch` uses (190 MB from
Hugging Face, kept in ~/.cache/face-finder/test-photos/); here every photo of it is used. The face
nearest the centre of each photo is taken as the labelled person's.

It prints:
  1  How often two photos of different people score at or above each cut-off (every pair of
     different people's faces, about 87 million), and how often two photos of the same person do.
     The first is the chance that one stranger's face in your library matches; the second is
     roughly the share of one person's photos found from a single example.
  2  A search in the style of NIST's 1:N face recognition test (FRTE 1:N): the first photo of
     each of the 1,680 people with several photos is the "gallery"; each of their other photos is
     searched for in it, and so is the one photo of each of the 4,069 people with only one. It
     reports how often the right person isn't the top candidate (rank-1 miss), and how often they
     aren't found once the cut-off is set so that 0.3% of the people who aren't in the gallery
     match someone (FNIR at FPIR 0.003, NIST's headline number).
  3  Look-alike relatives: the target's first 3 photos are the examples (as in the app), their other
     photos should match, and none of the relative's should. Then with the relative added as a
     second person, as the README suggests, so each face goes to whichever of the two it is more
     like.

Faceprints are worked out once and cached, as in compare_matching.py.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_matching import faceprints  # noqa: E402
from make_test_photos import CACHE, LFW_PARQUET, get  # noqa: E402

from facefinder.engine import MATCH_THRESHOLD, THRESHOLD_RANGE  # noqa: E402

FOLDER = CACHE / "lfw-all"
RELATIVES = [("Serena_Williams", "Venus_Williams"), ("Venus_Williams", "Serena_Williams"),
             ("George_W_Bush", "George_HW_Bush"), ("George_HW_Bush", "George_W_Bush"),
             ("George_W_Bush", "Jeb_Bush")]


def unpack() -> list[str]:
    """Every LFW photo as <folder>/<person>/<file>.jpg; returns their paths relative to it."""
    if not FOLDER.exists():
        import pyarrow.parquet as pq

        parquet = CACHE / "lfw.parquet"
        if not parquet.exists():
            print("Downloading Labeled Faces in the Wild from Hugging Face (190 MB)...", file=sys.stderr)
            CACHE.mkdir(parents=True, exist_ok=True)
            parquet.write_bytes(get(LFW_PARQUET, deadline=None))
        part = FOLDER.with_name(FOLDER.name + ".part")
        for row in pq.read_table(parquet, columns=["filename", "image"]).to_pylist():
            name = row["filename"].rsplit("/", 1)[-1]
            (part / name.rsplit("_", 1)[0]).mkdir(parents=True, exist_ok=True)
            (part / name.rsplit("_", 1)[0] / name).write_bytes(row["image"]["bytes"])
        part.rename(FOLDER)
    return sorted(str(p.relative_to(FOLDER)) for p in FOLDER.glob("*/*.jpg"))


def centre_faces(files: list[str]) -> dict[str, np.ndarray]:
    """{file: faceprint of the face nearest the photo's centre}, for photos with a face."""
    import cv2

    out = {}
    for f, got in faceprints(FOLDER, files).items():
        if got is None or not len(got[0]):
            continue
        boxes, emb = got
        h, w = cv2.imread(str(FOLDER / f)).shape[:2]
        centres = boxes[:, :2] + boxes[:, 2:] / 2
        out[f] = emb[int(np.argmin(((centres - (w / 2, h / 2)) ** 2).sum(1)))]
    return out


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def main() -> None:
    files = unpack()
    emb = centre_faces(files)
    print(f"{len(emb):,} of {len(files):,} photos have a face; cut-off {MATCH_THRESHOLD}")
    by = defaultdict(list)
    for f in sorted(emb):
        by[f.split("/")[0]].append(f)
    names = sorted(emb)
    E = np.stack([emb[f] for f in names]).astype(np.float32)
    who = np.array([f.split("/")[0] for f in names])

    # 1  every pair, in chunks
    lo, hi = THRESHOLD_RANGE
    cutoffs = sorted({round(lo + 0.05 * i, 2) for i in range(round((hi - lo) / 0.05) + 1)} | {MATCH_THRESHOLD})
    diff = np.zeros(len(cutoffs), np.int64)
    same = np.zeros(len(cutoffs), np.int64)
    n_diff = n_same = 0
    top = []
    for i in range(0, len(E), 1000):
        S = E[i:i + 1000] @ E.T
        rows = np.arange(i, min(i + 1000, len(E)))
        upper = np.arange(len(E))[None, :] > rows[:, None]  # each pair once
        mate = who[rows][:, None] == who[None, :]
        d, s = S[upper & ~mate], S[upper & mate]
        n_diff += d.size
        n_same += s.size
        for k, t in enumerate(cutoffs):
            diff[k] += int((d >= t).sum())
            same[k] += int((s >= t).sum())
        top.append(np.sort(d)[-20:])
    print(f"\n1  Pairs of photos: {n_diff:,} of different people, {n_same:,} of the same person")
    print(f"{'cut-off':>8} {'different people matching':>28} {'same person matching':>22}")
    for k, t in enumerate(cutoffs):
        rate = f"1 in {n_diff / diff[k]:,.0f}" if diff[k] else "none"
        mark = "  <- default" if t == MATCH_THRESHOLD else ""
        print(f"{t:>8.2f} {diff[k]:>12,} ({rate:>13}) {same[k] / n_same:>21.1%}{mark}")
    print(f"Highest scores of different people: {np.round(np.sort(np.concatenate(top))[::-1][:5], 3).tolist()}")

    # 2  NIST-style open-set search
    gallery = [p for p, fs in by.items() if len(fs) >= 2]
    G = np.stack([emb[by[p][0]] for p in gallery])
    mated = [(f, g) for g, p in enumerate(gallery) for f in by[p][1:]]
    M = np.stack([emb[f] for f, _ in mated]) @ G.T
    truth = np.array([g for _, g in mated])
    N = (np.stack([emb[fs[0]] for fs in by.values() if len(fs) == 1]) @ G.T).max(1)
    rank1 = M.argmax(1) == truth
    mate_s = M[np.arange(len(M)), truth]
    print(f"\n2  NIST-style search: gallery of {len(gallery):,} people, {len(mated):,} searches for them, "
          f"{len(N):,} for people not in it")
    print(f"   right person not the top candidate (rank-1 miss): {1 - rank1.mean():.2%}")
    for fpir in (0.01, 0.003):
        t = np.sort(N)[::-1][int(len(N) * fpir)]
        print(f"   cut-off {t:.3f} lets {fpir:.1%} of outsiders match someone; "
              f"then {1 - (rank1 & (mate_s > t)).mean():.2%} of searches miss (FNIR)")
    print(f"   at the default cut-off {MATCH_THRESHOLD}: {(N >= MATCH_THRESHOLD).mean():.2%} of outsiders match "
          f"someone, {1 - (rank1 & (mate_s >= MATCH_THRESHOLD)).mean():.2%} of searches miss")

    # 3  look-alike relatives
    print(f"\n3  Look-alike relatives, examples = the target's first 3 photos, cut-off {MATCH_THRESHOLD}")
    print(f"{'target':<16} {'relative':<16} {'own found':>10} {'relative matched':>17} "
          f"{'with the relative as a second person':>38}")
    for a, b in RELATIVES:
        ta = unit(np.mean([emb[f] for f in by[a][:3]], 0))
        tb = unit(np.mean([emb[f] for f in by[b][:3]], 0))
        own = np.array([emb[f] for f in by[a][3:]])
        rel = np.array([emb[f] for f in by[b][3:]])  # not the relative's own examples
        found = own @ ta >= MATCH_THRESHOLD
        matched = rel @ ta >= MATCH_THRESHOLD
        found2 = found & (own @ ta >= own @ tb)
        matched2 = matched & (rel @ ta >= rel @ tb)
        print(f"{a:<16} {b:<16} {found.sum():>4}/{len(own):<5} {matched.sum():>8}/{len(rel):<8} "
              f"{'own ' + str(found2.sum()) + ', relative ' + str(matched2.sum()):>38}")


if __name__ == "__main__":
    main()
