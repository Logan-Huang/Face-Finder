"""Compare ways of matching a face to a person's example photos, on a labelled test set.

    uv run python scripts/compare_matching.py test-photos
    uv run python scripts/compare_matching.py test-photos-v2 --relative serena=venus-williams

Works on any folder laid out as scripts/make_test_photos.py makes it: answers.csv (photo, a yes/no
column per person, source, page, license), search/photo_NNNN.jpg, and reference/<person>/1.jpg ...
N.jpg (at least 3; N may differ per person). The people are read from the answers.csv header.
--relative PERSON=GROUP says a hard-negative group (source commons-hard:GROUP) is a look-alike
relative of PERSON, such as a sibling; it then gets its own columns and verdict line.

The app (engine.similarity) scores a face against the average of a person's example faceprints.
Until December 2026 it scored against the closest example instead; this is the comparison that led
to the change, kept so it can be re-run on new test sets or with new ideas. The rules:
  closest example           the old rule: similarity to the nearest of the example faceprints
  average of the examples   the app's rule: similarity to their unit-length mean
  grown average             that average, plus every library face scoring at least a bar against
                            it, averaged together (repeated for some rounds); every face is then
                            scored against the result. Headline setting: bar 0.60, one round.
A photo is found when its best face scores at least the cut-off (the app's MATCH_THRESHOLD). As in
`make_test_photos.py score`, a wrong match is any photo whose answer for that person is "no".

Per person:
  A  reference photos 1-3 (the published protocol): found / wrong at the cut-off, and found with the
     cut-off moved to allow as many wrong matches as the old rule makes, at most 1, and none
  B  more examples: random sets of k reference photos; a set with only three per person draws
     them from the library's own clear single-face photos instead, and says so
  C  where the wrong matches come from, by source
  D  how far the grown average can be pushed: bars x rounds, what it folded in, where it breaks
  E  likely label errors (a "no" photo scoring 0.60 or more) and the headline numbers without them
  F  with --relative: what also searching for the relative does, since the app gives each face to
     the person it looks most like. The relative's examples are drawn from their own photos
then a verdict across all people, worked out from the numbers.

Faceprints are worked out once with the app's own FaceEngine (4 photos at a time, about 15 minutes
per 3,000 photos on a 4-core cloud server) and kept in ~/.cache/face-finder/compare-matching/; a
photo is redone only if its file changes.

Tried in earlier experiments (with the YuNet + SFace models the app used until December 2026) and
left out, since none beat the average of the examples: averaging each faceprint with its mirror
image's (Obama 759 -> 768 found but 4 -> 5 wrong, and fewer found at 4 wrong); a looser or stricter
face detector (confidence 0.6: Kanye 12 -> 36 wrong; 0.9: Obama 759 -> 605 found); ignoring or
penalising small faces (fewer wrong matches, but fewer found than the average finds at the same
number of wrong); and adding library faces as extra examples for the closest-example rule (Kanye
12 -> 248 wrong at a 0.50 bar). With the current models the mirror-image average again made no
difference, and neither did small-face or detector-confidence gates.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from facefinder.engine import DETECT_SIDE, IMAGE_EXTENSIONS, MATCH_THRESHOLD, FaceEngine, PhotoError, load_image
from facefinder.models import MODELS

CUTOFF = MATCH_THRESHOLD
GROWN = (0.60, 1)  # bar and rounds of the grown average in the headline comparisons
BARS = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70)  # section D; Kanye drifted badly at 0.45 before
ROUNDS = (1, 2, 3)
EXAMPLE_COUNTS = (1, 3, 5, 10, 20)
# Random example sets per count in section B. Every rule is scored on the same sets; at 200 their means
# move by about a photo between runs of different sets (50 left Kanye's 3-example wrong matches 2.5 off).
DRAWS = 200
POOL_FLOOR = 0.50  # library-drawn examples must score this against the average of photos 1-3
LABEL_ERROR = 0.60  # a "no" photo matching the examples this closely is probably them, untagged
COPY = 0.90  # as in make_test_photos.py: a face this close to an example is the same photo, or a crop
CACHE = Path.home() / ".cache" / "face-finder" / "compare-matching"
WORKERS = 4
DIM = 512  # numbers in one of the app's faceprints
# Cached faceprints only hold for the same face finder: OpenCV version, detection size, models.
ENGINE_STAMP = json.dumps([cv2.__version__, DETECT_SIDE, sorted(m[2] for m in MODELS.values())])
GRID = np.arange(1001) / 1000  # every cut-off the app accepts, to 3 decimals

RULES = ("closest example (old rule)", "average of the examples (the app)",
         f"grown average ({GROWN[0]:.2f}, {GROWN[1]} round)")
FOUND, WRONG, CLEAN, HARD, REL = range(5)  # what tally() counts


# ---- faceprints, worked out once -------------------------------------------------------------

_engine: FaceEngine | None = None


def _start_worker() -> None:
    global _engine
    cv2.setNumThreads(2)  # 4 workers x 2 threads keeps a laptop busy without them fighting
    _engine = FaceEngine()


def _faces_of(path: str):
    """Boxes and faceprints of every face, exactly as the app finds them; None if unreadable."""
    try:
        faces = _engine.faces(load_image(path))
    except PhotoError:
        return None
    return (np.array([f.box for f in faces], np.float32).reshape(-1, 4),
            np.array([f.embedding for f in faces], np.float32).reshape(len(faces), DIM))


def faceprints(folder: Path, files: list[str]) -> dict:
    """{file: (boxes, faceprints), or None if unreadable}, reusing the cache for unchanged files."""
    folder = folder.resolve()
    path = CACHE / f"{folder.name}-{hashlib.sha1(str(folder).encode()).hexdigest()[:10]}.npz"
    stamps = {}
    for f in files:
        st = (folder / f).stat()
        stamps[f] = f"{st.st_size}:{st.st_mtime_ns}"
    found: dict = {}
    try:
        with np.load(path) as d:
            old = {k: d[k] for k in d.files}
        if str(old["engine"]) == ENGINE_STAMP:
            ends = np.cumsum(old["count"])
            for i, (name, stamp) in enumerate(zip(old["names"].tolist(), old["stamps"].tolist())):
                if stamps.get(name) == stamp:
                    a, b = ends[i] - old["count"][i], ends[i]
                    found[name] = (old["box"][a:b], old["emb"][a:b]) if old["readable"][i] else None
    except (OSError, KeyError, ValueError):
        pass  # no cache yet, or an unreadable one: work everything out again
    todo = [f for f in files if f not in found]
    if not todo:
        return found
    print(f"Finding the faces in {len(todo):,} photos (once: later runs reuse them)...", file=sys.stderr)
    with ProcessPoolExecutor(WORKERS, initializer=_start_worker) as pool:
        for n, (f, got) in enumerate(zip(todo, pool.map(_faces_of, [str(folder / f) for f in todo], chunksize=8)), 1):
            found[f] = got
            if n % 500 == 0:
                print(f"  {n:,} of {len(todo):,}", file=sys.stderr)
    got = [found[f] for f in files]
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, engine=ENGINE_STAMP, names=np.array(files), stamps=np.array([stamps[f] for f in files]),
        readable=np.array([g is not None for g in got]), count=np.array([0 if g is None else len(g[1]) for g in got]),
        box=np.concatenate([g[0] for g in got if g is not None] + [np.zeros((0, 4), np.float32)]),
        emb=np.concatenate([g[1] for g in got if g is not None and len(g[1])] or [np.zeros((0, DIM), np.float32)]))
    os.replace(tmp, path)  # in one step, so an interrupted run can't leave half a cache
    print(f"  saved in {path}", file=sys.stderr)
    return found


# ---- the rules being compared ----------------------------------------------------------------

class Library:
    """Every face in the search photos, in photo order, and the photo each one is in."""

    def __init__(self, photos: list[str], prints: dict):
        got = [prints.get(p) for p in photos]
        self.counts = np.array([0 if g is None else len(g[1]) for g in got])
        self.n = len(photos)
        self.emb = np.concatenate([g[1] for g in got if g is not None and len(g[1])] or [np.zeros((0, DIM), np.float32)])
        self.boxes = np.concatenate([g[0] for g in got if g is not None] + [np.zeros((0, 4), np.float32)])
        self.owner = np.repeat(np.arange(self.n), self.counts)
        self.has_face = self.counts > 0
        self.starts = (np.cumsum(self.counts) - self.counts)[self.has_face]

    def best(self, face_scores: np.ndarray) -> np.ndarray:
        """Each photo's best face score; -1 where no face was found, so it is never a match."""
        out = np.full(self.n, -1.0)
        if len(face_scores):
            out[self.has_face] = np.maximum.reduceat(face_scores, self.starts)
        return out


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def closest(lib: Library, refs: np.ndarray) -> np.ndarray:
    return (lib.emb @ refs.T).max(axis=1)


def average(lib: Library, refs: np.ndarray) -> np.ndarray:
    return lib.emb @ unit(refs.mean(axis=0))


def grown(lib: Library, refs: np.ndarray, bar: float, rounds: int, usable: np.ndarray | None = None):
    """Average the examples, fold in the library faces scoring at least `bar` against that average,
    and repeat `rounds` times (each round chooses afresh against the latest average). Returns every
    face's score against the final average, and which faces were folded into it."""
    template = unit(refs.mean(axis=0))
    chosen = np.zeros(len(lib.emb), bool)
    for _ in range(rounds):
        chosen = lib.emb @ template >= bar
        if usable is not None:
            chosen &= usable
        template = unit(refs.sum(axis=0) + lib.emb[chosen].sum(axis=0))
    return lib.emb @ template, chosen


def three_rules(lib: Library, refs: np.ndarray, usable: np.ndarray | None = None) -> list[np.ndarray]:
    """Photo scores under each rule in RULES."""
    return [lib.best(closest(lib, refs)), lib.best(average(lib, refs)), lib.best(grown(lib, refs, *GROWN, usable)[0])]


# ---- counting --------------------------------------------------------------------------------

@dataclass
class Person:
    name: str
    yes: np.ndarray  # per search photo: answered "yes" for this person
    refs: np.ndarray  # faceprint of each usable reference photo, in number order
    ref_files: list[str]
    hard: np.ndarray  # per search photo: from a hard-negative group
    relative: str | None  # the look-alike relative's group, if named
    rel: np.ndarray  # per search photo: from that group
    likely: np.ndarray | None = None  # "no" photos scoring >= LABEL_ERROR: probably them, untagged
    likely_score: np.ndarray | None = None


def tally(p: Person, photo_scores: np.ndarray, counted: np.ndarray | None = None) -> np.ndarray:
    """At the cut-off: found, wrong, wrong not counting likely label errors, wrong from hard
    negatives, wrong from the relative. `counted` leaves photos out of the test altogether."""
    hit = photo_scores >= CUTOFF
    if counted is not None:
        hit &= counted
    wrong = hit & ~p.yes
    return np.array([(hit & p.yes).sum(), wrong.sum(), (wrong & ~p.likely).sum(), (wrong & p.hard).sum(),
                     (wrong & p.rel).sum()])


def tuned(photo_scores: np.ndarray, yes: np.ndarray, max_wrong: int):
    """(photos found, cut-off) at the lowest cut-off that makes at most `max_wrong` wrong matches."""
    pos, neg = np.sort(photo_scores[yes]), np.sort(photo_scores[~yes])
    ok = len(neg) - np.searchsorted(neg, GRID) <= max_wrong  # wrong matches only fall as the cut-off rises
    if not ok.any():
        return 0, None
    t = GRID[np.argmax(ok)]
    return len(pos) - int(np.searchsorted(pos, t)), t


def table(rows: list[list], left: int = 1, indent: str = "  ") -> None:
    """Rows (the first is the header) as aligned columns; the first `left` columns align left."""
    rows = [[str(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print(indent + "  ".join(c.ljust(w) if i < left else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths))).rstrip())


def spread(values: np.ndarray) -> str:
    """Mean of the draws, with the lowest and highest."""
    return f"{values.mean():.1f} ({values.min():g}-{values.max():g})" if len(values) > 1 else f"{values[0]:g}"


def section_a(lib: Library, p: Person, scores: list[np.ndarray]):
    """Each rule's tally at the cut-off, and the photos it finds at the old rule's number of wrong matches."""
    res = [tally(p, s) for s in scores]
    allow = sorted({int(res[0][WRONG]), 1, 0}, reverse=True)
    print(f"\nA. Reference photos {', '.join(Path(f).name for f in p.ref_files[:3])} as the examples (the published protocol)")
    print(f"   Found and wrong at the cut-off {CUTOFF:.2f}; then the photos found if the cut-off were moved to allow")
    print(f"   at most as many wrong matches as the old rule makes ({res[0][WRONG]}), at most 1, and none (cut-off in brackets).")
    rows = [["rule", "found", "wrong", *(f"<= {m} wrong" if m else "0 wrong" for m in allow)]]
    for name, s, r in zip(RULES, scores, res):
        cells = []
        for m in allow:
            n, t = tuned(s, p.yes, m)
            cells.append(f"{n:,} ({t:.3f})" if t is not None else "-")
        rows.append([name, f"{r[FOUND]:,}", r[WRONG], *cells])
    table(rows)
    return res, [tuned(s, p.yes, int(res[0][WRONG]))[0] for s in scores]


def section_b(lib: Library, p: Person, draws: int):
    """Mean results per rule for the most examples tried, and how they were drawn."""
    n = len(p.refs)
    rel_col = [p.relative.split(":", 1)[1]] if p.relative else []
    rows = [["examples", "sets", "rule", "found", "wrong", "w/o label errors", "hard negatives", *rel_col]]
    most = None
    if n > 3:
        print(f"\nB. More examples: sets of k of the {n} reference photos (every possible set when there are at most")
        print(f"   {draws}, else {draws} random ones). Mean over the sets, with the lowest and highest in brackets.")
        for k in sorted({k for k in EXAMPLE_COUNTS if k <= n} | {n}):
            if math.comb(n, k) <= draws:
                sets = [list(c) for c in itertools.combinations(range(n), k)]
            else:
                sets = [np.random.default_rng(seed).choice(n, k, replace=False) for seed in range(draws)]
            res = np.array([[tally(p, s) for s in three_rules(lib, p.refs[idx])] for idx in sets])
            most = (k, "reference photos", res.mean(axis=0))
            add_b_rows(rows, k, len(sets), res, p)
    else:
        # Only three independent examples: as in the earlier experiment, draw examples from the library's
        # own clear photos of the person instead - the only face in a photo labelled as them, and
        # plainly them (scoring >= POOL_FLOOR against the average of photos 1-3). Each drawn photo is
        # taken out of the library: it is neither counted nor folded into a grown average.
        sure = average(lib, p.refs[:3])
        pool = [f for f in range(len(lib.emb)) if lib.counts[lib.owner[f]] == 1 and p.yes[lib.owner[f]]
                and sure[f] >= POOL_FLOOR]
        print(f"\nB. More examples, DRAWN FROM THE LIBRARY: this set has only {n} reference photos of {p.name}, so k examples")
        print(f"   are drawn from the {len(pool)} photos where they are the only face, labelled as them and scoring at least")
        print(f"   {POOL_FLOOR:.2f} against the average of photos 1-3 (so drawn examples already look like those). Each drawn")
        print("   photo leaves the library, so 'found' falls as k grows: compare the rules within one k, not across k.")
        print(f"   {draws} random sets per k; mean, with the lowest and highest in brackets.")
        for k in EXAMPLE_COUNTS:
            if k > len(pool):
                print(f"  (not enough photos to draw {k})")
                continue
            res = []
            for seed in range(draws):
                chosen = np.random.default_rng(seed).choice(pool, k, replace=False)
                counted = np.ones(lib.n, bool)
                counted[lib.owner[chosen]] = False
                res.append([tally(p, s, counted) for s in three_rules(lib, lib.emb[chosen], counted[lib.owner])])
            res = np.array(res)
            most = (k, "drawn from the library", res.mean(axis=0))
            add_b_rows(rows, k, draws, res, p)
    table(rows, left=3)
    return most


def add_b_rows(rows: list, k: int, sets: int, res: np.ndarray, p: Person) -> None:
    for i, name in enumerate(RULES):
        r = res[:, i]
        rows.append([k if i == 0 else "", sets if i == 0 else "", name, spread(r[:, FOUND]), spread(r[:, WRONG]),
                     f"{r[:, CLEAN].mean():.1f}", f"{r[:, HARD].mean():.1f}",
                     *([f"{r[:, REL].mean():.1f}"] if p.relative else [])])


def section_c(p: Person, groups: list[str], scores: list[np.ndarray]) -> None:
    print(f"\nC. Where the wrong matches come from (reference photos 1-3, cut-off {CUTOFF:.2f}): photos matched, by source")
    hits = [(s >= CUTOFF) & ~p.yes for s in scores]
    no = Counter(g for g, y in zip(groups, p.yes) if not y)
    order = sorted(no, key=lambda g: (not g.startswith("commons-hard:"), g))
    rows = [["source", "photos", "closest", "average", "grown"]]
    for g in order:
        mask = np.array([x == g for x in groups])
        mark = "  <- look-alike relative" if g == p.relative else ""
        rows.append([g + mark, f"{no[g]:,}", *((h & mask).sum() for h in hits)])
    rows.append(["all", f"{sum(no.values()):,}", *(h.sum() for h in hits)])
    table(rows)
    if p.relative:
        n = int(p.rel.sum())
        print(f"  Look-alike relative {p.relative.split(':', 1)[1]}: of {n} photos, matched by closest example "
              f"{(hits[0] & p.rel).sum()}, average {(hits[1] & p.rel).sum()}, grown average {(hits[2] & p.rel).sum()}.")


def section_d(lib: Library, p: Person, old_clean: int) -> dict:
    rel = p.relative.split(":", 1)[1] if p.relative else None
    print(f"\nD. How far the grown average can be pushed (reference photos 1-3, cut-off {CUTOFF:.2f}). Columns:")
    print("   folded       library faces averaged in by the last round")
    print("   'no' photos  of those, faces from photos NOT labelled as them; of which 'label err.' come from likely")
    print("                label errors (section E: probably them after all), 'hard neg.' from hard negatives"
          + (f" and\n                '{rel}' from the look-alike relative" if rel else ""))
    print("   2nd face     faces from photos labelled as them that aren't the photo's best match: someone beside them")
    print("                (a relative in a photo of both lands here, not under 'no' photos) or them twice, on a screen")
    print(f"   vs old rule  'ok' = no more wrong matches than the old rule ({old_clean}), not counting likely label errors")
    rows = [["bar", "rounds", "folded", "'no' photos", "label err.", "hard neg.", *([rel] if rel else []), "2nd face",
             "found", "wrong", "w/o label err.", "vs old rule"]]
    holds = {}
    for bar in BARS:
        for r in ROUNDS:
            s, chosen = grown(lib, p.refs[:3], bar, r)
            photos = lib.owner[chosen]
            best = lib.best(s)
            res = tally(p, best)
            holds[bar, r] = res[CLEAN] <= old_clean
            no = ~p.yes[photos]
            second = p.yes[photos] & (s[chosen] < best[photos])
            rows.append([f"{bar:.2f}", r, len(photos), no.sum(), (no & p.likely[photos]).sum(), (no & p.hard[photos]).sum(),
                         *([(no & p.rel[photos]).sum()] if rel else []), second.sum(), res[FOUND], res[WRONG], res[CLEAN],
                         "ok" if holds[bar, r] else "MORE WRONG"])
    table(rows, left=0)
    for r in ROUNDS:
        bad = [f"{bar:.2f}" for bar in BARS if not holds[bar, r]]
        print(f"  {r} round{'s' if r > 1 else ''}: " + (f"more wrong matches than the old rule at bar {', '.join(bad)}" if bad
                                                    else "no bar tried makes more wrong matches than the old rule"))
    return holds


def section_e(p: Person, rows: list[dict], res: list[np.ndarray]) -> None:
    idx = np.flatnonzero(p.likely)
    idx = idx[np.argsort(-p.likely_score[idx])]
    print(f"\nE. Likely label errors: photos answered 'no' for {p.name} whose best face scores {LABEL_ERROR:.2f} or more")
    print("   against reference photos 1-3 (closest example or their average, whichever is higher). Faces this close are")
    print("   almost always the same person, so these are probably untagged photos of them - but check by eye.")
    if not len(idx):
        top = np.flatnonzero(~p.yes)[np.argmax(p.likely_score[~p.yes])]
        print(f"  none: the highest-scoring 'no' photo is {rows[top]['photo']} at {p.likely_score[top]:.3f} "
              f"({rows[top]['source']})")
        return
    table([["photo", "score", "source", "page"]] + [[rows[i]["photo"], f"{p.likely_score[i]:.3f}", rows[i]["source"],
                                                     rows[i]["page"]] for i in idx], left=4)
    hard = int(p.hard[idx].sum())
    if hard:
        print(f"  Hard negatives among these: {hard}. A look-alike relative scoring this high would land here too, so")
        print("  check those by eye before trusting the numbers without them.")
    print(f"  Headline numbers with and without these {len(idx)} photos:")
    table([["rule", "found", "wrong", "wrong without them"]] + [[n, f"{r[FOUND]:,}", r[WRONG], r[CLEAN]]
                                                                 for n, r in zip(RULES, res)], indent="    ")


def verdict(people: list[Person], a: dict, eq: dict, b: dict, d: dict) -> None:
    def judge(pairs, higher_is_better, same_within=0.5):
        """'better / same / worse': on how many people the rule beat, matched or lost to the old one."""
        out = Counter()
        for new, old in pairs:
            out["same" if abs(new - old) < same_within else "better" if (new > old) == higher_is_better else "worse"] += 1
        return f"{out['better']} / {out['same']} / {out['worse']}"

    names = [p.name for p in people]
    rel = [p.name for p in people if p.relative]
    print(f"\n{'=' * 100}\nVERDICT, worked out from the numbers above, over {len(people)} people ({', '.join(names)}).")
    print("Each cell: for how many of them the rule did better / the same / worse than the old closest-example rule,")
    print(f"at the cut-off {CUTOFF:.2f}. Better = more photos found or fewer wrong matches"
          + (f"; for a look-alike relative, fewer of\ntheir photos matched (counted over the {len(rel)} people with one named)."
             if rel else "."))
    header = ["", "found", "found at equal wrong", "wrong", "w/o label errors", *(["relative's photos"] if rel else [])]
    rows = [header, ["Reference photos 1-3", *[""] * (len(header) - 1)]]
    for i in (1, 2):
        rows.append([f"  {RULES[i]}", judge([(a[n][i][FOUND], a[n][0][FOUND]) for n in names], True),
                     judge([(eq[n][i], eq[n][0]) for n in names], True),
                     judge([(a[n][i][WRONG], a[n][0][WRONG]) for n in names], False),
                     judge([(a[n][i][CLEAN], a[n][0][CLEAN]) for n in names], False),
                     *([judge([(a[n][i][REL], a[n][0][REL]) for n in rel], False)] if rel else [])])
    with_b = [n for n in names if b.get(n)]
    if with_b:
        rows.append(["Most examples tried (means)", *[""] * (len(header) - 1)])
        for i in (1, 2):
            rows.append([f"  {RULES[i]}", judge([(b[n][2][i][FOUND], b[n][2][0][FOUND]) for n in with_b], True, 1), "",
                         judge([(b[n][2][i][WRONG], b[n][2][0][WRONG]) for n in with_b], False, 1),
                         judge([(b[n][2][i][CLEAN], b[n][2][0][CLEAN]) for n in with_b], False, 1),
                         *([judge([(b[n][2][i][REL], b[n][2][0][REL]) for n in rel if n in with_b], False, 1)] if rel else [])])
    print()
    table(rows, left=1)
    print("'Found at equal wrong': photos found with the cut-off moved so the rule makes no more wrong matches than")
    print(f"the old rule does at {CUTOFF:.2f} (section A).")
    if with_b:
        print("'Most examples tried' (section B; 'same' there means within one photo): "
              + ", ".join(f"{n} {b[n][0]} {b[n][1]}" for n in with_b) + ".")
    print("\nGrown average: bars at which it makes no more wrong matches than the old rule for EVERY person (reference")
    print("photos 1-3, not counting likely label errors):")
    for r in ROUNDS:
        safe = [f"{bar:.2f}" for bar in BARS if all(d[n][bar, r] for n in names)]
        tried = ", ".join(f"{x:.2f}" for x in BARS)
        print(f"  {r} round{'s' if r > 1 else ' '}: {', '.join(safe) if safe else 'none of ' + tried}")


def section_f(lib: Library, p: Person, draws: int) -> None:
    """Search for the look-alike relative too: a face then counts for whichever of the two it looks
    more like, as on the page. The relative's examples come from their own photos (largest face),
    and those photos leave the test for that draw."""
    rel = p.relative.split(":", 1)[1]
    mine = average(lib, p.refs[:3])
    alone = lib.best(mine) >= CUTOFF
    pool = np.flatnonzero(p.rel & lib.has_face)
    first = np.cumsum(lib.counts) - lib.counts
    largest = {}
    print(f"\nF. Also searching for {rel} (reference photos 1-3 of {p.name}, the app's rule, cut-off {CUTOFF:.2f}).")
    print(f"   Their examples are k of their own {len(pool)} photos with a face, left out of that draw's count; mean of")
    print(f"   {draws} draws. 'alone' is the search for {p.name} only, counted over the same photos.")
    rows = [["their examples", "found", "found alone", "wrong", "wrong alone", f"{rel} matched", "matched alone", "of"]]
    for k in (1, 3, 5):
        if k >= len(pool):
            continue
        out = []
        for seed in range(draws):
            picked = np.random.default_rng(seed).choice(pool, k, replace=False)
            for i in picked:
                if i not in largest:
                    boxes = lib.boxes[first[i]:first[i] + lib.counts[i]]
                    largest[i] = first[i] + int(np.argmax(boxes[:, 2] * boxes[:, 3]))
            theirs = lib.emb @ unit(lib.emb[[largest[i] for i in picked]].mean(axis=0))
            hit = lib.best(np.where(mine >= theirs, mine, -1.0)) >= CUTOFF  # the relative's faces don't count
            kept = np.ones(lib.n, bool)
            kept[picked] = False
            out.append([(hit & p.yes).sum(), (alone & p.yes).sum(), (hit & ~p.yes & kept).sum(), (alone & ~p.yes & kept).sum(),
                        (hit & p.rel & kept).sum(), (alone & p.rel & kept).sum()])
        rows.append([k, *(f"{v:.1f}" for v in np.mean(out, axis=0)), int(p.rel.sum()) - k])
    table(rows, left=0)


# ---- main ------------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Compare face-matching rules on a labelled test set.")
    parser.add_argument("folder", type=Path, help="a test set laid out like test-photos/")
    parser.add_argument("--relative", action="append", default=[], metavar="PERSON=GROUP",
                        help="a hard-negative group that is a look-alike relative of PERSON, e.g. serena=venus-williams")
    parser.add_argument("--draws", type=int, default=DRAWS, help=f"random example sets per count in section B ({DRAWS})")
    args = parser.parse_args()
    folder: Path = args.folder
    if not (folder / "answers.csv").is_file():
        sys.exit(f"No answers.csv in {folder}: point this at a test set laid out like test-photos/.")
    with (folder / "answers.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        header, rows = reader.fieldnames or [], list(reader)
    if header[:1] != ["photo"] or "source" not in header:
        sys.exit(f"{folder / 'answers.csv'} should have the columns photo, <one per person>, source, page, license")
    people = header[1:header.index("source")]
    ref_files = {}
    for person in people:
        files = sorted((f for f in (folder / "reference" / person).glob("*")
                        if f.stem.isdigit() and f.suffix.lower() in IMAGE_EXTENSIONS), key=lambda f: int(f.stem))
        if len(files) < 3:
            sys.exit(f"{folder / 'reference' / person} needs at least three example photos, 1.jpg 2.jpg 3.jpg")
        ref_files[person] = [str(f.relative_to(folder)) for f in files]
    groups = ["lfw (other people)" if r["source"].startswith("lfw") else r["source"] for r in rows]
    hard_groups = sorted({g for g in groups if g.startswith("commons-hard:")})
    relatives = {}
    for item in args.relative:
        person, _, group = item.partition("=")
        group = group if group.startswith("commons-hard:") else "commons-hard:" + group
        if person not in people or group not in hard_groups:
            sys.exit(f"--relative {item}: use PERSON=GROUP, PERSON one of {', '.join(people)}, GROUP one of "
                     + (", ".join(g.split(":", 1)[1] for g in hard_groups) or "(this set has no hard negatives)"))
        relatives[person] = group

    search = [f"search/{r['photo']}" for r in rows]
    missing = {f for f in search if not (folder / f).is_file()}
    prints = faceprints(folder, [f for fs in ref_files.values() for f in fs] + [f for f in search if f not in missing])
    lib = Library(search, prints)
    unreadable = sum(1 for f in search if f not in missing and prints[f] is None)

    print(f"Test set {folder}: {len(rows):,} photos to search, {len(lib.emb):,} faces found in them. Cut-off {CUTOFF:.2f}.")
    print(f"People: {', '.join(f'{p} ({len(ref_files[p])} reference photos)' for p in people)}.")
    if missing or unreadable:
        print(f"Warning: of the photos listed in answers.csv, {len(missing)} are missing and {unreadable} couldn't be read;"
              " they count as not found.")
    if hard_groups:
        print("Hard-negative groups: " + ", ".join(g.split(":", 1)[1] for g in hard_groups) + "."
              + ("" if relatives else "\n(Name a look-alike relative with --relative PERSON=GROUP to give it its own columns.)"))
    for person, group in relatives.items():
        print(f"Look-alike relative of {person}: {group.split(':', 1)[1]}.")

    is_hard = np.array([g.startswith("commons-hard:") for g in groups])
    a, eq, b, d, done = {}, {}, {}, {}, []
    for person in people:
        yes = np.array([r[person] == "yes" for r in rows])
        faceless = [f for f in ref_files[person] if prints.get(f) is None or not len(prints[f][1])]
        used = [f for f in ref_files[person] if f not in faceless]
        print(f"\n{'=' * 100}\n{person.upper()}: {int(yes.sum()):,} photos with them, {int((~yes).sum()):,} without; "
              f"{len(used)} reference photos")
        for f in faceless:
            print(f"  Warning: {f} has no face the app can find; it is left out.")
        if len(used) < 3:
            print("  Skipped: fewer than three reference photos with a face.")
            continue
        # Each reference photo's largest face, as the app takes it.
        refs = np.stack([prints[f][1][np.argmax(prints[f][0][:, 2] * prints[f][0][:, 3])] for f in used])
        p = Person(person, yes, refs, used, is_hard, relatives.get(person),
                   np.array([g == relatives.get(person) for g in groups]))
        scores = three_rules(lib, p.refs[:3])
        p.likely_score = np.maximum(scores[0], scores[1])
        p.likely = ~p.yes & (p.likely_score >= LABEL_ERROR)
        faceless_photos = int((p.yes & ~lib.has_face).sum())
        print(f"  {faceless_photos} of their photos have no face the detector finds, so no rule can find them.")
        copies = np.flatnonzero(lib.best(closest(lib, p.refs)) >= COPY)
        if len(copies):
            print(f"  Warning: {len(copies)} search photos look like copies of a reference photo (a face scoring "
                  f"{COPY:.2f}+): {', '.join(rows[i]['photo'] for i in copies)}")
        a[person], eq[person] = section_a(lib, p, scores)
        b[person] = section_b(lib, p, args.draws)
        section_c(p, groups, scores)
        d[person] = section_d(lib, p, int(a[person][0][CLEAN]))
        section_e(p, rows, a[person])
        if p.relative:
            section_f(lib, p, args.draws)
        done.append(p)
    if done:
        verdict(done, a, eq, b, d)


if __name__ == "__main__":
    main()
