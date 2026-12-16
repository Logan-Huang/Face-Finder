"""Get or build a labelled test set for measuring Face Finder's accuracy, then score runs against it.

    uv run --with pyarrow python scripts/make_test_photos.py fetch      # the published set, ~700 MB
    # or: ... build test-photos-v2   to make the five-person set from Wikimedia Commons (~3 GB of downloads, slow)
    for who in obama kanye; do
      uv run facefinder find test-photos/search --csv results_$who.csv \\
          --ref test-photos/reference/$who/1.jpg --ref test-photos/reference/$who/2.jpg \\
          --ref test-photos/reference/$who/3.jpg
    done
    uv run --with pyarrow python scripts/make_test_photos.py score obama=results_obama.csv kanye=results_kanye.csv

build, bundle and score use test-photos/ unless a folder (relative to the repo) follows the command,
as in `score test-photos-v2 serena=results_serena.csv`. build replaces the folder it writes, so give it
a new one: test-photos/ holds the published set, whose numbers the README quotes. fetch always gets
the published set, into test-photos/.

Two sets exist. The published one (test-photos/, 3,171 photos) has two target people, Barack Obama and
Kanye West, with 3 reference photos each. test-photos-v2 is what `build` makes now: five targets
(adding Serena Williams, Prince William and Taylor Swift), two of them with a look-alike sibling among
the hard photos, and up to 20 reference photos each. Both are laid out the same way (git ignores them):
  reference/<person>/1.jpg 2.jpg ...     clear photos of each target person, used as the examples.
                                           1-3 are the faces most photos agree on (the published
                                           protocol uses these three); 4-20 are extras, for testing
                                           what more examples do (see "Photos 4-20" in build)
  reference/credits.csv                  Commons page and license of each reference photo
  search/       shuffled photos named photo_0001.jpg..., so names don't give the answer away:
                  up to 1,000 Wikimedia Commons photos per target person (tagged "depicts: <person>";
                    a photo tagged with several targets counts for each of them)
                  1,300 photos of other people from Labeled Faces in the Wild (2002-2004 news photos)
                  ~100 "hard" photos each of Michelle Obama, Joe Biden, Kim Kardashian and Jay-Z, and up
                    to 300 of Venus Williams and Prince Harry, that aren't tagged with any target and whose
                    description doesn't mention one. The siblings' are only photos with exactly one face,
                    so a target standing beside them can't be scored as a wrong match.
                  (Kanye has few "depicts" tags, so his are topped up from Commons' "Kanye West" category
                    tree, counting only photos whose caption names him: the tree also holds e.g. sneakers.)
  answers.csv   photo, one yes/no column per target person, source, page, license

Labels come from Commons' "depicts" tags and captions, so a few are imperfect (e.g. a person far away
or facing away). A photo whose caption names a target it isn't tagged with is left out, since they
may be in it. Reference photos must be captioned as that person alone, since a caption like
"Kanye West and Jay-Z performing" over one visible face could be either. Copies of any reference
photo are left out so the test can't be won by duplicates.
To add a person, add one line to TARGETS (or HARD_NEGATIVES); the answers.csv columns follow.

`fetch` downloads the published set: its Wikimedia photos (with CREDITS.csv: author, license and
source of each) come from a GitHub release, and the face-dataset photos from Hugging Face, since
their news-agency owners never licensed re-hosting them. `bundle` makes such a release zip from a
freshly built set, named after its folder.

`score` prints one table per person. A "wrong match" there is any photo whose answer for that person
is "no" (so a Kanye photo matched as Obama counts against Obama), followed by where those came from.
"""

from __future__ import annotations

import csv
import html
import http.client
import io
import json
import random
import re
import shutil
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "test-photos"  # the published set; build, bundle and score can be pointed elsewhere
CACHE = Path.home() / ".cache" / "face-finder" / "test-photos"
USER_AGENT = "FaceFinderTestSet/0.1 (https://github.com/Logan-Huang/Face-Finder)"
COMMONS = "https://commons.wikimedia.org/w/api.php"
LFW_PARQUET = "https://huggingface.co/datasets/bitmind/lfw/resolve/main/data/train-00000-of-00001.parquet"
# The Wikimedia photos of a published test set, with credits, attached to a GitHub release. The
# face-dataset photos aren't in it (their news-agency owners never licensed re-hosting); `fetch`
# gets those from Hugging Face instead.
BUNDLE_NAME = "face-finder-test-photos.zip"
BUNDLE_URL = f"https://github.com/Logan-Huang/Face-Finder/releases/download/test-photos-v1/{BUNDLE_NAME}"

# One line per person: key -> (Wikidata id, max photos, regex for a title/description that may mean
# they're in it, regex for LFW people whose photos may show them, extra Commons search that also
# finds photos of them).
# Wikidata ids checked with wbsearchentities + wbgetentities (label, "human", and each sibling pair
# listing the other as sibling). Few Kanye photos have a "depicts" tag (~70), so his are topped up
# from the "Kanye West" category tree; the others have enough tagged photos (William's tree is
# mostly wedding crowds and flags, so it isn't used).
# The description regexes are broad on purpose: a match only ever drops a photo (a hard photo, or a
# photo of another target that would wrongly say "no" for them). William's must not match
# "Williams" (Venus) or "Prince Harry of Wales"; "prince of wales" was Charles until September 2022.
TARGETS = {
    "obama": ("Q76", 1000, r"barack|president obama|presidente obama|obamas", r"obama", ""),
    "kanye": ("Q15935", 1000, r"kanye|kanyé", r"kanye", 'deepcategory:"Kanye West"'),
    "serena": ("Q11459", 1000, r"serena|sister|hermanas|s(?:oe|œ)urs|schwestern|sorelle",
               r"serena|venus|oracene", ""),
    "william": ("Q36812", 1000, r"william\b|guillermo|guillaume|prince(?:ss|s)? (?:and princess )?of wales|"
                r"of cambridge|cambridges|duke of cornwall|rothesay|\bkate\b|catherine|\bprinces\b|brother|"
                r"royal family", r"prince_william|prince_harry|prince_charles|princess_diana|camilla|"
                r"queen_elizabeth|prince_edward|princess_anne", ""),
    "taylor": ("Q26876", 1000, r"swift", r"swift", ""),
}
# People who look/sound similar or appear alongside the targets:
# key -> (Wikidata id, photos wanted, only photos with exactly one face). Siblings need that last
# one: a photo tagged only "Prince Harry" may still show William beside him, and the tool would be
# right to match him.
HARD_NEGATIVES = {
    "michelle-obama": ("Q13133", 100, False),
    "joe-biden": ("Q6279", 100, False),
    "kim-kardashian": ("Q186304", 100, False),
    "jay-z": ("Q62766", 100, False),
    "venus-williams": ("Q11578", 300, True),
    "prince-harry": ("Q152316", 300, True),
}
OLD_HARD_FOLDER = {"michelle-obama", "joe-biden"}  # earlier downloads live in cache/hard
N_OTHER = 1300
# Things tagged "depicts Obama" that aren't photos of him.
NOT_A_PHOTO = re.compile(
    r"wax|tussaud|mural|poster|painting|drawing|caricature|statue|sculpture|signature|cartoon|logo|costume|"
    r"impersonat|mask|sticker|button|graffiti|doll|figurine|cake|\bart\b|artwork|illustration|sketch|banner|"
    r"billboard|mosaic|stamp|coin|tattoo|puppet|toy|lego|effigy|cutout|cardboard|mannequin|screenshot|"
    r"magazine|cover|t-shirt|mug|collage|montage|composite|bust|portrait of .* by|\.svg|\.png|\.gif|\.tif",
    re.I,
)
# A caption naming someone else too ("Kanye West and Jay-Z performing"): with one visible face, it
# could be either of them, so such photos are never used as examples. Includes the people most
# often beside the newer targets, and "and"/"with" in other languages.
NAMES_SOMEONE_ELSE = re.compile(
    r"&|\+|\band\b|\bwith\b|\bfeat|\bft\.|\bjoin|jay-?z|kardashian|biden|michelle|"
    r"venus|sister|harry|brother|\bkate\b|catherine|duchess|princess|\bqueen\b|\bking\b|charles|meghan|"
    r"family|\by\b|\be\b|\bet\b|\bund\b|\bcon\b|\bmit\b|\bavec\b", re.I)
DUPLICATE = 0.9  # similarity above this to a reference means it's the same photo (or a crop of it)
MAX_REFS = 20  # reference photos per person: 1-3 as published, the rest for testing more examples
random.seed(42)


def get(url: str, tries: int = 5, deadline: float | None = 60) -> bytes:
    """Fetch a URL, retrying errors after a pause. `deadline` (seconds) limits each attempt as a
    whole: some Wikimedia requests (thumbnails and API calls alike, about one in ten on a bad day)
    hang for a quarter of an hour in a way socket timeouts don't catch, while a second try usually
    comes straight back. None for big files that legitimately take long."""
    for attempt in range(tries):
        try:
            if deadline:
                return get_within(url, deadline)
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except Exception as exc:
            if attempt == tries - 1:
                raise
            # When Wikimedia is busy (429/503) it says how long to wait; otherwise back off exponentially.
            wait = getattr(exc, "headers", None) and exc.headers.get("Retry-After", "")
            time.sleep(min(int(wait), 120) if wait and wait.isdigit() else 2 ** attempt)


def get_within(url: str, deadline: float) -> bytes:
    """One GET that gives up after `deadline` seconds by shutting its socket, wherever it's stuck."""
    parts = urllib.parse.urlsplit(url)
    conn = (http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection)(
        parts.netloc, timeout=60)
    expired = threading.Event()
    sockets = []  # kept here too: conn lets go of its socket once a response says it will close

    def give_up():
        expired.set()
        for sock in (conn.sock, *sockets):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass  # not connected yet (connecting has its own timeout), or already closed

    timer = threading.Timer(deadline, give_up)
    timer.start()
    try:
        conn.connect()
        sockets.append(conn.sock)
        conn.request("GET", parts.path + (f"?{parts.query}" if parts.query else ""),
                     headers={"User-Agent": USER_AGENT})
        resp = conn.getresponse()
        if resp.status in (301, 302, 303, 307, 308) and resp.getheader("Location"):
            return get_within(urllib.parse.urljoin(url, resp.getheader("Location")), deadline)
        if resp.status != 200:
            raise urllib.error.HTTPError(url, resp.status, resp.reason, resp.headers, None)
        data = resp.read()
        if expired.is_set():  # cut off part-way: never keep a truncated photo
            raise TimeoutError
        return data
    except Exception as exc:
        if expired.is_set():
            raise TimeoutError(f"no complete answer within {deadline}s") from exc
        raise
    finally:
        timer.cancel()
        conn.close()


def commons(**params) -> dict:
    return json.loads(get(COMMONS + "?" + urllib.parse.urlencode({"format": "json", **params})))


def search_commons(query: str, limit: int) -> list[str]:
    titles, offset = [], 0
    while len(titles) < limit:
        for attempt in range(5):  # the API sometimes answers with an error (rate limits) instead of results
            data = commons(action="query", list="search", srsearch=query, srnamespace=6, srlimit=500, sroffset=offset)
            if "query" in data:
                break
            time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"Commons search failed: {data}")
        titles += [r["title"] for r in data["query"]["search"]]
        if "continue" not in data:
            break
        offset = data["continue"]["sroffset"]
    return titles


def image_info(titles: list[str]) -> list[dict]:
    """Thumbnail URL (1280 px wide) and credit for each JPEG file title."""
    infos = []
    for i in range(0, len(titles), 50):
        data = commons(action="query", titles="|".join(titles[i:i + 50]), prop="imageinfo",
                       iiprop="url|mime|size|extmetadata",
                       iiextmetadatafilter="LicenseShortName|ImageDescription|DateTimeOriginal", iiurlwidth=1280)
        for page in data["query"]["pages"].values():
            info = (page.get("imageinfo") or [None])[0]
            if not info or info["mime"] != "image/jpeg" or info["width"] < 640 or info["height"] < 480:
                continue
            meta = info.get("extmetadata", {})
            infos.append({
                "title": page["title"],
                "url": info.get("thumburl") or info["url"],
                "page": info["descriptionurl"],
                "license": meta.get("LicenseShortName", {}).get("value", ""),
                "description": meta.get("ImageDescription", {}).get("value", ""),
                "date": meta.get("DateTimeOriginal", {}).get("value", ""),
            })
    return infos


def occasions(info: dict) -> set[str]:
    """What Commons says about when a photo was taken: its day, if known, and its title without
    numbers, which mostly count the photos of one shoot. Photos sharing either are one occasion."""
    title = re.sub(r"\(.*?\)|\.\w+$", " ", info["title"].removeprefix("File:").lower())
    words = [w for w in re.findall(r"[^\W_]+", title) if not re.search(r"\d", w) or re.fullmatch(r"(19|20)\d\d", w)]
    found = {"title:" + " ".join(words)}
    if day := re.search(r"((?:19|20)\d\d)[-:](\d\d)[-:](\d\d)", info.get("date", "")):
        found.add("day:" + "-".join(day.groups()))
    return found


def download_all(infos: list[dict], folder: Path) -> list[tuple[dict, Path]]:
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(info):
        path = folder / (re.sub(r"[^\w.-]+", "_", info["title"].removeprefix("File:"))[:120])
        if not path.exists():
            try:
                path.write_bytes(get(info["url"], deadline=30))  # photos normally take a second or two
            except Exception:
                return None
        return info, path

    with ThreadPoolExecutor(4) as pool:  # be gentle with Wikimedia
        return [r for r in pool.map(fetch, infos) if r]


def tagged_titles(include: str, exclude: list[str] = ()) -> list[str]:
    query = f"haswbstatement:P180={include} " + "".join(f"-haswbstatement:P180={q} " for q in exclude) + "filetype:bitmap"
    return [t for t in search_commons(query, 3000) if not NOT_A_PHOTO.search(t)]


def build(out: Path) -> None:
    if out.exists() and any(out.iterdir()) and not (out / "answers.csv").exists():
        sys.exit(f"{out} isn't a test set, so it won't be replaced. Choose a new folder.")
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import pyarrow.parquet as pq

    from facefinder.engine import FaceEngine, PhotoError, load_image, similarity

    engine = FaceEngine()
    cache: dict[Path, list | None] = {}

    def faces_of(path):
        if path not in cache:
            try:
                cache[path] = engine.faces(load_image(path))
            except PhotoError:
                cache[path] = None
        return cache[path]

    qids = {k: v[0] for k, v in TARGETS.items()}
    mentions = re.compile("|".join(v[2] for v in TARGETS.values()), re.I)

    # Commons photos of each target person; a photo tagged with several gets every label.
    tags: dict[str, set[str]] = {}
    candidates: dict[str, list[tuple[dict, Path]]] = {}
    depicts: dict[str, set[str]] = {}
    for key, (qid, want, _, _, extra) in TARGETS.items():
        print(f"Finding photos of {key} on Wikimedia Commons...")
        tags[key] = set(tagged_titles(qid))
        depicts[key] = set(tags[key])
        n_tagged = len(tags[key])
        if extra:
            tags[key] |= {t for t in search_commons(extra + " filetype:bitmap", 3000) if not NOT_A_PHOTO.search(t)}
        titles = sorted(tags[key])
        random.shuffle(titles)
        candidates[key] = download_all(image_info(titles[: int(want * 1.6)]), CACHE / key)
        print(f"  {n_tagged} tagged, {len(tags[key])} with the extra search, downloaded {len(candidates[key])} candidates")

    all_tagged = set().union(*tags.values())
    text = lambda info: info["title"] + " " + re.sub(r"<[^>]+>", " ", info.get("description", ""))
    names = {k: re.compile(v[2], re.I) for k, v in TARGETS.items()}

    def people_in(info) -> set[str] | None:
        """Who's in a photo: a "depicts" tag counts; being in a category only counts if the caption
        names them too. None if the label is unsure: it was found for someone the caption doesn't
        name, or the caption names another target (untagged, they may be in it: William and Taylor
        Swift on one stage would otherwise say "no" for her)."""
        who = {k for k in TARGETS if info["title"] in depicts[k]
               or (info["title"] in tags[k] and names[k].search(text(info)))}
        unsure = {k for k in TARGETS if info["title"] in tags[k] or names[k].search(text(info))} - who
        return None if unsure else who

    # References: clear solo shots (one large face) of the person most of these photos agree on.
    # Requiring agreement guards against a mis-tagged photo of someone else becoming an example.
    def solo_shots(key, pairs):
        """Photos with exactly one face: (info, path, face width, confidence, embedding)"""
        solo = []
        for info, path in pairs:
            if sum(info["title"] in tags[k] for k in TARGETS) > 1:
                continue  # tagged with more than one target: not a safe example
            if people_in(info) != {key} or NAMES_SOMEONE_ELSE.search(text(info)):
                continue  # the caption doesn't say it's just them
            faces = faces_of(path)
            if faces and len(faces) == 1 and faces[0].confidence >= 0.8:
                solo.append((info, path, faces[0].box[2], faces[0].confidence, faces[0].embedding))
        return solo

    refs: dict[str, list[tuple[dict, Path]]] = {}
    ref_vecs: dict[str, np.ndarray] = {}
    for key in TARGETS:
        solo = solo_shots(key, candidates[key][:500])
        if len(solo) < 3:
            sys.exit(f"Couldn't find 3 clear photos of {key} to use as references.")
        vecs = np.stack([x[4] for x in solo])
        sims = vecs @ vecs.T
        support = (sims > 0.5).sum(axis=1)  # how many other solo photos agree it's the same person
        chosen: list[int] = []
        # Prefer large, confident faces; relax only if a person has too few (e.g. mostly stage shots).
        for min_width, min_conf in ((150, 0.9), (100, 0.9), (70, 0.85), (0, 0.8)):
            chosen = []
            for i in np.argsort(-support):
                if solo[i][2] < min_width or solo[i][3] < min_conf or support[i] < 5:
                    continue
                if all(0.5 < sims[i, j] < DUPLICATE for j in chosen):  # same person, but a different photo
                    chosen.append(int(i))
                if len(chosen) == 3:
                    break
            if len(chosen) == 3:
                print(f"  {key}: reference faces at least {min_width}px wide, confidence {min_conf}")
                break
        if len(chosen) < 3:
            sys.exit(f"Couldn't find 3 clear photos of {key} to use as references.")
        refs[key] = [(solo[i][0], solo[i][1]) for i in chosen]
        first = np.stack([solo[i][4] for i in chosen])
        print(f"  {key} references:", "; ".join(info["title"] for info, _ in refs[key]))

        # Photos 4-20, for testing what more examples do. Someone's folder of examples isn't the 20
        # most typical faces, so these are taken in random order from clear solo shots among all the
        # candidates, keeping each one that is
        #   - plainly the same person: the app would match it (similarity 0.40 or more) from each of
        #     photos 1-3 (asking every pair of 20 to agree above 0.5, as 1-3 do, would leave only
        #     near-identical faces);
        #   - a clear face: at least 100 px wide, detector confidence 0.9 or more;
        #   - from an occasion none of the chosen photos come from: another day, and another title
        #     once its numbers are dropped ("Taylor Swift 2 - 2019 by Glenn Francis" and "... 3 - ..."
        #     are one photo shoot);
        #   - not a copy or crop of a chosen photo (similarity below DUPLICATE).
        rng = random.Random(key)  # its own random numbers, so photos 1-3 and the rest of the set don't move
        pool = solo + solo_shots(key, candidates[key][500:])
        rng.shuffle(pool)
        kept_vecs = list(first)
        taken = {p for _, p in refs[key]}
        seen_occasions = {o for info, _ in refs[key] for o in occasions(info)}
        for info, path, width, conf, vec in pool:
            if len(refs[key]) == MAX_REFS:
                break
            if path in taken or width < 100 or conf < 0.9 or seen_occasions & occasions(info):
                continue
            if (first @ vec).min() < 0.40 or max(np.stack(kept_vecs) @ vec) >= DUPLICATE:
                continue
            refs[key].append((info, path))
            kept_vecs.append(vec)
            taken.add(path)
            seen_occasions |= occasions(info)
        ref_vecs[key] = np.stack(kept_vecs)
        print(f"  {key}: {len(refs[key])} reference photos in all")
    ref_paths = {p for rs in refs.values() for _, p in rs}

    def is_copy(faces):
        return bool(faces) and any(max(similarity(faces, v)) >= DUPLICATE for v in ref_vecs.values())

    # Search photos: (path, set of people in it, source, page, license)
    entries, seen, dropped = [], set(), Counter()
    for key in TARGETS:
        kept = 0
        for info, path in candidates[key]:
            if kept == TARGETS[key][1]:
                break
            if path in ref_paths or info["title"] in seen:
                continue
            who = people_in(info)
            if not who:
                dropped["unsure label"] += 1  # the caption doesn't name them, or names another target
                continue
            faces = faces_of(path)
            if faces is None:
                continue
            if is_copy(faces):
                dropped[key] += 1  # a copy or crop of a reference photo
                continue
            seen.add(info["title"])
            entries.append((path, who, "commons-" + "+".join(sorted(who)), info["page"], info["license"]))
            kept += 1
        print(f"  {key}: kept {kept} (left out {dropped[key]} copies of reference photos, "
              f"{dropped['unsure label']} so far whose label is unsure)")

    # Hard negatives: tagged with a look-alike/companion but with no target, and nothing in the
    # description saying a target is there anyway.
    print("Finding hard negatives on Wikimedia Commons...")
    hard_counts = {}
    for key, (qid, want, one_face) in HARD_NEGATIVES.items():
        found = [t for t in tagged_titles(qid, list(qids.values())) if not mentions.search(t) and t not in all_tagged and not re.search(r"family", t, re.I)]
        random.shuffle(found)
        # Many sibling photos show more than one face, so look at more of them.
        infos = [i for i in image_info(found[: want * 3 if one_face else want + 40]) if not mentions.search(i["description"])]
        folder = CACHE / ("hard" if key in OLD_HARD_FOLDER else f"hard-{key}")
        hard = download_all(infos, folder)
        random.shuffle(hard)
        n = not_alone = 0
        for info, path in hard:
            if n == want:
                break
            faces = faces_of(path)
            if faces is None or is_copy(faces) or info["title"] in seen:
                continue
            if one_face and len(faces) != 1:
                not_alone += 1  # the person next to them could be the target
                continue
            seen.add(info["title"])
            entries.append((path, set(), f"commons-hard:{key}", info["page"], info["license"]))
            n += 1
        hard_counts[key] = n
        print(f"  {key}: {n}" + (f" (left out {not_alone} without exactly one face)" if one_face else ""))

    print("Downloading Labeled Faces in the Wild (other people)...")
    parquet = CACHE / "lfw.parquet"
    if not parquet.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        parquet.write_bytes(get(LFW_PARQUET, deadline=None))
    lfw_skip = re.compile("|".join(v[3] for v in TARGETS.values()), re.I)
    by_person: dict[str, list[dict]] = {}
    for row in pq.read_table(parquet).to_pylist():
        person = row["filename"].rsplit("_", 1)[0]
        if not lfw_skip.search(person):
            by_person.setdefault(person, []).append(row)
    people = list(by_person)
    random.shuffle(people)
    lfw_dir = CACHE / "lfw"
    lfw_dir.mkdir(exist_ok=True)
    n_lfw = 0
    for person in people:  # at most 2 photos per person, for variety
        for row in by_person[person][:2]:
            if n_lfw == N_OTHER:
                break
            path = lfw_dir / row["filename"]
            if not path.exists():
                path.write_bytes(row["image"]["bytes"])
            entries.append((path, set(), "lfw:" + person, "lfw:" + row["filename"], "LFW (research dataset)"))
            n_lfw += 1

    # Write the folder.
    if out.exists():
        shutil.rmtree(out)
    (out / "reference").mkdir(parents=True)
    (out / "search").mkdir()
    with (out / "reference" / "credits.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "title", "page", "license"])
        for key in TARGETS:
            (out / "reference" / key).mkdir()
            for n, (info, path) in enumerate(refs[key], 1):
                shutil.copy(path, out / "reference" / key / f"{n}.jpg")
                w.writerow([f"{key}/{n}.jpg", info["title"], info["page"], info["license"]])
    random.shuffle(entries)
    with (out / "answers.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["photo", *TARGETS, "source", "page", "license"])
        for n, (path, who, source, page, lic) in enumerate(entries, 1):
            name = f"photo_{n:04d}.jpg"
            shutil.copy(path, out / "search" / name)
            w.writerow([name, *("yes" if k in who else "no" for k in TARGETS), source, page, lic])
    counts = Counter(src.split(":")[0] if src.startswith("lfw") else src for _, _, src, _, _ in entries)
    print(f"\nWrote {out}: {len(entries)} photos to search.")
    for src, n in sorted(counts.items()):
        print(f"  {src}: {n}")


def score(out: Path, args: list[str]) -> None:
    from facefinder.engine import MATCH_THRESHOLD, THRESHOLD_RANGE

    if not (out / "answers.csv").exists():
        sys.exit(f"{out} has no answers.csv: fetch or build a test set there first.")
    with (out / "answers.csv").open() as f:
        reader = csv.DictReader(f)
        people = reader.fieldnames[1:reader.fieldnames.index("source")]  # the set's own target people
        answers = {r["photo"]: r for r in reader}
    lo, hi = THRESHOLD_RANGE  # the page slider's span, every 0.05
    cutoffs = sorted({round(lo + 0.05 * i, 2) for i in range(round((hi - lo) / 0.05) + 1)} | {MATCH_THRESHOLD})
    for arg in args:
        person, _, results_csv = arg.partition("=")
        if person not in people or not results_csv:
            sys.exit(f"Use person=results.csv, with person one of the people in {out.name}: {', '.join(people)}")
        best = {Path(r["photo"]).name: float(r["best_similarity"] or -1) for r in csv.DictReader(open(results_csv))}
        truth = {n: a[person] == "yes" for n, a in answers.items()}
        pos = sum(truth.values())
        print(f"\n== {person} ({pos} photos contain them, {len(truth) - pos} don't) ==")
        print(f"{'cut-off':>8} {'found':>12} {'missed':>7} {'wrong matches':>14} {'precision':>10}")
        for t in cutoffs:
            tp = sum(1 for n, y in truth.items() if y and best.get(n, -1) >= t)
            fp = sum(1 for n, y in truth.items() if not y and best.get(n, -1) >= t)
            mark = "  <- default" if t == MATCH_THRESHOLD else ""
            print(f"{t:>8.3f} {tp:>5}/{pos:<6} {pos - tp:>7} {fp:>14} {tp / max(tp + fp, 1):>10.1%}{mark}")
        wrong = Counter()
        totals = Counter()
        for n, y in truth.items():
            src = answers[n]["source"]
            src = "lfw" if src.startswith("lfw") else src
            if not y:
                totals[src] += 1
                if best.get(n, -1) >= MATCH_THRESHOLD:
                    wrong[src] += 1
        print(f"Wrong matches at the default cut-off {MATCH_THRESHOLD}, by source:")
        for src in sorted(totals, key=lambda s: -wrong[s]):
            print(f"  {src:<28} {wrong[src]:>4} of {totals[src]}")


def clean(html_text: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", html_text)).split())


def bundle(out: Path) -> None:
    """Zip the Wikimedia photos of a set with a credits file, ready for a GitHub release."""
    answers = list(csv.DictReader((out / "answers.csv").open()))
    files = {}  # path inside the set -> Commons page
    for row in csv.DictReader((out / "reference" / "credits.csv").open()):
        files["reference/" + row["file"]] = row["page"]
    for row in answers:
        if row["page"].startswith("https://commons.wikimedia.org/"):
            files["search/" + row["photo"]] = row["page"]
    title_of = {page: urllib.parse.unquote(page.rsplit("/", 1)[1]).replace("_", " ") for page in files.values()}

    print(f"Looking up the author and license of {len(files):,} Wikimedia photos...")
    meta = {}
    titles = sorted(set(title_of.values()))
    for i in range(0, len(titles), 20):  # long file names: 50 at a time makes the URL too long
        data = commons(action="query", titles="|".join(titles[i:i + 20]), prop="imageinfo", iiprop="extmetadata",
                       iiextmetadatafilter="Artist|LicenseShortName|LicenseUrl")
        renamed = {n["to"]: n["from"] for n in data["query"].get("normalized", [])}
        for page in data["query"]["pages"].values():
            m = (page.get("imageinfo") or [{}])[0].get("extmetadata", {})
            meta[renamed.get(page["title"], page["title"])] = {k: clean(m.get(k, {}).get("value", "")) for k in
                                                                ("Artist", "LicenseShortName", "LicenseUrl")}
    with (out / "CREDITS.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "title", "author", "license", "license_url", "source"])
        for path, page in sorted(files.items()):
            m = meta.get(title_of[page], {})
            w.writerow([path, title_of[page], m.get("Artist") or "unknown", m.get("LicenseShortName", ""),
                        m.get("LicenseUrl", ""), page])

    # Named after the set (test-photos -> BUNDLE_NAME), so bundling another set can't replace the
    # published zip that fetch keeps in the cache.
    zipped = CACHE / f"face-finder-{out.name}.zip"
    with zipfile.ZipFile(zipped, "w", zipfile.ZIP_STORED) as z:  # JPEGs don't compress further
        z.writestr(f"{out.name}/README.txt", BUNDLE_README)
        for name in ("answers.csv", "CREDITS.csv", "reference/credits.csv"):
            z.write(out / name, f"{out.name}/{name}")
        for path in sorted(files):
            z.write(out / path, f"{out.name}/{path}")
    print(f"Wrote {zipped} ({zipped.stat().st_size / 1e6:.0f} MB, {len(files):,} photos). Credits: {out / 'CREDITS.csv'}")


BUNDLE_README = """Face Finder test photos (https://github.com/Logan-Huang/Face-Finder)

Photos from Wikimedia Commons, each under its own license: see CREDITS.csv for the author, license
and source page of every photo. CC BY and CC BY-SA photos may be reused only with that credit, and
CC BY-SA ones only under the same license. Photos are resized to 1280 pixels wide.

answers.csv says which photos contain which person. The 1,300 photos of other people listed there as
lfw:... come from the Labeled Faces in the Wild research dataset and aren't included here; run
`scripts/make_test_photos.py fetch` to download everything and assemble the full set.
"""


def fetch() -> None:
    """Download the published test set: the Wikimedia bundle, plus the face-dataset photos it lists."""
    import pyarrow.parquet as pq

    CACHE.mkdir(parents=True, exist_ok=True)
    zipped = CACHE / BUNDLE_NAME
    if not zipped.exists():
        print("Downloading the test photos from GitHub (about 500 MB)...")
        part = zipped.with_name(zipped.name + ".part")
        req = urllib.request.Request(BUNDLE_URL, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp, part.open("wb") as f:
            shutil.copyfileobj(resp, f, 1 << 20)
        part.replace(zipped)
    if OUT.exists():
        shutil.rmtree(OUT)
    with zipfile.ZipFile(zipped) as z:
        z.extractall(ROOT)

    parquet = CACHE / "lfw.parquet"
    if not parquet.exists():
        print("Downloading Labeled Faces in the Wild from Hugging Face (190 MB)...")
        parquet.write_bytes(get(LFW_PARQUET, deadline=None))
    wanted = {r["page"][4:]: r["photo"] for r in csv.DictReader((OUT / "answers.csv").open()) if r["page"].startswith("lfw:")}
    for row in pq.read_table(parquet, columns=["filename", "image"]).to_pylist():
        if row["filename"] in wanted:
            (OUT / "search" / wanted.pop(row["filename"])).write_bytes(row["image"]["bytes"])
    if wanted:
        sys.exit(f"{len(wanted)} face-dataset photos are missing from the download; the set is incomplete.")
    n = len(list((OUT / "search").glob("*.jpg")))
    print(f"Ready: {OUT} ({n:,} photos to search, plus the reference photos).")


if __name__ == "__main__":
    command, args = sys.argv[1] if len(sys.argv) > 1 else "", sys.argv[2:]
    # A folder may follow the command; person=results.csv pairs always contain "=".
    folder = ROOT / args.pop(0) if command != "fetch" and args and "=" not in args[0] else OUT
    if command == "fetch" and not args:
        fetch()
    elif command in ("build", "bundle") and not args:
        {"build": build, "bundle": bundle}[command](folder)
    elif command == "score" and args:
        score(folder, args)
    else:
        sys.exit("Usage: make_test_photos.py fetch | build [folder] | bundle [folder]"
                 " | score [folder] person=results.csv [...]")
