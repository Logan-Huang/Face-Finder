# Face Finder

Find which of your photos contain a given person. Give it a few photos of the person, point it at a
pile of photos (or whole folders), and it shows you every photo they appear in. It can also hand
you the matches as a `.zip` or copy them into a folder.

**Everything runs on your own computer.** Photos are never uploaded to the internet, to an AI
company or anywhere else. The only network access is a one-time download of two public face
models (~190 MB, from Hugging Face). They come from the open-source
[InsightFace](https://github.com/deepinsight/insightface) project, which offers them for
non-commercial research use only (see [License](#license)).

Works on macOS, Windows and Linux.

## Quick start

You set this up once. It takes about ten minutes and needs an internet connection. After that,
starting Face Finder is a double-click.

### 1. Install uv

uv is a free helper program. It fetches everything Face Finder needs, so there is nothing else to
install. You install uv by pasting one line into a terminal, which is a window where you type
commands.

**Windows**

1. Click the Start button, type `PowerShell` and press Enter. A window opens with a blinking cursor.
2. Copy the whole line below, paste it into that window (Ctrl+V) and press Enter:
   ```
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
3. Give it a few seconds to finish, then close the window.

**Mac**

1. Press Cmd+Space, type `Terminal` and press Return.
2. Copy the whole line below, paste it into that window (Cmd+V) and press Return:
   ```
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
3. Give it a few seconds to finish, then close the window.

### 2. Download Face Finder

1. On the [Face Finder page on GitHub](https://github.com/Logan-Huang/Face-Finder), click the green
   **Code** button, then **Download ZIP**.
2. Find `Face-Finder-main.zip` in your Downloads folder and unzip it:
   - **Windows:** right-click it, choose **Extract All…**, then click **Extract**. Double-clicking
     the ZIP only shows a preview of what's inside, and Face Finder can't start from there.
   - **Mac:** double-click it.

### 3. Open the Face Finder folder

Open the unzipped `Face-Finder-main` folder. On Windows there is usually a second folder with the
same name inside it. Open that one too.

You are in the right folder when you can see a file named `pyproject.toml` and a folder named
`facefinder`:

```
Face-Finder-main            <- the outer folder: not this one
└── Face-Finder-main        <- the inner folder: this is the one
    ├── facefinder
    ├── pyproject.toml
    └── Start Face Finder - Windows
```

### 4. Start Face Finder

Double-click the starter file in that folder:

- **Windows:** `Start Face Finder - Windows` (the name may end in `.bat`). The first time, Windows
  may warn that the publisher could not be verified, or say "Windows protected your PC". Click
  **Run**, or **More info** and then **Run anyway**.
- **Mac:** `Start Face Finder - Mac.command`. The first time, macOS may refuse to open a file that
  was downloaded. Right-click it and choose **Open**. On newer versions of macOS, open **System
  Settings → Privacy & Security** and click **Open Anyway** instead.

A window full of text appears, and after a moment Face Finder opens in your web browser. The first
start takes a minute or two while it downloads what it needs. After that it takes seconds.

- Leave the text window open while you use Face Finder. Closing it stops Face Finder.
- The page's address is `http://127.0.0.1:8765`. That address means "this computer": it is not a
  website, and your photos stay on your computer.
- Next time, come straight to this step and double-click the starter file again.

### If it doesn't start

- **It says it can't find its files.** It was started from inside the ZIP preview. Go back to
  step 2, use **Extract All**, and start it from the unzipped folder.
- **It says uv isn't installed.** Do step 1, then double-click the starter file again.
- **The Windows or macOS warning won't let it run.** Start it from a terminal instead, as described
  below.

### Starting it from a terminal instead

This does the same thing as the starter file.

1. Open a terminal in the Face Finder folder from step 3:
   - **Windows:** open the folder in File Explorer, click the address bar at the top, type
     `powershell` and press Enter.
   - **Mac:** right-click the folder in Finder and choose **Services → New Terminal at Folder**.
2. Type this and press Enter:
   ```
   uv run facefinder web
   ```

If it answers with the error below, the terminal is in the wrong folder, usually the outer
`Face-Finder-main`. Close it and open one in the inner folder, the one with `pyproject.toml`.

```
error: Failed to spawn: `facefinder`
  Caused by: No such file or directory (os error 2)
```

(On Windows the second line may read `program not found`.)

<details>
<summary>For developers: git, or plain Python without uv</summary>

```sh
git clone https://github.com/Logan-Huang/Face-Finder.git
cd Face-Finder
uv run facefinder web
```

Without uv (Python 3.10+), run these in the folder with `pyproject.toml`:

```sh
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install .
facefinder web
```
</details>

## Use it in the browser (drag and drop)

Face Finder shows up as a page in your web browser, but nothing goes onto the internet. The page
only talks to the program running on your computer, and "uploading" a photo just hands it to that
program. The page walks you through three steps.

1. **Who are you looking for?** Type the person's name and add 1–5 clear photos of them. Drag the
   photos onto the box, or click **Choose photos**, or click **Choose a folder** to add a folder of
   their photos (up to 20).
   - Looking for several people? Click **+ Add another person** for each one.
   - If a photo shows more than one face, click the face that is the person. Group photos are fine,
     and one photo can be an example for several people, with a different face picked for each.
   - The tips further down explain which photos work best.
2. **Which photos should I search?** Drag in folders, photos or `.zip` files, or click **Choose a
   folder**.
   - Sub-folders are included, and zips don't need unzipping.
   - JPEG, PNG, HEIC, WebP, TIFF and camera RAW files (CR2, CR3, NEF, ARW, DNG and more) all work.
   - A big folder takes a moment to read. A running count shows how far it has got.
   - What you add is listed under **Photos that will be searched** and stays there until you
     remove it. The list shows each folder's name and how many photos it holds. It can't show
     where the folder is on your disk, because browsers keep that from web pages.
3. **Search.** Click the green **Find** button. A progress bar shows how many photos have been
   checked, which photo is being checked now and roughly how long is left. Matches appear as they
   are found. You can keep using your computer in the meantime. Just leave the tab open.

When the search is done:

- **Look closer.** Click a photo to see it larger, with each face outlined.
- **Leave out wrong ones.** Click the **×** on a photo that isn't the person.
- **Adjust the slider.** If other people are showing up, move it toward **Stricter**. If photos
  you expected are missing, move it toward **Looser**. Neither needs a new search.
- **Get the photos.** Click **Download … (.zip)**. In Chrome and Edge you can also click **Save …
  to a folder**, which copies them straight into a folder you pick and is the better choice for
  thousands of matches. If you searched for several people, each one gets their own folder.

**Searching again is quick.** While Face Finder stays open it remembers the faces it found in each
photo (in memory only, never on disk). Add another person, another example photo or another
folder and click **Search again**: only photos it hasn't seen before are read. A search you
stopped part-way carries on from where it stopped.

To stop Face Finder, close the text window it started in.

## Use it from the terminal

```sh
# Search a folder (add -r to include sub-folders) and copy the matches somewhere
uv run facefinder find ~/Pictures/Trip -r --ref me1.jpg --ref me2.jpg --copy-to ~/Pictures/Found

# Zips work too, without unzipping. --csv saves every photo's score as it goes
uv run facefinder find Photos.zip --ref me1.jpg --csv scores.csv --copy-to Found

# Stopped halfway (Ctrl+C, closed the terminal)? Add --resume to the same command to continue.
# Photos it couldn't read last time (say a network drive dropped) are tried again.
uv run facefinder find Photos.zip --ref me1.jpg --csv scores.csv --copy-to Found --resume
```

Repeat `--ref` for each reference photo. `-t/--threshold` changes the cut-off (see below). The
terminal looks for one person at a time and uses the largest face in each `--ref` photo; use the
browser to search for several people at once or to pick a face in a group photo.

## Big libraries (tens of thousands of photos)

Both ways handle huge collections. They were tested with a single 70,000-photo `.zip`.

- **Browser:** memory stays small no matter how many photos there are, because previews are only
  made for the photos on screen and results are shown 200 at a time. Keep the tab open while it
  searches; the page asks before you close it mid-search. You can keep using the computer, and a
  search you stop can be carried on with **Search again**.
- **Terminal:** best for very large jobs. It copies matches as it finds them, shows how long is
  left, and with `--csv` it can `--resume` where it stopped.

Time depends on photo size and on how many faces are in it. A big JPEG is first read at a quarter
of its size, which takes a fifth as long and gives the face finder all it uses; it is read in full
only when a face in it is too small to recognise well from that copy. Recognising each face takes
about 0.04 s, which is most of the time in group photos. Per photo, on a 4-core cloud server, with
12-megapixel JPEGs (test photos enlarged to 4,032 pixels wide):

| Photos | Browser, before → now | Terminal, before → now |
| --- | --- | --- |
| No faces (landscapes, food, documents) | 0.14 → 0.10 s | 0.23 → 0.09 s |
| One large face (portraits, selfies) | 0.19 → 0.14 s | 0.29 → 0.15 s |
| Groups, about 7 small faces each | 0.42 → 0.39 s | 0.48 → 0.42 s |

"Before" is the December 2026 release. The terminal gained more because it now reads the next photo
while the current one is being analysed, as the browser already did. The same photos matched
either way. The models used until December 2026 took about 70 ms per photo on an Apple M-series
Mac, and the current ones were estimated at 0.15–0.2 s per photo there (3–4 hours for 70,000 phone
photos). Photos with no faces or large ones should now take less, but that hasn't been timed on a
Mac.

## Tips for good results

There's no training step. The reference photos are just examples to compare against.

- **1 photo works; 3 to 5 varied ones work better.** The examples are blended into one average
  "faceprint" of the person and every face is compared with that, so photos from different
  angles, years and lighting make it a better likeness. In testing, going from 1 example to 3
  found 1% more photos of Barack Obama and 21% more of Kanye West, whose photos are mostly hard
  concert shots, with no more wrong matches.
- **Check that every example really is the person.** One photo of someone else among the examples
  pulls in that person's photos too: with three right examples of Kanye West and one of Barack
  Obama, 140 of Obama's photos matched as Kanye. So an example that doesn't look like the person's
  other examples is marked in red on the page (the terminal prints a note). On Labeled Faces in the
  Wild, with three examples, this caught 99.98% of photos of a stranger and 73% of photos of a
  sibling or parent, and wrongly marked a real example in 0.2% of tries.
- Use clear, well-lit photos where the face is reasonably large, without sunglasses or masks.
- Use photos that look like the person in the photos you're searching. Use recent ones for kids,
  and include with and without glasses if they wear them.
- In a group photo, check which face is picked. If the person already has another example, the
  face most like it is picked for you; otherwise the biggest face is guessed and the page asks you
  to confirm.
- Missing some photos? Add one of the missed ones as another example. Getting wrong people? Slide
  toward **Stricter**.
- **Relatives who look alike get mixed up.** If a brother, sister, parent or child of the person
  is in the photos, expect some of their photos among the matches. What works best is to add the
  relative as a second person, with a few example photos of their own: each face then goes to
  whichever of the two it looks more like. The relative's photos get a tab and a download folder
  of their own, which you can ignore. In testing, with Venus Williams as the person, 30 of 49
  photos of her sister Serena matched; with Serena added as a second person, none did, and all of
  Venus's own photos were still found (see [Measuring accuracy](#measuring-accuracy)).

## How it works

| Step | What happens | Model |
| --- | --- | --- |
| 1 | Decode the photo and turn it upright using its EXIF rotation. A big JPEG is decoded at 1/2, 1/4 or 1/8 size, just big enough for step 2 | Pillow + pillow-heif, rawpy for camera RAW |
| 2 | Find every face and its eyes, nose and mouth corners, on a copy of the photo shrunk to fit 640 × 640 pixels | [SCRFD-10G](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) (InsightFace) |
| 3 | Straighten each face and turn it into a 512-number "faceprint". If a face is too small in the reduced copy to fill the 112 × 112 crop with detail to spare, the JPEG is decoded again, as large as that face needs | [ArcFace](https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch) ResNet-50, trained on WebFace600K (InsightFace) |
| 4 | Compare each faceprint with the average of the person's examples (cosine similarity, -1 to 1) | NumPy |

Both models run through OpenCV's own neural-network module, so nothing else needs installing. They
are the detector and recogniser of InsightFace's `buffalo_l` set, the one the
[Immich](https://immich.app) photo server uses, downloaded from Immich's copy on Hugging Face and
checked against the checksums of InsightFace's own release. [Choosing the
models](#choosing-the-models) explains why these two.

A photo **matches** when any face in it scores at or above **0.30** against the average of the
person's example photos. When you look for several people, each face counts only for the person it
looks most like, so one face can't match two people.

At 0.30, about 1 in 30,000 pairs of photos of different people match (on Labeled Faces in the
Wild, below), and the labelled test set had no wrong matches at all. See [Measuring
accuracy](#measuring-accuracy).

The examples are averaged, rather than counting whichever one a face is closest to, because the
closest-example rule gives a stranger one more chance to match with every example you add. With
the earlier models and 18 to 20 examples each of three people, it made 47, 135 and 184 wrong
matches where the average made 9, 38 and 113.

Camera RAW files are read through the full-size JPEG preview the camera stores inside them, which
is as fast as an ordinary JPEG; RAW files without one are developed at half size instead. RAW
support comes from [rawpy](https://github.com/letmaik/rawpy) (LibRaw), which has no ready-made
build for Intel Macs, so RAW files show up as unreadable there. Everything else works the same.

**Limits:** like all face recognition, it struggles with faces that are tiny (back rows of big group
photos), heavily turned away, blurred, covered or in very dim light, and it mixes up close
relatives who look alike. Most of the photos it misses don't show the face at all: the back of a
head, a hand signing a bill, a crowd seen from behind. Treat results as a strong filter rather
than proof.

## Measuring accuracy

A labelled test set of 3,171 photos is published with the code. Download it into `test-photos/`
(git ignores the folder; about 700 MB) with:

```sh
uv run --with pyarrow python scripts/make_test_photos.py fetch
```

It holds Barack Obama, Kanye West, people often photographed with them, and 1,300 other people.
The photos come from Wikimedia Commons (`test-photos/CREDITS.csv` lists each photographer and
license) and the Labeled Faces in the Wild research dataset. `test-photos/answers.csv` says who is
in each photo. The first lines of `scripts/make_test_photos.py` show how to score a run, or build a
fresh set.

Latest results at the default cut-off (0.30), searching 3,171 photos with 3 example photos each,
next to the models the app used until December 2026 (YuNet and SFace, at their cut-off of 0.40):

| Person | Photos of them | Found | Wrong matches among the other photos | Before: found | Before: wrong |
| --- | --- | --- | --- | --- | --- |
| Barack Obama | 1,000 | 843 (84%) | 0 of 2,171 | 764 (76%) | 2 |
| Kanye West | 619 | 199 (32%) | 0 of 2,552 | 81 (13%) | 10 |

The two sets measure different things. Obama's is mostly event and press photos, close to a
typical photo library. Of the 157 photos it misses, most don't show his face: his back, a hand
signing a bill, a crowd seen from behind; the rest show him far away or in profile. Kanye's is
mostly concert photos, with stage lighting, distance and masks. The new face detector finds a face
in 378 of them where the old one found 236, but many still show none, so this set shows where face
recognition stops working rather than typical accuracy. Searching for both at once gave the same
results; a face only ever counts for the person it looks most like. Reading big JPEGs at reduced
size (see [Big libraries](#big-libraries-tens-of-thousands-of-photos)) changed these by one photo
each, from 844 and 200: faces are found on a copy made a slightly different way, so a few borderline
scores move a little.

### Strangers and look-alike relatives: Labeled Faces in the Wild

`scripts/lfw_test.py` runs the app over all 13,233 photos of [Labeled Faces in the
Wild](https://vis-www.cs.umass.edu/lfw/) (5,749 people, the same download as the test set's) and
compares every photo with every other: 87 million pairs of photos of different people, and 242,000
pairs of the same person.

| Cut-off | Pairs of different people that match | Pairs of the same person that match |
| --- | --- | --- |
| 0.25 | 1 in 5,000 | 100.0% |
| **0.30 (default)** | **1 in 30,000** | **99.9%** |
| 0.35 | 1 in 180,000 | 99.9% |
| 0.40 | 1 in 520,000 | 99.8% |
| Before (the SFace recogniser at 0.40) | 1 in 2,500 | 99.8% |

LFW has a few photos filed under two names, which count as different people here, so the real
rates for strangers are a little lower still. Its photos are mostly clear press photos, so nearly
every pair of the same person matches; the labelled test set above is the harder test of finding
someone.

It also does the search the way NIST's 1:N test does (one photo of each of 1,680 people as the
"gallery", every other photo searched for in it): the right person was the top candidate 99.8% of
the time, against 99.2% with the SFace recogniser. With the cut-off set so that 0.3% of the 4,069
people who aren't in the gallery match someone, NIST's headline setting, 0.5% of searches miss the
right person, against 5.2% with SFace.

And look-alike relatives, with the target's first 3 photos as the examples:

| Examples of | Photos of the relative that match | With SFace at 0.40 | With the relative searched for too |
| --- | --- | --- | --- |
| Venus Williams | 30 of 49 of Serena | 42 | 0 |
| Serena Williams | 8 of 14 of Venus | 11 | 0 |
| George H. W. Bush | 4 of 527 of George W. | 142 | 0 |
| George W. Bush | 1 of 9 of Jeb | 9 | 0 |

In every case all of the target's own photos were still found. Sisters who look as alike as the
Williamses still match, so searching for the relative too (see [Tips](#tips-for-good-results))
is still the fix.

### A harder test: five people, two of them with a look-alike sibling

The small set flatters the numbers, so there is a second, larger one: 5,375 photos, adding Serena
Williams, Prince William and Taylor Swift, with photos of Venus Williams and Prince Harry on their
own as look-alike relatives. It isn't a download yet; `make_test_photos.py build test-photos-v2`
builds one like it from Wikimedia Commons (about 3 GB of downloads, and the photos it gets change
a little over time). These results are from **the earlier models** (YuNet and SFace, cut-off 0.40):
the set couldn't be rebuilt for the switch, because Wikimedia limits how fast photos can be
downloaded. With 3 example photos each:

| Person | Photos of them | Found | Wrong matches among the other photos | Of those, the sibling |
| --- | --- | --- | --- | --- |
| Barack Obama | 1,001 | 762 (76%) | 15 of 4,374 | |
| Kanye West | 626 | 79 (13%) | 16 of 4,749 | |
| Serena Williams | 648 | 377 (58%) | 53 of 4,727 | 49 of 119 photos of Venus |
| Prince William | 362 | 239 (66%) | 34 of 5,013 | 26 of 64 photos of Harry |
| Taylor Swift | 1,000 | 537 (54%) | 20 of 4,375 | |

What it shows:

- **Strangers rarely match.** Of 1,300 photos of unrelated people, 0 to 2 matched each person.
  Most of the other wrong matches are event photos of the other well-known people in the set.
  Two of Obama's 15 are photos tagged only for Michelle Obama, from a White House dinner and an
  inauguration rally, where he is very likely in the picture.
- **Look-alike siblings match about 4 times in 10**, and no cut-off separates them cleanly:
  getting no wrong matches for Serena means sliding to about 0.55, which finds 220 of her 648.
- **Adding the sibling as a second person fixes most of it.** With 3 example photos of Venus as a
  second person, her photos among Serena's matches fell from 48 to 6, and Serena's own found
  photos from 377 to 360. For William and Harry: 25 to 1, and 239 to 237.
- **More examples find more, and bring a few more wrong matches.** With all 20 of her example
  photos, Taylor Swift went from 537 found and 20 wrong to 596 and 38.

`scripts/compare_matching.py` prints all of this for any set built this way, next to the
closest-example rule the app used before:

```sh
uv run python scripts/compare_matching.py test-photos-v2 \
    --relative serena=venus-williams --relative william=prince-harry
```

### Choosing the models

[NIST's FRTE 1:N](https://pages.nist.gov/frvt/html/frvt1N.html) is the reference test for finding
one person among many faces. It scores each system by how many searches miss the right person once
the cut-off is strict enough that only 0.3% of searches for people who aren't there return anyone.
The leaders there, from companies such as NEC and Idemia, can't be downloaded. On clear mugshots
almost every system does well (the median one of about 200 misses 1% of searches); hard photos are
what separate them. With faces in full profile the best miss 5% and the median one misses 61%, and
with border photos taken 10 years after the one on file the best miss 0.5% and the median one 27%
(November 2026 results). So finding people in hard photos without wrong matches, and few misses at a
strict cut-off, were the yardstick for choosing among models that can be downloaded. Each one below
ran through OpenCV exactly as the app runs it, with the same 3 example photos per person. "Found" is
the most photos found at any cut-off that makes no wrong matches, so each is shown at its best:

| Face detector + recogniser | Download | Obama found | Kanye found | LFW searches missed at NIST's setting | Time per face |
| --- | --- | --- | --- | --- | --- |
| YuNet + SFace (before) | 39 MB | 750 | 55 | | 5 ms |
| YuNet + ArcFace R50 | 175 MB | 816 | 109 | | 36 ms |
| SCRFD-10G + SFace | 56 MB | 795 | 98 | 5.2% | 5 ms |
| SCRFD-10G + MobileFaceNet | 31 MB | 837 | 149 | | 4 ms |
| **SCRFD-10G + ArcFace R50 (now)** | **191 MB** | **869** | **215** | **0.5%** | **36 ms** |
| SCRFD-10G + Glint360K R100 | 278 MB | 862 | 205 | | 69 ms |
| SCRFD-10G + AdaFace IR-101 | 278 MB | 873 | 234 | 0.6% | 71 ms |
| SCRFD-10G on a 1280-pixel copy + ArcFace R50 | 191 MB | 862 | 192 | | 36 ms, and 4 times as long to find the faces |

Times are for the recogniser alone on a 4-core cloud server; finding the faces in a photo takes
another 75 ms there. LFW was run for three recognisers, with the same detector for each.

- **Both halves matter.** SCRFD finds faces YuNet misses (a face in 378 of Kanye's photos, against
  236) and ArcFace tells people apart far better than SFace; together they beat either alone.
- **Bigger recognisers didn't pay off.** AdaFace IR-101, trained on 12 million photos, found a few
  more photos here but missed more searches on LFW and let look-alike siblings match a little more
  often. Glint360K R100 did worse than R50 on both people. Each takes twice as long per face, and
  AdaFace has no official ready-to-run file.
- **Looking harder for faces didn't either.** Detecting on a 1280-pixel copy found a face in 30 more
  of Kanye's photos, but they were small and blurry and brought wrong matches, so fewer photos were
  found without any.
- **MobileFaceNet is the choice if speed matters most**: as fast as SFace, and about halfway
  between SFace and ArcFace R50 in accuracy.
- **No help, or worse:** averaging each face with its mirror image, leaving out small or
  low-confidence faces, and normalising scores against a cohort of other faces (AS-norm).
- **Measured and left out, for now:**
  - *Growing the examples from the library.* Folding the library faces that score 0.45 or more
    back into the average (the "grown average" in `scripts/compare_matching.py`) found 2% more of
    Obama's photos and 13% more of Kanye's at the default cut-off with no wrong matches, and even
    shrugged off a wrong example photo. But when only one person is searched it drifts toward a
    look-alike relative with many photos: on LFW, searching for George H. W. Bush matched 40 of
    George W. Bush's 530 photos instead of 4, and wrong matches across 158 people rose from 295 to
    434, nearly all of them family. Photo libraries are full of family, so it isn't used.
  - *An 8-bit copy of ArcFace* (static quantisation in ONNX Runtime) made faceprints 2.4 times
    faster on the test server's Intel CPU, but found 1.6% fewer of Obama's photos and 3% fewer of
    Kanye's without wrong matches, and the speed-up depends on the processor. ONNX Runtime at full
    precision was twice as slow as OpenCV for ArcFace here, though 1.5 times as fast for SCRFD.

## Development

```sh
uv run pytest -q   # tests use generated images and a stand-in engine, so no photos are needed
```

Models are cached in `~/.cache/face-finder` (override with `FACEFINDER_MODELS=/some/dir`) and
checked against SHA-256 hashes before use.

## License

The code is [MIT](LICENSE).

The face models it downloads are not covered by that license. They are InsightFace's `buffalo_l`
models, and InsightFace says its ["pretrained models ... are for non-commercial research
only"](https://github.com/deepinsight/insightface/tree/master/python-package#license). So don't
use Face Finder, or these models, in anything commercial without a license from InsightFace; the
[Immich](https://immich.app) photo server ships the same models for personal photo libraries. The
models the app used until December 2026 (YuNet, MIT license, and SFace, Apache 2.0) have no such
limit, at the accuracy shown as "Before" under [Measuring accuracy](#measuring-accuracy).
