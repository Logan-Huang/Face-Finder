# Face Finder

Find which of your photos contain a given person. Give it a few photos of the person, point it at a
pile of photos (or whole folders), and it shows you every photo they appear in. It can also hand
you the matches as a `.zip` or copy them into a folder.

**Everything runs on your own computer.** Photos are never uploaded to the internet, to an AI
company or anywhere else. The only network access is a one-time download of two small public model
files (~39 MB) from the [OpenCV model zoo](https://github.com/opencv/opencv_zoo).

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

Time depends on photo size: about 70 ms per 12-megapixel photo on an Apple M-series Mac, so
70,000 phone photos take roughly 1–1.5 hours.

## Tips for good results

There's no training step. The reference photos are just examples to compare against.

- **1 photo works; 3 to 5 varied ones work better.** The examples are blended into one average
  "faceprint" of the person and every face is compared with that, so photos from different
  angles, years and lighting make it a better likeness. In testing, going from 1 example to 3
  found 4% more photos of one person and 60% more of another; going on to 10 added 1% and 11%.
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
  of their own, which you can ignore. In testing, that cut a sister's photos among the matches
  from 48 to 6 (see [Measuring accuracy](#measuring-accuracy)).

## How it works

| Step | What happens | Model |
| --- | --- | --- |
| 1 | Decode the photo and turn it upright using its EXIF rotation | Pillow + pillow-heif, rawpy for camera RAW |
| 2 | Find every face and its eyes, nose and mouth corners | [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT) |
| 3 | Straighten each face and turn it into a 128-number "faceprint" | [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) (Apache 2.0) |
| 4 | Compare each faceprint with the average of the person's examples (cosine similarity, -1 to 1) | NumPy |

A photo **matches** when any face in it scores at or above **0.40** against the average of the
person's example photos. When you look for several people, each face counts only for the person it
looks most like, so one face can't match two people.

OpenCV suggests 0.363 for SFace. On our labelled test set, 0.40 cut wrong matches from 15 to 2
while finding 3% fewer photos. See [Measuring accuracy](#measuring-accuracy).

The examples are averaged, rather than counting whichever one a face is closest to, because the
closest-example rule gives a stranger one more chance to match with every example you add. With
18 to 20 examples each of three people it made 47, 135 and 184 wrong matches where the average
made 9, 38 and 113.

Camera RAW files are read through the full-size JPEG preview the camera stores inside them, which
is as fast as an ordinary JPEG; RAW files without one are developed at half size instead. RAW
support comes from [rawpy](https://github.com/letmaik/rawpy) (LibRaw), which has no ready-made
build for Intel Macs, so RAW files show up as unreadable there. Everything else works the same.

**Limits:** like all face recognition, it struggles with faces that are tiny (back rows of big group
photos), heavily turned away, blurred, covered or in very dim light, and it mixes up close
relatives who look alike. Treat results as a strong filter rather than proof.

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

Latest results at the default cut-off (0.40), searching 3,171 photos with 3 example photos each:

| Person | Photos of them | Found | Wrong matches among the other photos |
| --- | --- | --- | --- |
| Barack Obama | 1,000 | 764 (76%) | 2 of 2,171 |
| Kanye West | 619 | 81 (13%) | 10 of 2,552 |

The two sets measure different things. Obama's is mostly event and press photos, close to a
typical photo library; most of the photos it missed show him facing away, in profile or far away.
Kanye's is mostly concert photos: in a sample of 150, 56% had no detectable face at all (stage
lighting, distance, masks), so it shows where face recognition stops working rather than
typical accuracy. Searching for both at once gave nearly the same results (8 wrong Kanye matches
instead of 10); a face only ever counts for the person it looks most like.

### A harder test: five people, two of them with a look-alike sibling

The small set flatters the numbers, so there is a second, larger one: 5,375 photos, adding Serena
Williams, Prince William and Taylor Swift, with photos of Venus Williams and Prince Harry on their
own as look-alike relatives. It isn't a download yet; `make_test_photos.py build test-photos-v2`
builds one like it from Wikimedia Commons (about 3 GB of downloads, and the photos it gets change
a little over time). At the default cut-off with 3 example photos each:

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

## Development

```sh
uv run pytest -q   # tests use generated images and a stand-in engine, so no photos are needed
```

Models are cached in `~/.cache/face-finder` (override with `FACEFINDER_MODELS=/some/dir`) and
checked against SHA-256 hashes before use.

## License

[MIT](LICENSE)
