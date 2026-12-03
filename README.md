# Face Finder

Find which of your photos contain a given person. Give it a few photos of the person, point it at a
pile of photos (or whole folders), and it shows you every photo they appear in. It can also hand
you the matches as a `.zip` or copy them into a folder.

**Everything runs on your own computer.** Photos are never uploaded to the internet, to an AI
company or anywhere else. The only network access is a one-time download of two small public model
files (~39 MB) from the [OpenCV model zoo](https://github.com/opencv/opencv_zoo).

Works on macOS, Windows and Linux.

## Quick start

### 1. Install uv (one time)

[uv](https://docs.astral.sh/uv/) sets up the right Python version and everything else automatically.
Open a terminal (see step 3 if you've never done this) and paste one line:

- Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
- macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh` (or `brew install uv`)

Then close that terminal window.

### 2. Get Face Finder

**Download the ZIP (easiest).** On the [GitHub page](https://github.com/Logan-Huang/Face-Finder)
click **Code → Download ZIP**, then unzip it. On Windows, right-click the ZIP and choose
**Extract All**. Don't run anything from inside the ZIP preview.

**Or use git:**

```sh
git clone https://github.com/Logan-Huang/Face-Finder.git
```

### 3. Find the right folder

Unzipping usually gives you a folder inside a folder with the same name:

```
Face-Finder-main            <- outer folder: this is NOT the one
└── Face-Finder-main        <- inner folder: open this one
    ├── pyproject.toml
    ├── facefinder
    └── Start Face Finder - Windows.bat
```

The right folder is the one that **directly contains `pyproject.toml` and a folder named
`facefinder`**. If you open a folder and don't see those, open the folder inside it.

### 4. Start it

**Easiest: double-click the launcher** in that folder. No terminal needed.

- Windows: `Start Face Finder - Windows.bat`. The first time, Windows may warn that the publisher
  could not be verified, or say "Windows protected your PC". Click **Run**, or **More info** and
  then **Run anyway**.
- macOS: `Start Face Finder - Mac.command`. The first time, macOS may refuse to open a downloaded
  file. Right-click it and choose **Open**; on newer versions of macOS, open **System Settings →
  Privacy & Security** and click **Open Anyway** instead.

If either prompt gets in the way, the terminal command below does the same thing.

A terminal window appears and a browser tab opens at `http://127.0.0.1:8765`. The first run
installs dependencies and downloads the models, so it takes a minute. After that it starts in
seconds. Keep the terminal window open while you use Face Finder; close it to stop.

**Or use the terminal.** Open a terminal inside that folder, then run:

```sh
uv run facefinder web
```

- Windows: in File Explorer, open the folder, click the address bar, type `powershell` and press
  Enter. (Or right-click empty space in the folder and choose **Open in Terminal**.)
- macOS: right-click the folder in Finder, then **Services → New Terminal at Folder**. Or type `cd `
  (with a space) in Terminal and drag the folder onto the window, then press Return.

### It didn't work?

If you see this, your terminal is in the wrong folder (usually the outer one):

```
error: Failed to spawn: `facefinder`
  Caused by: No such file or directory (os error 2)
```

On Windows the second line may say `program not found`. Fix: open the folder inside, check that you
can see `pyproject.toml`, and open a new terminal there. If the launcher says it can't find its
files, it was started from inside the ZIP. Extract the ZIP first.

<details>
<summary>Without uv (plain Python 3.10+)</summary>

Run these in the same folder as `pyproject.toml`:

```sh
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install .
facefinder web
```
</details>

## Use it in the browser (drag and drop)

The page is served by a program running on your computer and is only reachable from your computer.
"Uploading" a photo there just hands it to that local program.

1. **Who are you looking for?** Name the person and drop 1–5 clear photos of them (see tips
   below). To look for several people at once, click **+ Add another person** for each one. If an
   example photo has more than one face, tap the right person's face. Group photos are fine, and the
   same photo can be an example for several people, with a different face picked for each.
2. **Which photos should I search?** Drop folders, photos or `.zip` files, or click **Choose a
   folder**. Sub-folders are included. JPEG, PNG, HEIC, WebP, TIFF and camera RAW files (CR2, CR3,
   NEF, ARW, DNG and more) all work. Zips are opened right in your browser, so there's no need to
   unzip them first. While a big folder is being read, a running count shows how far it has got.
   Everything you add is listed under **Photos that will be searched** and stays selected until
   you remove it, so you can add people or search again without choosing it again. (Browsers
   don't tell a page where a folder is on your disk, so the list shows its name and how many
   photos and sub-folders it holds rather than the full path.)
3. Click **Find this person** (or **Find these people**). A progress bar shows how many photos have
   been checked, the photo being checked right now, a strip of photos as they go by and roughly
   how long is left; the browser tab's title shows the percentage too. Results come in as each
   photo is checked. Every face in a photo is checked, so group shots work. Each person gets their
   own tab and colour, and a photo with two of them shows up in both tabs.
4. Look through the matches. Click a photo to see it larger, with each face outlined. Use the
   **Looser ↔ Stricter** slider to adjust the cut-off without searching again, and the **×** on a
   photo that isn't the person to leave it out.
5. Collect the matching photos with **Download … (.zip)**, or in Chrome and Edge, **Save … to a
   folder**, which writes them straight into a folder you pick (best for thousands of matches).
   When you search for several people, each one gets their own folder.

**Searching again is quick.** While Face Finder stays open it remembers the faces it found in each
photo (in memory only, never on disk). Add another person, another example photo or another
folder and click **Search again**: only photos it hasn't seen before are read. The same goes for a
search you stopped part-way, which carries on from where it stopped.

Press `Ctrl+C` in the terminal to stop it.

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

- **1 photo works. Variety matters more than quantity.** Each face is compared with every example
  and the closest one counts, so photos from different angles and lighting catch more. In testing,
  3 similar front-facing photos found only 1% more than 1 photo did.
- Use clear, well-lit photos where the face is reasonably large, without sunglasses or masks.
- Use photos that look like the person in the photos you're searching. Use recent ones for kids,
  and include with and without glasses if they wear them.
- In a group photo, check which face is picked. If the person already has another example, the
  face most like it is picked for you; otherwise the biggest face is guessed and the page asks you
  to confirm.
- Missing some photos? Add one of the missed ones as another example. Getting wrong people? Slide
  toward **Stricter**.

## How it works

| Step | What happens | Model |
| --- | --- | --- |
| 1 | Decode the photo and turn it upright using its EXIF rotation | Pillow + pillow-heif, rawpy for camera RAW |
| 2 | Find every face and its eyes, nose and mouth corners | [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT) |
| 3 | Straighten each face and turn it into a 128-number "faceprint" | [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) (Apache 2.0) |
| 4 | Compare each faceprint with the person's (cosine similarity, -1 to 1) | NumPy |

A photo **matches** when any face in it scores at or above **0.40** against any of the person's
example photos. When you look for several people, each face counts only for the person it looks
most like, so one face can't match two people.

OpenCV suggests 0.363 for SFace. On our labelled test set, 0.40 cut wrong matches from 18 to 4
while finding 3% fewer photos. See [Measuring accuracy](#measuring-accuracy).

Camera RAW files are read through the full-size JPEG preview the camera stores inside them, which
is as fast as an ordinary JPEG; RAW files without one are developed at half size instead. RAW
support comes from [rawpy](https://github.com/letmaik/rawpy) (LibRaw), which has no ready-made
build for Intel Macs, so RAW files show up as unreadable there. Everything else works the same.

**Limits:** like all face recognition, it struggles with faces that are tiny (back rows of big group
photos), heavily turned away, blurred, covered or in very dim light. Treat results as a strong
filter rather than proof.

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
| Barack Obama | 1,000 | 759 (76%) | 4 of 2,171 |
| Kanye West | 619 | 81 (13%) | 12 of 2,552 |

The two sets measure different things. Obama's is mostly event and press photos, close to a
typical photo library; most of the photos it missed show him facing away, in profile or far away.
Kanye's is mostly concert photos: in a sample of 150, 56% had no detectable face at all (stage
lighting, distance, masks), so it shows where face recognition stops working rather than
typical accuracy. Searching for both at once gave nearly the same results (11 wrong Kanye matches
instead of 12); a face only ever counts for the person it looks most like.

## Development

```sh
uv run pytest -q   # tests use generated images and a stand-in engine, so no photos are needed
```

Models are cached in `~/.cache/face-finder` (override with `FACEFINDER_MODELS=/some/dir`) and
checked against SHA-256 hashes before use.

## License

[MIT](LICENSE)
