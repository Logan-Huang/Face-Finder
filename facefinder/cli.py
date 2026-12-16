"""Command line: `facefinder find ...` to scan folders, `facefinder web` for the drag-and-drop UI."""

from __future__ import annotations

import argparse
import csv
import io
import os
import shutil
import sys
import time
import zipfile
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import NamedTuple

import numpy as np

from .engine import (
    MATCH_THRESHOLD, Face, FaceEngine, PhotoError, PhotoRef, list_photos, load_image, odd_examples, reference_face,
    similarity,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="facefinder",
        description="Find which photos contain a given person. Everything runs on this computer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    find = sub.add_parser("find", help="scan photos/folders for the person shown in --ref")
    find.add_argument("photos", nargs="+", type=Path,
                      help="photo files, folders and/or .zip files to search (zips are read without unpacking)")
    find.add_argument("--ref", action="append", required=True, type=Path, metavar="PHOTO",
                      help="a clear photo of the person; repeat --ref to add more angles (recommended)")
    find.add_argument("-r", "--recursive", action="store_true", help="also search sub-folders")
    find.add_argument("-t", "--threshold", type=float, default=MATCH_THRESHOLD,
                      help=f"match cut-off, higher = stricter (default {MATCH_THRESHOLD})")
    find.add_argument("--copy-to", type=Path, help="copy each matching photo into this folder as soon as it is found")
    find.add_argument("--csv", type=Path, help="write every photo's score to this CSV file as the run goes")
    find.add_argument("--resume", action="store_true",
                      help="continue an interrupted run: skip photos already in --csv and append to it; "
                           "photos that couldn't be read last time are tried again")

    web = sub.add_parser("web", help="open the drag-and-drop web page (served only to this computer)")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--no-browser", action="store_true", help="don't open a browser tab automatically")

    args = parser.parse_args(argv)
    if args.command == "web":
        from .web import serve

        serve(port=args.port, open_browser=not args.no_browser)
        return 0
    return _find(args)


CSV_HEADER = ["photo", "result", "best_similarity", "faces", "error"]
PROGRESS_EVERY = 0.5  # seconds between progress updates
SCAN_THREADS = 2  # photos analysed at once: one is decoded while the other uses the models


def _find(args: argparse.Namespace) -> int:
    if args.resume and not args.csv:
        print("--resume needs --csv to know which photos are already done.", file=sys.stderr)
        return 2
    engine = FaceEngine()

    references = []
    for path in args.ref:
        try:
            face = reference_face(engine.faces(load_image(path)))
        except PhotoError as exc:
            print(f"  skipping reference {path}: {exc}", file=sys.stderr)
            continue
        if face is None:
            print(f"  skipping reference {path}: no face found", file=sys.stderr)
            continue
        references.append((path, face.embedding))
    if not references:
        print("No usable face in the reference photo(s).", file=sys.stderr)
        return 1
    for i in odd_examples(np.stack([e for _, e in references])):
        print(f"  note: reference {references[i][0]} doesn't look like the other reference photos, so it may be "
              "someone else. If it is, run again without it: one photo of someone else brings in their photos too.",
              file=sys.stderr)
    references = np.stack([e for _, e in references])

    def bad_zip(path: Path, exc: Exception) -> None:
        print(f"  skipping {path}: not a readable zip ({exc.__class__.__name__})", file=sys.stderr)

    photos = list_photos(args.photos, args.recursive, bad_zip)
    if not photos:
        print("No photos found to search.", file=sys.stderr)
        return 1

    done: set[str] = set()
    if args.resume and args.csv.exists():
        with args.csv.open(newline="") as f:
            rows = list(csv.DictReader(f))
        # Photos that couldn't be read (say a network drive dropped mid-run), and a row cut off by
        # the interruption, get another try. Their old rows go, so each photo keeps one row.
        finished = [row for row in rows if row.get("result") in ("match", "no match")]
        retrying = len(rows) - len(finished)
        if retrying:
            _rewrite_csv(args.csv, finished)
        done = {row["photo"] for row in finished}
        print(f"Resuming: {len(done):,} photo(s) already done"
              + (f", trying {retrying:,} again that couldn't be read last time" if retrying else ""), file=sys.stderr)
        photos = [p for p in photos if p.label not in done]
    total = len(photos)
    print(f"Searching {total:,} photo(s) using {len(references)} reference face(s)...", file=sys.stderr)

    out = writer = None
    if args.csv:
        append = args.resume and args.csv.exists() and args.csv.stat().st_size > 0
        out = args.csv.open("a" if append else "w", newline="")
        writer = csv.writer(out)
        if not append:
            writer.writerow(CSV_HEADER)
            out.flush()
    if args.copy_to:
        args.copy_to.mkdir(parents=True, exist_ok=True)

    progress = _Progress(total)
    zips = _ZipReader()
    matches = processed = 0
    try:
        for ref, data, faces in _analysed(photos, engine, zips):
            label = ref.label
            row = (label, "error", "", 0, str(faces)) if isinstance(faces, PhotoError) else None
            if row is None:
                scores = similarity(faces, references)
                best = max(scores, default=0.0)
                matched = bool(faces) and best >= args.threshold
                row = (label, "match" if matched else "no match", f"{best:.3f}" if faces else "", len(faces), "")
                if matched:
                    matches += 1
                    progress.clear()
                    print(f"MATCH  {best:.3f}  {label}", flush=True)
                    if args.copy_to:
                        _copy_match(ref, data, args.copy_to)
            if writer:
                writer.writerow(row)
                out.flush()
            processed += 1
            progress.update(processed, matches)
    except KeyboardInterrupt:
        progress.clear()
        print(f"Stopped after {processed:,} of {total:,} photos.", file=sys.stderr)
        print("Run the same command with --resume to continue." if args.csv
              else "Tip: add --csv results.csv next time so an interrupted run can be resumed.", file=sys.stderr)
        return 130
    finally:
        zips.close()
        if out:
            out.close()

    progress.clear()
    print(f"{matches:,} of {total:,} photo(s) contain the person.", file=sys.stderr)
    if args.csv:
        print(f"Scores written to {args.csv}", file=sys.stderr)
    if args.copy_to and matches:
        print(f"Copied {matches:,} photo(s) to {args.copy_to}", file=sys.stderr)
    return 0


def _analysed(photos: list[PhotoRef], engine: FaceEngine, zips: "_ZipReader"):
    """Each photo with its member (zip members only) and its faces, or the PhotoError that stopped it.

    SCAN_THREADS photos are analysed at once, so one decodes while another uses the models, and
    results come back in the photos' order. Zip members are read here, one at a time.
    """
    def analyse(ref: PhotoRef, data: _Member | None) -> list[Face] | PhotoError:
        try:
            source = ref.path if data is None else io.BytesIO(data.data)
            return engine.find_faces(source, ref.member)[1]
        except PhotoError as exc:
            return exc

    with ThreadPoolExecutor(SCAN_THREADS) as pool:
        pending: deque = deque()
        try:
            for ref in photos:
                try:
                    data = zips.read(ref) if ref.member is not None else None
                    pending.append((ref, data, pool.submit(analyse, ref, data)))
                except PhotoError as exc:
                    pending.append((ref, None, exc))
                while len(pending) > SCAN_THREADS:
                    yield _result(pending.popleft())
            while pending:
                yield _result(pending.popleft())
        finally:
            for *_, job in pending:  # stopped early (Ctrl-C): don't start the queued photos
                if isinstance(job, Future):
                    job.cancel()


def _result(item: tuple) -> tuple:
    ref, data, job = item
    return ref, data, job.result() if isinstance(job, Future) else job


class _Member(NamedTuple):
    data: bytes
    date_time: tuple[int, ...]  # modified time, as the zip records it


class _ZipReader:
    """Reads zip members into memory, keeping only the current archive open."""

    def __init__(self) -> None:
        self._path: Path | None = None
        self._zf: zipfile.ZipFile | None = None

    def read(self, ref: PhotoRef) -> _Member:
        try:
            if self._path != ref.path:
                self.close()
                self._zf, self._path = zipfile.ZipFile(ref.path), ref.path
            info = self._zf.getinfo(ref.member)
            if info.flag_bits & 0x1:
                raise PhotoError("password-protected")
            return _Member(self._zf.read(info), info.date_time)
        except PhotoError:
            raise
        except Exception as exc:
            raise PhotoError(f"unreadable zip entry ({exc.__class__.__name__})") from exc

    def close(self) -> None:
        if self._zf:
            self._zf.close()
        self._zf = self._path = None


class _Progress:
    """One in-place status line on stderr, refreshed at most every PROGRESS_EVERY seconds."""

    def __init__(self, total: int) -> None:
        self.total, self._start, self._last, self._width = total, time.monotonic(), 0.0, 0

    def update(self, done: int, matches: int) -> None:
        now = time.monotonic()
        if now - self._last < PROGRESS_EVERY and done < self.total:
            return
        self._last = now
        text = f"[{done:,}/{self.total:,}] {matches:,} match{'es' if matches != 1 else ''}"
        remaining = (now - self._start) / done * (self.total - done)
        if done < self.total:
            text += f" \u00b7 {_eta(remaining)} left"
        self._width = max(self._width, len(text))
        print("\r" + text.ljust(self._width), end="", file=sys.stderr, flush=True)

    def clear(self) -> None:
        if self._width:
            print("\r" + " " * self._width + "\r", end="", file=sys.stderr, flush=True)
            self._width = 0


def _eta(seconds: float) -> str:
    minutes = round(seconds / 60)
    if seconds < 60:
        return "under a minute"
    if minutes < 60:
        return f"about {minutes} min"
    return f"about {minutes // 60} h {minutes % 60:02d} min"


def _copy_match(ref: PhotoRef, member: _Member | None, folder: Path) -> None:
    if member is None:
        shutil.copy2(ref.path, _unique_path(folder / ref.path.name))
        return
    target = _unique_path(folder / PurePosixPath(ref.member).name)
    target.write_bytes(member.data)
    try:
        mtime = time.mktime((*member.date_time, 0, 0, -1))
        os.utime(target, (mtime, mtime))
    except Exception:
        pass  # the copy is what matters; keep the default timestamp


def _rewrite_csv(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)  # swap in one step, so a crash here can't lose the earlier results


def _unique_path(path: Path) -> Path:
    candidate, n = path, 1
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
        n += 1
    return candidate


if __name__ == "__main__":
    sys.exit(main())
