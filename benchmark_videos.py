"""Benchmark the selected page crop on labeled SmartDoc video clips."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree

import cv2
import numpy as np

from benchmark import MINIMUM_IOU
from prepare_smartdoc import CORNERS
from scan import positive_int
from scanner import (
    Corners, Image, PageDetection, ScanError, VideoCandidatesCallback, VideoSelection, crop_iou, order_corners, scan_video,
)

SELECTIONS: tuple[VideoSelection, ...] = ("balanced", "sharpness")


@dataclass(frozen=True)
class VideoMeasurement:
    clip: str
    selection: VideoSelection
    result: str
    seconds: float
    frame: int | None = None
    iou: float | None = None
    review_reason: str | None = None
    error: str | None = None


def full_page_visible(expected: Corners, frame: Image) -> bool:
    height, width = frame.shape[:2]
    return bool(np.all((expected >= 0) & (expected <= (width - 1, height - 1))))


@dataclass
class ShortlistCoverage:
    clip: str
    frames_with_full_page: int = 0
    correct_first_frames: int = 0
    correct_shortlist_frames: int = 0
    best_iou: float | None = None
    best_frame: int | None = None
    best_rank: int | None = None

    def observe(self, number: int, frame: Image, detection: PageDetection | None, expected: Corners | None) -> None:
        if expected is None or not full_page_visible(expected, frame):
            return
        self.frames_with_full_page += 1
        if detection is None:
            return

        overlaps = [crop_iou(candidate, expected) for candidate in (detection.corners, *detection.alternatives)]
        best_rank, best_overlap = max(enumerate(overlaps, start=1), key=lambda item: item[1])
        self.correct_first_frames += overlaps[0] >= MINIMUM_IOU
        self.correct_shortlist_frames += best_overlap >= MINIMUM_IOU
        if self.best_iou is None or best_overlap > self.best_iou:
            self.best_iou, self.best_frame, self.best_rank = best_overlap, number, best_rank


def read_labels(path: Path) -> dict[int, Corners | None]:
    labels = {}
    for frame in ElementTree.parse(path).findall(".//frame"):
        number = int(frame.attrib["index"])
        if frame.get("rejected") == "true":
            labels[number] = None
            continue
        points = {point.get("name"): (float(point.attrib["x"]), float(point.attrib["y"])) for point in frame.findall("point")}
        labels[number] = order_corners(np.array([points[name] for name in CORNERS], dtype=np.float32))
    if not labels:
        raise ValueError(f"No frame annotations in {path}.")
    return labels


def measure(
    video: Path, root: Path, labels: dict[int, Corners | None], every: int, selection: VideoSelection,
    *, on_candidates: VideoCandidatesCallback | None = None,
) -> VideoMeasurement:
    name = video.relative_to(root).as_posix()
    start = perf_counter()
    try:
        result = scan_video(video, every, selection=selection, on_candidates=on_candidates)
    except ScanError as error:
        outcome = "no crop" if str(error).startswith("No page detected") else "scan error"
        return VideoMeasurement(name, selection, outcome, perf_counter() - start, error=str(error))

    elapsed = perf_counter() - start
    frame = result.frame_number
    reason = result.review_reason
    if frame not in labels:
        return VideoMeasurement(name, selection, "unlabeled frame", elapsed, frame, review_reason=reason)
    expected = labels[frame]
    if expected is None:
        return VideoMeasurement(name, selection, "rejected frame", elapsed, frame, review_reason=reason)
    if not full_page_visible(expected, result.frame):
        return VideoMeasurement(name, selection, "partial page", elapsed, frame, review_reason=reason)

    iou = crop_iou(result.corners, expected)
    outcome = "correct" if iou >= MINIMUM_IOU else "wrong crop"
    return VideoMeasurement(name, selection, outcome, elapsed, frame, iou, reason)


def check_clip(
    video: Path, root: Path, every: int, *, shortlist: bool = False,
) -> tuple[list[VideoMeasurement], ShortlistCoverage | None]:
    labels = read_labels(video.with_suffix(".gt.xml"))
    if not shortlist:
        return [measure(video, root, labels, every, selection) for selection in SELECTIONS], None

    coverage = ShortlistCoverage(video.relative_to(root).as_posix())

    def observe(frame_number: int, image: Image, detection: PageDetection | None) -> None:
        coverage.observe(frame_number, image, detection, labels.get(frame_number))

    selected = measure(video, root, labels, every, "balanced", on_candidates=observe)
    return [selected], coverage


def report(results: list[VideoMeasurement]) -> None:
    groups = sorted({row.clip.split("/")[0] for row in results if "/" in row.clip})
    print(f"{'Background':<15} {'Balanced':>12} {'Sharpness':>12} {'Balanced review':>17}")
    for group in ("All", *groups):
        rows = [row for row in results if group == "All" or row.clip.startswith(group + "/")]
        balanced = [row for row in rows if row.selection == "balanced"]
        sharpness = [row for row in rows if row.selection == "sharpness"]
        counts = [f"{sum(row.result == 'correct' for row in modes)}/{len(modes)}" for modes in (balanced, sharpness)]
        reviews = f"{sum(row.review_reason is not None for row in balanced)}/{len(balanced)}"
        print(f"{group:<15} {counts[0]:>12} {counts[1]:>12} {reviews:>17}")
    print(f"Correct means a full page with a labeled crop at IoU >= {MINIMUM_IOU:.2f}.")
    for row in results:
        if row.result != "correct":
            overlap = f", IoU {row.iou:.3f}" if row.iou is not None else ""
            frame = f" frame {row.frame}" if row.frame is not None else ""
            print(f"{row.clip} ({row.selection}{frame}) {row.result}{overlap}. {row.review_reason or row.error or ''}".rstrip())


def report_shortlist(results: list[VideoMeasurement], coverage: list[ShortlistCoverage]) -> None:
    outcomes = {row.clip: row for row in results}
    groups = sorted({row.clip.split("/")[0] for row in coverage if "/" in row.clip})
    print(f"{'Background':<15} {'App selected':>12} {'Any top 1':>12} {'Any top 3':>12}")
    for group in ("All", *groups):
        cases = [row for row in coverage if group == "All" or row.clip.startswith(group + "/")]
        selected = sum(outcomes[row.clip].result == "correct" for row in cases)
        first = sum(row.correct_first_frames > 0 for row in cases)
        shortlisted = sum(row.correct_shortlist_frames > 0 for row in cases)
        counts = [f"{count}/{len(cases)}" for count in (selected, first, shortlisted)]
        print(f"{group:<15} {counts[0]:>12} {counts[1]:>12} {counts[2]:>12}")

    failed = [row for row in coverage if outcomes[row.clip].result != "correct"]
    first = sum(row.correct_first_frames > 0 for row in failed)
    alternatives = sum(row.correct_first_frames == 0 and row.correct_shortlist_frames > 0 for row in failed)
    print(f"Among the {len(failed)} clips the app missed:")
    print(f"  {first} had a correct first-ranked crop on at least one sampled frame.")
    print(f"  {alternatives} had a correct crop only at rank 2 or 3.")
    print(f"  {len(failed) - first - alternatives} had no correct crop among the first three.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="folder containing .avi clips and matching .gt.xml labels")
    parser.add_argument("--every", type=positive_int, default=3, help="sample every Nth frame (default: 3)")
    parser.add_argument("--workers", type=positive_int, default=2, help="number of clips to scan concurrently (default: 2)")
    parser.add_argument("--shortlist", action="store_true", help="compare the app selection with the best of up to three outlines per frame")
    args = parser.parse_args(argv)
    root = args.directory
    clips = sorted(root.rglob("*.avi"))
    if not clips:
        parser.exit(1, f"error: no AVI clips in {root}\n")

    cv2.setNumThreads(1)
    measurements = []
    shortlists = []
    try:
        check = partial(check_clip, root=root, every=args.every, shortlist=args.shortlist)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for index, (selections, coverage) in enumerate(pool.map(check, clips), start=1):
                measurements.extend(selections)
                if coverage is not None:
                    shortlists.append(coverage)
                if index % 5 == 0 or index == len(clips):
                    print(f"Tested {index}/{len(clips)} clips", flush=True)
        output = root / ("video-shortlist.json" if args.shortlist else "video-benchmark.json")
        payload = {"every": args.every, "results": [asdict(row) for row in measurements]}
        if args.shortlist:
            payload["shortlists"] = [asdict(row) for row in shortlists]
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except (ValueError, KeyError, OSError, ElementTree.ParseError, cv2.error) as error:
        parser.exit(1, f"error: {error}\n")

    if args.shortlist:
        report_shortlist(measurements, shortlists)
    else:
        report(measurements)
    print(f"Saved per-clip results to {output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
