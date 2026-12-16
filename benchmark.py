"""Measure page detection against labeled photos."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from scanner import Corners, ScanError, crop_iou, detect_page, manual_corners, order_corners, read_image

MINIMUM_IOU = 0.85


@dataclass(frozen=True)
class Measurement:
    image: str
    condition: str
    iou: float
    corner_error: float | None


def compare(predicted: Corners, expected: Corners, diagonal: float) -> tuple[float, float]:
    # A page near a diagonal may be reported with a different starting corner.
    corner_error = min(
        float(np.linalg.norm(predicted - np.roll(expected, shift, axis=0), axis=1).mean())
        for shift in range(4)
    )
    return crop_iou(predicted, expected), corner_error * 100 / diagonal


def evaluate(manifest: Path) -> list[Measurement]:
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("The manifest must contain a nonempty JSON list of labeled images.")
    measurements = []
    for index, row in enumerate(rows, start=1):
        try:
            name = row["image"]
            condition = row.get("condition", "Uncategorized")
            corners = np.asarray(row["corners"], dtype=np.float32)
            if corners.shape != (4, 2) or not np.isfinite(corners).all():
                raise ValueError("corners must contain four finite [x, y] pairs")
            image = read_image(manifest.parent / name)
            expected = manual_corners(image, order_corners(corners).ravel().tolist())
        except (KeyError, TypeError, ValueError, OSError, ScanError, cv2.error) as error:
            raise ValueError(f"Manifest entry {index}: {error}") from error

        predicted = detect_page(image)
        if predicted is None:
            measurements.append(Measurement(name, str(condition), 0.0, None))
        else:
            iou, error = compare(predicted, expected, hypot(*image.shape[:2]))
            measurements.append(Measurement(name, str(condition), iou, error))
    return measurements


def print_summary(label: str, measurements: Sequence[Measurement]) -> None:
    errors = [item.corner_error for item in measurements if item.corner_error is not None]
    localized = sum(item.iou >= MINIMUM_IOU for item in measurements)
    avg_error = f"{mean(errors):.2f}%" if errors else "n/a"
    count = len(measurements)
    print(f"{label:<22} {len(errors):>3}/{count:<3} {localized:>3}/{count:<3} {mean(item.iou for item in measurements):>8.3f} {avg_error:>10}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark detected page corners against labeled photos.")
    parser.add_argument("manifest", type=Path, help="JSON entries with image paths, four corners, and an optional condition")
    parser.add_argument("--details", action="store_true", help="include per-image measurements, worst IoU first")
    args = parser.parse_args(argv)

    try:
        measurements = evaluate(args.manifest)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"error: {error}\n")

    print(f"{'Condition':<22} {'Found':>7} {'Correct':>7} {'Mean IoU':>8} {'Corner err':>10}")
    print_summary("All", measurements)
    groups = defaultdict(list)
    for item in measurements:
        groups[item.condition].append(item)
    if len(groups) > 1:
        for condition, items in sorted(groups.items()):
            print_summary(condition, items)
    print(f"Correct means IoU >= {MINIMUM_IOU:.2f}. Corner error is a percentage of the image diagonal, averaged over found pages.")
    if args.details:
        for item in sorted(measurements, key=lambda item: item.iou):
            error = "no page found" if item.corner_error is None else f"{item.corner_error:.2f}% corner error"
            print(f"{item.iou:.3f}  {item.image}  ({error})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
