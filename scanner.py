"""Detect, straighten, and enhance a flat document with OpenCV."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import count
from math import exp, hypot, sqrt
from pathlib import Path
from statistics import mean
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
Corners = NDArray[np.float32]
Mode = Literal["color", "gray", "bw", "shadow"]
VideoSelection = Literal["balanced", "sharpness"]
OUTPUT_SUFFIXES = {".png", ".jpg", ".jpeg"}
EDGE_SAMPLE_POSITIONS = np.linspace(0.08, 0.92, 32, dtype=np.float32)
EDGE_SAMPLE_OFFSETS = np.array([5, 9, -5, -9], dtype=np.float32)


class ScanError(Exception):
    """The input could not be scanned."""


class ScanCancelled(ScanError):
    """The user stopped video scanning."""


@dataclass(frozen=True)
class PageDetection:
    corners: Corners
    review_reason: str | None = None
    alternatives: tuple[Corners, ...] = ()


VideoCandidatesCallback = Callable[[int, Image, PageDetection | None], None]


@dataclass(frozen=True)
class VideoScan:
    frame: Image
    corners: Corners
    frame_number: int
    review_reason: str | None = None


def read_image(path: Path) -> Image:
    data = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise ScanError(f"Could not read image: {path}")
    return image


def validate_output_path(source: Path, output: Path) -> None:
    if output.suffix.lower() not in OUTPUT_SUFFIXES:
        raise ScanError("The output filename must end in .png, .jpg, or .jpeg.")
    if output.exists() and source.exists() and output.samefile(source):
        raise ScanError("Choose a different output file so the input is preserved.")


def write_image(path: Path, image: Image) -> None:
    ok, encoded = cv2.imencode(path.suffix.lower(), image)
    if not ok:
        raise ScanError(f"Could not encode output image: {path}")
    path.write_bytes(encoded.tobytes())


def order_corners(points: Corners) -> Corners:
    """Return the four corners in clockwise order, starting at image top left."""
    offsets = points - points.mean(axis=0)
    angles = np.arctan2(offsets[:, 1], offsets[:, 0])
    clockwise = points[np.argsort(angles)]
    start = int(np.argmin(clockwise.sum(axis=1)))
    return np.roll(clockwise, -start, axis=0)


def crop_iou(first: Corners, second: Corners) -> float:
    intersection, _ = cv2.intersectConvexConvex(first, second)
    union = cv2.contourArea(first) + cv2.contourArea(second) - intersection
    return max(0.0, min(1.0, intersection / union)) if union > 0 else 0.0


def page_candidates(masks: tuple[Image, ...]) -> list[tuple[Corners, float, float]]:
    height, width = masks[0].shape
    min_area = 0.035 * height * width
    candidates = {}
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        large_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= min_area:
                large_contours.append((area, contour))
        for contour_area, contour in sorted(large_contours, key=lambda item: item[0], reverse=True)[:30]:

            # A hull can bridge small gaps or inward bends along a receipt edge.
            for outline in (contour, cv2.convexHull(contour)):
                perimeter = cv2.arcLength(outline, True)
                last_polygon = None
                for tolerance in (0.012, 0.02, 0.03, 0.045):
                    polygon = cv2.approxPolyDP(outline, perimeter * tolerance, True)
                    if len(polygon) != 4 or np.array_equal(last_polygon, polygon):
                        continue
                    last_polygon = polygon
                    if not cv2.isContourConvex(polygon):
                        continue

                    xs, ys = polygon.reshape(4, 2).T
                    if xs.min() <= 0 or xs.max() >= width - 1 or ys.min() <= 0 or ys.max() >= height - 1:
                        continue

                    area = cv2.contourArea(polygon)
                    fit = min(contour_area, area) / max(contour_area, area)
                    if area < min_area or fit < 0.78:
                        continue

                    key = tuple(sorted(map(tuple, polygon.reshape(4, 2).tolist())))
                    previous = candidates.get(key)
                    if previous is None or fit > previous[2]:
                        candidates[key] = (polygon.reshape(4, 2).astype(np.float32), area, fit)
    return list(candidates.values())


def color_page_masks(lightness: Image, green_red: Image, blue_yellow: Image) -> tuple[Image, ...]:
    """Find page outlines where the background differs in color from the paper."""
    scale = max(0.5, max(lightness.shape) / 1000)
    edge_size, gap_size = (round(size * scale) | 1 for size in (17, 29))
    edges = cv2.bitwise_or(cv2.Canny(green_red, 4, 12), cv2.Canny(blue_yellow, 4, 12))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((edge_size, edge_size), np.uint8))

    threshold, warmer = cv2.threshold(blue_yellow, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    histogram = cv2.calcHist([blue_yellow], [0], None, [256], [0, 256]).ravel().cumsum()
    percentiles = np.searchsorted(histogram, blue_yellow.size * np.array([0.12, 0.20, 0.28, 0.40]))
    levels = sorted({int(threshold), *map(int, percentiles)})
    bright = cv2.inRange(lightness, 110, 255)
    open_kernel = np.ones((5, 5), np.uint8)
    close_kernel = np.ones((gap_size, gap_size), np.uint8)
    regions = []
    for mask in (warmer, *(cv2.inRange(blue_yellow, 0, level) for level in levels)):
        mask = cv2.bitwise_and(mask, bright)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
        # Join the paper on either side of narrow shadows or objects crossing it.
        regions.append(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel))
    return edges, *regions


def boundary_contrast(image: Image, corners: Corners, sides: Corners, unit_sides: Corners) -> NDArray[np.float32]:
    """Measure the median channel differences across each proposed edge."""
    normals = np.stack((-unit_sides[:, 1], unit_sides[:, 0]), axis=1)
    locations = corners[:, None, :] + sides[:, None, :] * EDGE_SAMPLE_POSITIONS[None, :, None]
    offsets = EDGE_SAMPLE_OFFSETS * max(0.5, max(image.shape[:2]) / 1000)
    points = locations[:, None, :, :] + normals[:, None, None, :] * offsets[None, :, None, None]
    x, y = points.reshape(-1, EDGE_SAMPLE_POSITIONS.size, 2).transpose(2, 0, 1)
    samples = cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    bands = samples.astype(np.float32).reshape(4, 4, EDGE_SAMPLE_POSITIONS.size, *samples.shape[2:])
    difference = (bands[:, 0] + bands[:, 1] - bands[:, 2] - bands[:, 3]) * 0.5
    return np.median(np.abs(difference), axis=1)


def page_continues_to_border(gray: Image, corners: Corners) -> bool:
    """Look for a larger sheet that surrounds the crop and reaches the frame edge."""
    height, width = gray.shape
    scale = min(1.0, 320 / max(height, width))
    small_width, small_height = max(1, round(width * scale)), max(1, round(height * scale))
    small = cv2.resize(gray, (small_width, small_height), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (3, 3), 0)
    _, bright = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # Keep one sheet connected across thin printed rules such as table borders.
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    if count <= 1:
        return False

    crop_mask = np.zeros_like(small)
    ratio = np.array([small_width / width, small_height / height])
    cv2.fillConvexPoly(crop_mask, np.int32(corners * ratio), 255)
    inside = np.bincount(labels[crop_mask > 0], minlength=count)
    label = int(np.argmax(inside[1:])) + 1
    crop_area = int(inside.sum())
    if inside[label] < 0.85 * crop_area or stats[label, cv2.CC_STAT_AREA] < 1.15 * crop_area:
        return False

    sides = (labels[0], labels[-1], labels[:, 0], labels[:, -1])
    contacts = sum(np.count_nonzero(side == label) >= 0.05 * side.size for side in sides)
    if not 1 <= contacts <= 2:
        return False

    component = cv2.inRange(labels, label, label)
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(outline)
    hull_area = cv2.contourArea(cv2.convexHull(outline))
    box_width, box_height = cv2.minAreaRect(outline)[1]
    return area >= 0.85 * hull_area and area >= 0.75 * box_width * box_height


def crop_review_reason(
    gray: Image, corners: Corners, score: float, contrast: NDArray[np.float32],
    candidates: list[tuple[float, Corners]],
) -> str | None:
    height, width = gray.shape
    xs, ys = corners.T
    margin = min(xs.min(), ys.min(), width - 1 - xs.max(), height - 1 - ys.max())
    if margin < 0.018 * min(height, width):
        return "The outline is close to the image edge."

    if np.count_nonzero(contrast >= 9) < 3:
        return "Some page edges are faint."

    for candidate_score, candidate in candidates:
        if candidate_score >= 0.8 * score and candidate is not corners:
            if crop_iou(corners, candidate) < 0.72:
                return "More than one outline looks like a page."

    preview = straighten(gray, order_corners(corners), max_side=192)
    if np.median(preview) < 90:
        return "The selected area is very dark."
    if page_continues_to_border(gray, corners):
        return "The page may extend outside the image."
    return None


def shortlist_alternatives(best: Corners, scores: list[tuple[float, Corners]]) -> list[Corners]:
    # Collapse near-identical outlines produced by different masks or contours.
    selected = [best]
    for _, candidate in sorted(scores, key=lambda item: item[0], reverse=True):
        if candidate is not best and all(crop_iou(candidate, previous) < 0.85 for previous in selected):
            selected.append(candidate)
            if len(selected) == 3:
                break
    return selected[1:]


def find_page(image: Image, *, include_alternatives: bool = False) -> PageDetection | None:
    height, width = image.shape[:2]
    scale = min(1.0, 1000 / max(height, width))
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    small_height, small_width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    lab = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2LAB), (5, 5), 0)
    lightness, green_red, blue_yellow = cv2.split(lab)
    evidence = cv2.merge((smooth, green_red, blue_yellow))
    local_contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(smooth)
    _, bright = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    masks = (
        cv2.morphologyEx(cv2.Canny(smooth, 35, 105), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)),
        cv2.morphologyEx(cv2.Canny(smooth, 12, 36), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)),
        cv2.morphologyEx(cv2.Canny(local_contrast, 18, 54), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)),
        bright,
    )
    color_masks = color_page_masks(lightness, green_red, blue_yellow)
    candidates = [(False, *candidate) for candidate in page_candidates(masks)]
    candidates.extend((True, *candidate) for candidate in page_candidates(color_masks))

    best_corners = None
    best_score = 0.0
    best_contrast = None
    scores = []
    for color_proposal, corners, area, fit in candidates:
        sides = np.roll(corners, -1, axis=0) - corners
        lengths = np.linalg.norm(sides, axis=1)
        if lengths.min() < 0.035 * min(small_height, small_width):
            continue

        unit_sides = sides / lengths[:, None]
        next_sides = np.roll(unit_sides, -1, axis=0)
        angle_cosines = np.abs(np.sum(unit_sides * next_sides, axis=1))
        if angle_cosines.max() > 0.86:
            continue

        differences = boundary_contrast(evidence, corners, sides, unit_sides)
        chroma_contrast = np.linalg.norm(differences[:, 1:], axis=1)
        # A crop proposed only by color needs a visible color change at its boundary.
        if color_proposal and chroma_contrast.max() < 8:
            continue
        contrast = np.maximum(differences[:, 0], 3.3 * chroma_contrast)
        if np.median(contrast) < 3:
            continue
        # Cap the contribution of any one high-contrast edge, such as a table seam.
        edge_evidence = float(np.sqrt(0.1 + np.minimum(contrast, 45) / 45).mean())
        score = area ** 0.8 * fit * (1 - 0.3 * float(angle_cosines.mean())) * (0.15 + edge_evidence) ** 2
        scores.append((score, corners))
        if score > best_score:
            best_corners, best_score, best_contrast = corners, score, contrast

    if best_corners is None or best_contrast is None:
        return None

    # OpenCV resizes around pixel centers. Restore coordinates at the original resolution.
    resize_ratio = np.array([width / small_width, height / small_height], dtype=np.float32)
    corners = order_corners((best_corners + 0.5) * resize_ratio - 0.5)
    reason = crop_review_reason(gray, best_corners, best_score, best_contrast, scores)
    alternatives = ()
    if include_alternatives:
        alternatives = tuple(
            order_corners((candidate + 0.5) * resize_ratio - 0.5)
            for candidate in shortlist_alternatives(best_corners, scores)
        )
    return PageDetection(corners, reason, alternatives)


def detect_page(image: Image) -> Corners | None:
    detection = find_page(image)
    return detection.corners if detection is not None else None


def manual_corners(image: Image, coordinates: list[float]) -> Corners:
    corners = np.asarray(coordinates, dtype=np.float64).reshape(4, 2)
    height, width = image.shape[:2]
    if not np.all(np.isfinite(corners) & (corners >= 0) & (corners <= (width - 1, height - 1))):
        raise ScanError("All four corners must be inside the image.")

    corners = corners.astype(np.float32)
    lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    if not cv2.isContourConvex(corners) or cv2.contourArea(corners) < 1 or lengths.min() < 1:
        raise ScanError("Enter four distinct corners in order: top-left, top-right, bottom-right, bottom-left.")
    if cv2.contourArea(corners, oriented=True) < 0:
        raise ScanError("Enter the corners clockwise: top-left, top-right, bottom-right, bottom-left.")
    return corners


def straighten(image: Image, corners: Corners, max_side: int | None = None) -> Image:
    top_left, top_right, bottom_right, bottom_left = corners
    width = max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left))
    height = max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right))
    scale = min(1.0, (max_side - 1) / max(width, height)) if max_side else 1.0
    out_width = max(2, round(float(width * scale)) + 1)
    out_height = max(2, round(float(height * scale)) + 1)
    target = np.array(
        [[0, 0], [out_width - 1, 0], [out_width - 1, out_height - 1], [0, out_height - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(image, transform, (out_width, out_height))


def enhance(image: Image, mode: Mode) -> Image:
    if mode == "color":
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if mode == "gray":
        return gray
    if mode == "shadow":
        return reduce_shadows(gray)

    # Use a larger neighborhood for higher-resolution pages.
    block_size = max(15, min(101, round(min(gray.shape) / 20) | 1))
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, 10,
    )


def reduce_shadows(gray: Image) -> Image:
    """Normalize the illumination while retaining the original grayscale detail."""
    height, width = gray.shape
    scale = min(1.0, 900 / max(height, width))
    if scale < 1:
        smaller = (max(1, round(width * scale)), max(1, round(height * scale)))
        estimate = cv2.resize(gray, smaller, interpolation=cv2.INTER_AREA)
    else:
        estimate = gray

    # Fill dark strokes to estimate the local paper color underneath them.
    size = max(9, round(min(estimate.shape) / 16) | 1)
    background = cv2.morphologyEx(estimate, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    background = cv2.medianBlur(background, 5)
    if scale < 1:
        background = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, np.maximum(background, 24), scale=255)


def glare_fraction(gray: Image) -> float:
    """Estimate glare from localized, nearly white patches with darker surroundings."""
    bright = cv2.inRange(gray, 250, 255)
    mask = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    glare = 0
    for label in range(1, count):
        area = stats[label, cv2.CC_STAT_AREA]
        # A mostly white sheet is common. Only consider localized highlights.
        if not 0.015 <= area / gray.size <= 0.45:
            continue
        region = cv2.inRange(labels, label, label)
        ring = cv2.subtract(cv2.dilate(region, ring_kernel), region)
        if cv2.mean(gray, mask=ring)[0] < 225:
            glare += int(area)
    return glare / gray.size


def frame_quality(frame: Image, corners: Corners, *, check_glare: bool = False) -> tuple[float, float]:
    page = straighten(frame, corners, max_side=640)
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    # Ignore the sheet boundary, which can be sharp even when its text is blurred.
    inset_y, inset_x = (max(1, side // 20) for side in gray.shape)
    interior = gray[inset_y:-inset_y, inset_x:-inset_x]
    coverage = cv2.contourArea(corners) / (frame.shape[0] * frame.shape[1])
    if not interior.size:
        return 0.0, coverage
    smooth = cv2.GaussianBlur(interior, (3, 3), 0)
    sharpness = float(cv2.Laplacian(smooth, cv2.CV_32F).var())
    if check_glare:
        sharpness *= exp(-9 * glare_fraction(interior))
    return sharpness * sqrt(coverage), coverage


def open_video(path: Path) -> cv2.VideoCapture:
    if not path.is_file():
        raise ScanError(f"Video file does not exist: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ScanError(f"Could not open video: {path}")
    return capture


def read_video_frame(path: Path, number: int) -> Image:
    """Read a one-based video frame, falling back to sequential decoding if needed."""
    if number < 1:
        raise ScanError("Enter a frame number of at least 1.")

    capture = open_video(path)
    try:
        if capture.set(cv2.CAP_PROP_POS_FRAMES, number - 1):
            ok, frame = capture.read()
            if ok and abs(capture.get(cv2.CAP_PROP_POS_FRAMES) - number) < 0.5:
                return frame
    finally:
        capture.release()

    capture = open_video(path)
    try:
        for _ in range(number - 1):
            if not capture.grab():
                break
        else:
            ok, frame = capture.read()
            if ok:
                return frame
    finally:
        capture.release()
    raise ScanError(f"Frame {number} is outside the readable video.")


def corner_movement(first: VideoScan, second: VideoScan) -> float:
    # Match the same physical corners even when the nominal top-left changes.
    displacement = min(
        float(np.linalg.norm(first.corners - np.roll(second.corners, shift, axis=0), axis=1).mean())
        for shift in range(4)
    )
    return displacement / hypot(*first.frame.shape[:2])


def scan_video(
    path: Path, every: int, *, selection: VideoSelection = "balanced", cancelled: Callable[[], bool] | None = None,
    on_candidates: VideoCandidatesCallback | None = None,
) -> VideoScan:
    capture = open_video(path)
    best_scan = None
    best_quality = (-1.0, -1.0)
    frames_read = 0
    balanced = selection == "balanced"
    previous: tuple[VideoScan, tuple[float, float]] | None = None
    before: float | None = None

    def consider(candidate: tuple[VideoScan, tuple[float, float]], after: float | None = None) -> None:
        nonlocal best_scan, best_quality
        scan, (score, coverage) = candidate
        movement = [value for value in (before, after) if value is not None]
        if movement:
            score *= exp(-18 * mean(movement))
        quality = score, coverage
        if quality > best_quality:
            best_scan, best_quality = scan, quality

    try:
        for index in count():
            if cancelled is not None and cancelled():
                raise ScanCancelled("Scan cancelled.")
            ok, frame = capture.read()
            if not ok:
                break
            frames_read += 1
            if index % every:
                continue

            detection = find_page(frame, include_alternatives=on_candidates is not None)
            if on_candidates is not None:
                on_candidates(index + 1, frame, detection)
            current = None if detection is None else (
                VideoScan(frame, detection.corners, index + 1, detection.review_reason),
                frame_quality(frame, detection.corners, check_glare=balanced),
            )
            if not balanced:
                if current is not None:
                    consider(current)
                continue

            # Delay scoring by one sample to account for movement on both sides.
            after = corner_movement(previous[0], current[0]) if previous is not None and current is not None else None
            if previous is not None:
                consider(previous, after)
            previous, before = current, after
        if previous is not None:
            consider(previous)
    finally:
        capture.release()

    if not frames_read:
        raise ScanError(f"The video contains no readable frames: {path}")
    if best_scan is None:
        suggestion = " Try --every 1 to inspect every frame." if every > 1 else ""
        raise ScanError(f"No page detected in the sampled video frames.{suggestion}")
    return best_scan
