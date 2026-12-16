"""Command-line interface for the document scanner."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from scanner import (
    ScanError, enhance, find_page, manual_corners, read_image, scan_video, straighten,
    validate_output_path, write_image,
)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make a straightened document scan from a photo or video.")
    sources = parser.add_subparsers(dest="source", required=True)
    photo_parser = sources.add_parser("image", help="scan a photo")
    video_parser = sources.add_parser("video", help="scan the clearest sampled video frame")
    for source_parser in (photo_parser, video_parser):
        source_parser.add_argument("input", type=Path, help="input file")
        source_parser.add_argument("-o", "--output", type=Path, required=True, help="output PNG or JPEG")
        source_parser.add_argument(
            "--mode", choices=("color", "gray", "bw", "shadow"), default="color",
            help="output appearance (shadow reduces uneven lighting in grayscale)",
        )
    photo_parser.add_argument(
        "--corners", type=float, nargs=8, metavar="PIXEL",
        help="four x y pairs in order: top-left, top-right, bottom-right, bottom-left",
    )
    video_parser.add_argument("--every", type=positive_int, default=3, help="sample every Nth frame (default: 3)")
    video_parser.add_argument(
        "--selection", choices=("balanced", "sharpness"), default="balanced",
        help="frame ranking method (default: balanced, which also weighs glare and motion)",
    )
    args = parser.parse_args(argv)
    review_reason = None

    try:
        validate_output_path(args.input, args.output)
        if args.source == "video":
            result = scan_video(args.input, args.every, selection=args.selection)
            image, corners = result.frame, result.corners
            review_reason = result.review_reason
        else:
            image = read_image(args.input)
            if args.corners:
                corners = manual_corners(image, args.corners)
            else:
                detection = find_page(image)
                if detection is None:
                    raise ScanError("No page detected. Keep all four corners visible or specify them with --corners.")
                corners, review_reason = detection.corners, detection.review_reason

        write_image(args.output, enhance(straighten(image, corners), args.mode))
    except (ScanError, OSError, cv2.error) as error:
        parser.exit(1, f"error: {error}\n")

    if args.source == "video":
        print(f"Selected frame {result.frame_number} (1-based).")
    if review_reason is not None:
        print(f"Review the crop. {review_reason}", file=sys.stderr)
    print(f"Saved scan to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
