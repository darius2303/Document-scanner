"""Prepare photo or video benchmarks from the official SmartDoc archives."""

import argparse
import json
import shutil
import tarfile
from pathlib import Path
from xml.etree import ElementTree

from scanner import open_video, write_image

VIDEO_FOLDER = "sampleDataset/input_sample/background00"
LABEL_FOLDER = "sampleDataset/input_sample_groundtruth/background00_gt"
CLIPS = ("datasheet001", "letter001", "magazine001")
CORNERS = ("tl", "tr", "br", "bl")
DOCUMENT_TYPES = ("datasheet", "letter", "magazine", "paper", "patent", "tax")


def prepare(archive: Path, output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    examples = []
    with tarfile.open(archive, "r:gz") as data:
        for clip in CLIPS:
            video = output / f"{clip}.avi"
            with data.extractfile(f"{VIDEO_FOLDER}/{video.name}") as source, video.open("wb") as destination:
                shutil.copyfileobj(source, destination)

            with data.extractfile(f"{LABEL_FOLDER}/{clip}.gt.xml") as source:
                xml = ElementTree.parse(source)
            labeled_frames = [frame for frame in xml.findall(".//frame") if frame.get("rejected") == "false"]
            selected = {
                int(frame.get("index")): frame
                for frame in (labeled_frames[round(i * (len(labeled_frames) - 1) / 7)] for i in range(8))
            }
            capture = open_video(video)
            try:
                for number in range(1, max(selected) + 1):
                    available, image = capture.read()
                    if not available:
                        raise ValueError(f"Could not decode frame {number} of {clip}.")
                    if number not in selected:
                        continue
                    points = {
                        point.get("name"): [float(point.get("x")), float(point.get("y"))]
                        for point in selected[number].findall("point")
                    }
                    corners = [points[key] for key in CORNERS]
                    height, width = image.shape[:2]
                    if not all(0 <= x <= width - 1 and 0 <= y <= height - 1 for x, y in corners):
                        continue
                    filename = f"{clip}-{number:04}.png"
                    write_image(output / filename, image)
                    examples.append({"image": filename, "corners": corners, "condition": clip.rstrip("0123456789")})
            finally:
                capture.release()

    manifest = output / "labels.json"
    manifest.write_text(json.dumps(examples, indent=2), encoding="utf-8")
    print(f"Prepared {len(examples)} annotated smartphone frames in {manifest}.")
    return manifest


def prepare_video_test(archive: Path, output: Path, offset: int = 0) -> None:
    # One predetermined example per document type for each of the five backgrounds.
    paths = {}
    for background in range(1, 6):
        document_number = (background - 1 + offset) % 5 + 1
        for document in DOCUMENT_TYPES:
            for suffix in (".avi", ".gt.xml"):
                relative = Path(f"background{background:02}") / f"{document}{document_number:03}{suffix}"
                paths[f"testDataset/{relative.as_posix()}"] = output / relative
    with tarfile.open(archive, "r|gz", bufsize=1024 * 1024) as data:
        for member in data:
            name = member.name.removeprefix("./")
            if name not in paths or not member.isfile():
                continue
            target = paths.pop(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".part")
            try:
                with data.extractfile(member) as source, temporary.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
            if not paths:
                break

    if paths:
        raise ValueError(f"The SmartDoc test archive is missing {len(paths)} required files, including {next(iter(paths))}.")
    print(f"Prepared {len(DOCUMENT_TYPES) * 5} videos with frame annotations in {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="SmartDoc sampleDataset.tar.gz or testDataset.tar.gz")
    parser.add_argument("output", type=Path, help="directory for the clips, images, and labels")
    parser.add_argument("--video-test", action="store_true", help="prepare 30 annotated videos from testDataset.tar.gz")
    parser.add_argument("--video-offset", type=int, choices=range(5), default=0, help="select a different batch of 30 test clips")
    args = parser.parse_args()
    if args.video_test:
        prepare_video_test(args.archive, args.output, args.video_offset)
    else:
        prepare(args.archive, args.output)
