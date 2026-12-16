import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scanner import ScanError, crop_iou, detect_page, enhance, find_page, read_video_frame, scan_video, straighten

CLI = Path(__file__).resolve().parents[1] / "scan.py"


def photographed_page() -> tuple[np.ndarray, np.ndarray]:
    page = np.empty((460, 340, 3), dtype=np.uint8)
    page[:] = np.linspace(145, 245, page.shape[1], dtype=np.uint8)[None, :, None]
    for row in range(45, 445, 27):
        cv2.putText(page, "DOCUMENT SCANNER", (18, row), cv2.FONT_HERSHEY_SIMPLEX, 0.63, (20, 20, 20), 2)

    original = np.array([[0, 0], [339, 0], [339, 459], [0, 459]], dtype=np.float32)
    corners = np.array([[162, 51], [459, 85], [500, 449], [120, 470]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(original, corners)
    photo = cv2.warpPerspective(page, transform, (640, 520), borderValue=(35, 38, 42))
    return photo, corners


def run_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(CLI), *arguments], capture_output=True, text=True, timeout=30)


def write_clip(path: Path, frames: list[np.ndarray]) -> bool:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (width, height))
    try:
        if not writer.isOpened():
            return False
        for frame in frames:
            writer.write(frame)
        return True
    finally:
        writer.release()


class ScannerTests(unittest.TestCase):
    def test_shortlist_keeps_three_distinct_ranked_crops(self):
        photo = np.full((700, 1200, 3), 40, dtype=np.uint8)
        boxes = (
            ((40, 95), (279, 570)), ((345, 140), (570, 535)),
            ((630, 175), (836, 500)), ((904, 200), (1080, 480)),
        )
        for top_left, bottom_right in boxes:
            cv2.rectangle(photo, top_left, bottom_right, (230, 230, 230), -1)

        primary = find_page(photo)
        result = find_page(photo, include_alternatives=True)

        self.assertIsNotNone(primary)
        self.assertIsNotNone(result)
        self.assertEqual(primary.alternatives, ())
        np.testing.assert_array_equal(result.corners, primary.corners)
        self.assertEqual(len(result.alternatives), 2)
        for actual, (top_left, bottom_right) in zip((result.corners, *result.alternatives), boxes[:3]):
            left, top = top_left
            right, bottom = bottom_right
            expected = np.array([[left, top], [right, top], [right, bottom], [left, bottom]], dtype=np.float32)
            self.assertGreater(crop_iou(actual, expected), 0.95)

    def test_video_observes_candidates_on_sampled_frames(self):
        scene = np.full((480, 640, 3), 40, dtype=np.uint8)
        blank = scene.copy()
        cv2.rectangle(scene, (40, 110), (282, 360), (230, 230, 230), -1)
        cv2.rectangle(scene, (360, 110), (600, 360), (230, 230, 230), -1)
        observed = []
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "clip.avi"
            if not write_clip(source, [blank, blank, scene, blank]):
                self.skipTest("This OpenCV build cannot write MJPG video")

            result = scan_video(source, 2, on_candidates=lambda number, _frame, detection: observed.append((number, detection)))

        self.assertEqual(result.frame_number, 3)
        self.assertEqual([number for number, _ in observed], [1, 3])
        self.assertIsNone(observed[0][1])
        detected = observed[1][1]
        self.assertIsNotNone(detected)
        self.assertEqual(len(detected.alternatives), 1)
        np.testing.assert_array_equal(detected.corners, result.corners)

    def test_reads_specific_video_frames_by_one_based_number(self):
        frames = [np.full((48, 64, 3), brightness, dtype=np.uint8) for brightness in (30, 95, 170)]
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "clip.avi"
            if not write_clip(source, frames):
                self.skipTest("This OpenCV build cannot write MJPG video")

            for frame_number in (3, 1, 2):
                read = read_video_frame(source, frame_number)
                np.testing.assert_allclose(read, frames[frame_number - 1], atol=2)
            with self.assertRaisesRegex(ScanError, "outside the readable video"):
                read_video_frame(source, 4)

    def test_requests_review_when_two_distinct_crops_have_equal_support(self):
        photo = np.full((640, 800, 3), 40, dtype=np.uint8)
        cv2.rectangle(photo, (76, 195), (352, 484), (230, 230, 230), -1)
        cv2.rectangle(photo, (451, 195), (727, 484), (230, 230, 230), -1)

        detected = find_page(photo)

        self.assertIsNotNone(detected)
        self.assertIn("More than one outline", detected.review_reason)
        self.assertIsNone(find_page(photographed_page()[0]).review_reason)

    def test_requests_review_when_document_is_close_to_frame_edge(self):
        photo = np.full((500, 640, 3), 65, dtype=np.uint8)
        cv2.rectangle(photo, (6, 70), (350, 425), (215, 215, 215), -1)

        detected = find_page(photo)

        self.assertIsNotNone(detected)
        self.assertIn("image edge", detected.review_reason)

    def test_requests_review_when_a_clipped_page_contains_a_box(self):
        photo = np.full((480, 640, 3), (45, 54, 75), dtype=np.uint8)
        page = np.array([[-35, 57], [578, 72], [550, 427], [-48, 403]], dtype=np.int32)
        cv2.fillConvexPoly(photo, page, (225, 225, 225))
        cv2.rectangle(photo, (120, 110), (516, 266), (36, 36, 36), 4)

        detected = find_page(photo)

        self.assertIsNotNone(detected)
        self.assertIn("outside the image", detected.review_reason)

    def test_shadow_mode_evens_the_paper_and_preserves_faint_text(self):
        height, width = 480, 580
        x = np.arange(width)
        ink = np.zeros((height, width), dtype=np.uint8)
        for left in (70, 370):
            cv2.putText(ink, "TOTAL", (left, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 1, cv2.LINE_AA)
        lighting = np.clip((x - 170) / 170, 0, 1) * 0.52 + 0.42
        gray = np.uint8(np.round((242 - 24 * (ink / 255)) * lighting))
        photo = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        reduced = enhance(photo, "shadow")
        binary = enhance(photo, "bw")
        shaded_ink = (ink >= 180) & (x < 180)

        self.assertGreater(np.ptp(gray[20]), 100)
        self.assertLess(np.ptp(reduced[20]), 12)
        self.assertGreater(np.median(reduced[shaded_ink]), 0)
        self.assertLess(np.median(reduced[shaded_ink]), 240)
        self.assertEqual(np.median(binary[shaded_ink]), 255)

    def test_detects_perspective_corners_at_original_resolution(self):
        photo, expected = photographed_page()
        large_photo = cv2.resize(photo, None, fx=3, fy=3)
        corners = detect_page(large_photo)
        self.assertIsNotNone(corners)
        np.testing.assert_allclose(corners, (expected + 0.5) * 3 - 0.5, atol=12)
        scan = straighten(large_photo, corners)
        self.assertGreater(scan.shape[0], scan.shape[1])
        self.assertGreater(float(scan[15:-15, 15:-15].mean()), 140)

    def test_detects_a_small_receipt_with_faint_edges(self):
        width, height = 640, 480
        gradient = np.linspace(92, 142, width, dtype=np.uint8)
        gray = np.broadcast_to(gradient, (height, width)).copy()
        expected = np.array([[270, 102], [349, 110], [356, 293], [261, 282]], dtype=np.int32)
        paper_mask = np.zeros_like(gray)
        cv2.fillConvexPoly(paper_mask, expected, 255)
        gray[paper_mask > 0] += 18
        for y in range(132, 271, 17):
            cv2.putText(gray, "RECEIPT", (274, y), cv2.FONT_HERSHEY_SIMPLEX, 0.29, 72, 1, cv2.LINE_AA)
        photo = cv2.cvtColor(cv2.GaussianBlur(gray, (3, 3), 0), cv2.COLOR_GRAY2BGR)

        corners = detect_page(photo)

        self.assertIsNotNone(corners)
        np.testing.assert_allclose(corners, expected, atol=4)

    def test_detects_page_by_color_when_a_cable_breaks_its_outline(self):
        desk = (170, 178, 204)
        paper = (210, 180, 185)
        brightness = cv2.cvtColor(np.uint8([[desk, paper]]), cv2.COLOR_BGR2GRAY)
        self.assertEqual(brightness[0, 0], brightness[0, 1])
        photo = np.full((600, 860, 3), desk, dtype=np.uint8)
        expected = np.array([[345, 108], [665, 145], [647, 496], [300, 454]], dtype=np.int32)
        cv2.fillConvexPoly(photo, expected, paper)
        book = np.array([[48, 181], [219, 164], [244, 434], [55, 462]], dtype=np.int32)
        cv2.fillConvexPoly(photo, book, (112, 69, 55))
        for y in range(182, 422, 24):
            cv2.putText(photo, "Light receipt", (368, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 70, 70), 1, cv2.LINE_AA)
        cv2.line(photo, (242, 294), (727, 354), (37, 31, 32), 8, cv2.LINE_AA)

        corners = detect_page(photo)

        self.assertIsNotNone(corners)
        self.assertGreater(crop_iou(corners, expected.astype(np.float32)), 0.95)

    def test_image_command_writes_binary_scan(self):
        photo, _ = photographed_page()
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "photograph.png"
            output = Path(folder) / "scan.png"
            self.assertTrue(cv2.imwrite(str(source), photo))

            result = run_cli("image", str(source), "-o", str(output), "--mode", "bw")

            self.assertEqual(result.returncode, 0, result.stderr)
            scan = cv2.imread(str(output), cv2.IMREAD_UNCHANGED)
            self.assertEqual(scan.ndim, 2)
            np.testing.assert_array_equal(np.unique(scan), [0, 255])

    def test_manual_corners_recover_a_page_without_visible_edges(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "page.png"
            output = Path(folder) / "scan.png"
            self.assertTrue(cv2.imwrite(str(source), np.full((300, 400, 3), 180, dtype=np.uint8)))

            missing = run_cli("image", str(source), "-o", str(output))
            self.assertEqual(missing.returncode, 1)
            self.assertIn("No page detected", missing.stderr)
            self.assertFalse(output.exists())

            result = run_cli(
                "image", str(source), "-o", str(output), "--corners",
                "30", "30", "330", "30", "330", "230", "30", "230",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            scan = cv2.imread(str(output))
            self.assertEqual(scan.shape, (201, 301, 3))

    def test_image_command_preserves_input_when_paths_match(self):
        photo, _ = photographed_page()
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "page.png"
            self.assertTrue(cv2.imwrite(str(source), photo))
            original = source.read_bytes()

            result = run_cli("image", str(source), "-o", str(source))

            self.assertEqual(result.returncode, 1)
            self.assertIn("different output file", result.stderr)
            self.assertEqual(source.read_bytes(), original)

    def test_video_command_prefers_sharp_frame_over_earlier_blurry_page(self):
        sharp, _ = photographed_page()
        blurry = cv2.GaussianBlur(sharp, (29, 29), 8)
        blank = np.full_like(sharp, 40)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "clip.avi"
            output = Path(folder) / "scan.jpg"
            if not write_clip(source, [blank, blurry, blurry, blurry, blurry, blurry, sharp]):
                self.skipTest("This OpenCV build cannot write MJPG video")

            self.assertIsNotNone(detect_page(blurry))
            result = run_cli("video", str(source), "-o", str(output), "--mode", "gray")

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Selected frame 7 (1-based)", result.stdout)
            scan = cv2.imread(str(output), cv2.IMREAD_UNCHANGED)
            self.assertEqual(scan.ndim, 2)
            self.assertGreater(scan.shape[0], scan.shape[1])

    def test_balanced_video_ranking_avoids_glare_and_sudden_corner_movement(self):
        sharp, _ = photographed_page()
        steady = cv2.GaussianBlur(sharp, (3, 3), 0.9)
        glared = sharp.copy()
        cv2.ellipse(glared, (320, 260), (94, 86), 0, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
        shifted = cv2.warpAffine(sharp, np.float32([[1, 0, -85], [0, 1, 0]]), (640, 520), borderValue=(35, 38, 42))
        cases = {
            "glare": ([glared, glared, steady, steady, steady], {1, 2}),
            "movement": ([steady, steady, shifted, steady, steady, steady], {3}),
        }
        with tempfile.TemporaryDirectory() as folder:
            for name, (frames, artifacts) in cases.items():
                with self.subTest(name=name):
                    source = Path(folder) / f"{name}.avi"
                    if not write_clip(source, frames):
                        self.skipTest("This OpenCV build cannot write MJPG video")
                    baseline = scan_video(source, 1, selection="sharpness")
                    balanced = scan_video(source, 1)
                    self.assertIn(baseline.frame_number, artifacts)
                    self.assertNotIn(balanced.frame_number, artifacts)
