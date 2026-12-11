import io
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

from inference import (
    CATEGORY_MAP,
    DetectionHistory,
    FomoDetector,
    decode_fomo_output,
    prepare_model_input,
    read_mjpeg_frame,
)


class InferenceHelpersTests(unittest.TestCase):
    def test_preprocessing_matches_fomo_input_and_center_crop(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        model_input, crop = prepare_model_input(frame)

        self.assertEqual(model_input.shape, (1, 1, 96, 96))
        self.assertEqual(model_input.dtype, np.float32)
        self.assertEqual(crop, (80, 0, 480, 480))

    def test_fomo_cells_become_category_bounding_boxes(self):
        output = np.zeros((1, 6, 12, 12), dtype=np.float32)
        output[0, 1, 3, 4] = 0.7
        output[0, 1, 3, 5] = 0.9
        output[0, 2, 7, 9] = 0.8

        detections = decode_fomo_output(
            output,
            (480, 640, 3),
            (80, 0, 480, 480),
            0.5
        )

        self.assertEqual(len(detections), 2)
        daun = next(item for item in detections if item["label"] == "daun")
        self.assertEqual(daun["category"], CATEGORY_MAP["daun"])
        self.assertEqual(
            (daun["x"], daun["y"], daun["width"], daun["height"]),
            (240, 120, 80, 40)
        )
        self.assertAlmostEqual(daun["confidence"], 0.9)

    def test_mjpeg_reader_uses_content_length(self):
        jpeg_bytes = b"\xff\xd8test-frame\xff\xd9"
        stream = io.BytesIO(
            b"\r\n--camera-boundary\r\n"
            b"Content-Type: image/jpeg\r\n"
            + f"Content-Length: {len(jpeg_bytes)}\r\n\r\n".encode("ascii")
            + jpeg_bytes
            + b"\r\n"
        )

        self.assertEqual(read_mjpeg_frame(stream), jpeg_bytes)

    def test_trained_tflite_model_runs_from_workspace_path(self):
        project_root = Path(__file__).resolve().parents[1]
        model_path = (
            project_root
            / "tflite-model"
            / "tflite_learn_1189857_6.tflite"
        )
        detector = FomoDetector(model_path)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        detections = detector.detect(frame, 0.5)

        self.assertIsInstance(detections, list)
        for detection in detections:
            self.assertIn(detection["label"], CATEGORY_MAP)
            self.assertGreaterEqual(detection["confidence"], 0.5)

    def test_detection_history_persists_rows_and_minute_counts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            history = DetectionHistory(Path(temp_dir) / "history.sqlite3")
            detected_at = datetime.now().astimezone().isoformat(
                timespec="milliseconds"
            )
            detection = {
                "label": "daun",
                "category": "Organik",
                "confidence": 0.9,
                "x": 20,
                "y": 30,
                "width": 40,
                "height": 50,
            }

            history.record(detected_at, [detection, detection])

            self.assertEqual(len(history.recent()), 2)
            self.assertEqual(history.counts_by_minute(hours=24)[0][2], 2)


if __name__ == "__main__":
    unittest.main()
