import importlib.util
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "opencv-python" / "realtime-detection.py"
SCRIPT_SPEC = importlib.util.spec_from_file_location(
    "realtime_detection",
    SCRIPT_PATH
)
if SCRIPT_SPEC is None or SCRIPT_SPEC.loader is None:
    raise ImportError("Could not load realtime-detection.py for tests.")
REALTIME_DETECTION = importlib.util.module_from_spec(SCRIPT_SPEC)
SCRIPT_SPEC.loader.exec_module(REALTIME_DETECTION)


class SingleDetectionTests(unittest.TestCase):
    def test_selects_only_highest_confidence_box(self):
        boxes = [
            {"label": "daun", "confidence": 0.72},
            {"label": "kertas", "confidence": 0.94},
            {"label": "komponen", "confidence": 0.81},
        ]

        selected = REALTIME_DETECTION.select_single_detection(boxes)

        self.assertEqual(selected, [boxes[1]])

    def test_keeps_empty_result_empty(self):
        self.assertEqual(REALTIME_DETECTION.select_single_detection([]), [])


if __name__ == "__main__":
    unittest.main()
