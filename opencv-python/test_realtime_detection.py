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


class FakeSerial:
    def __init__(self) -> None:
        self.incoming: list[bytes] = []
        self.written: list[bytes] = []
        self.closed = False

    @property
    def in_waiting(self) -> int:
        return sum(len(line) for line in self.incoming)

    def push_line(self, text: str) -> None:
        self.incoming.append(f"{text}\n".encode("utf-8"))

    def readline(self) -> bytes:
        if not self.incoming:
            return b""
        return self.incoming.pop(0)

    def write(self, data: bytes) -> int:
        self.written.append(data)
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class SerialSorterTests(unittest.TestCase):
    def test_ignores_detections_while_idle(self):
        conn = FakeSerial()
        sorter = REALTIME_DETECTION.SerialSorter(conn, confirm_frames=2)
        detection = [{"label": "daun", "category": "Organik", "confidence": 0.9}]

        self.assertIsNone(sorter.update(detection, now=1.0))
        self.assertIsNone(sorter.update(detection, now=1.1))
        self.assertEqual(conn.written, [])
        self.assertEqual(sorter.state, "IDLE")

    def test_full_scan_command_done_handshake(self):
        conn = FakeSerial()
        sorter = REALTIME_DETECTION.SerialSorter(conn, confirm_frames=2)
        detection = [{"label": "komponen", "category": "Lainnya", "confidence": 0.88}]

        conn.push_line("[KONVEYOR] 2.5 detik selesai -> Relay MATI.")
        conn.push_line("SCAN")

        # First matching frame confirms 1/2
        self.assertIsNone(sorter.update(detection, now=10.0))
        self.assertEqual(sorter.state, "SCANNING")
        self.assertEqual(conn.written, [])

        # Second matching frame confirms 2/2 and sends '3'
        self.assertEqual(sorter.update(detection, now=10.1), "3")
        self.assertEqual(conn.written, [b"3\n"])
        self.assertEqual(sorter.state, "SORTING")

        # Extra detections while sorting do not resend commands
        self.assertIsNone(sorter.update(detection, now=10.2))
        self.assertEqual(conn.written, [b"3\n"])

        # DONE returns sorter to IDLE
        conn.push_line("DONE")
        self.assertIsNone(sorter.update([], now=11.5))
        self.assertEqual(sorter.state, "IDLE")

    def test_maps_organik_and_anorganik_commands(self):
        for category, expected in (
            ("Organik", b"1\n"),
            ("Anorganik", b"2\n"),
            ("Lainnya", b"3\n"),
        ):
            conn = FakeSerial()
            sorter = REALTIME_DETECTION.SerialSorter(conn, confirm_frames=1)
            conn.push_line("SCAN")
            sorter.update(
                [{"label": "test", "category": category, "confidence": 0.95}],
                now=1.0,
            )
            self.assertEqual(conn.written, [expected])

    def test_scan_timeout_returns_to_idle(self):
        conn = FakeSerial()
        sorter = REALTIME_DETECTION.SerialSorter(conn, scan_timeout=3.0)
        conn.push_line("SCAN")

        self.assertIsNone(sorter.update([], now=1.0))
        self.assertEqual(sorter.state, "SCANNING")

        self.assertIsNone(sorter.update([], now=4.1))
        self.assertEqual(sorter.state, "IDLE")
        self.assertEqual(conn.written, [])


if __name__ == "__main__":
    unittest.main()
