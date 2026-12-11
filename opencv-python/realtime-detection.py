from __future__ import annotations

import argparse
import importlib.util
import os
import time
from typing import Protocol
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INFERENCE_PATH = PROJECT_ROOT / "dashboard-streamlit" / "inference.py"
MODEL_PATH = PROJECT_ROOT / "tflite-model" / "tflite_learn_1189857_6.tflite"
DEFAULT_STREAM_URL = os.environ.get(
    "CAMERA_STREAM_URL",
    "http://10.85.212.119:81/stream"
)
DEFAULT_SERIAL_PORT = os.environ.get("SERIAL_PORT")
DEFAULT_BAUDRATE = 115200
DEFAULT_SCAN_TIMEOUT = 5.0
DEFAULT_SORT_TIMEOUT = 5.0
CONFIRM_FRAMES = 2
CATEGORY_TO_COMMAND = {
    "Organik": "1",
    "Anorganik": "2",
    "Lainnya": "3",
}

INFERENCE_SPEC = importlib.util.spec_from_file_location(
    "dashboard_inference",
    INFERENCE_PATH
)
if INFERENCE_SPEC is None or INFERENCE_SPEC.loader is None:
    raise ImportError(f"Could not load shared inference code: {INFERENCE_PATH.name}")
INFERENCE_MODULE = importlib.util.module_from_spec(INFERENCE_SPEC)
INFERENCE_SPEC.loader.exec_module(INFERENCE_MODULE)
FomoDetector = INFERENCE_MODULE.FomoDetector
draw_detections = INFERENCE_MODULE.draw_detections
read_mjpeg_frame = INFERENCE_MODULE.read_mjpeg_frame

CAMERA_ERRORS = (
    urllib.error.URLError,
    TimeoutError,
    OSError,
    EOFError,
    ValueError,
    cv2.error,
)


class Detector(Protocol):
    def detect(
        self,
        frame: np.ndarray,
        threshold: float,
    ) -> list[dict[str, int | float | str]]: ...


class SerialConnection(Protocol):
    @property
    def in_waiting(self) -> int: ...

    def readline(self) -> bytes: ...

    def write(self, data: bytes) -> int | None: ...

    def flush(self) -> None: ...

    def close(self) -> None: ...


class SerialSorter:
    def __init__(
        self,
        connection: SerialConnection,
        scan_timeout: float = DEFAULT_SCAN_TIMEOUT,
        sort_timeout: float = DEFAULT_SORT_TIMEOUT,
        confirm_frames: int = CONFIRM_FRAMES,
    ) -> None:
        self.connection = connection
        self.scan_timeout = scan_timeout
        self.sort_timeout = sort_timeout
        self.confirm_frames = confirm_frames
        self.state = "IDLE"
        self._scan_started_at = 0.0
        self._sort_started_at = 0.0
        self._candidate_category: str | None = None
        self._candidate_hits = 0
        self._last_sent = ""

    @property
    def status_text(self) -> str:
        if self.state == "SORTING" and self._last_sent:
            return f"SORTING ({self._last_sent})"
        return self.state

    def _poll_incoming(self, now: float) -> None:
        while self.connection.in_waiting > 0:
            raw_line = self.connection.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if line == "SCAN" and self.state != "SORTING":
                self.state = "SCANNING"
                self._scan_started_at = now
                self._candidate_category = None
                self._candidate_hits = 0
                print("[SERIAL] ESP32 -> SCAN (menunggu deteksi objek...)")
            elif line == "DONE" and self.state == "SORTING":
                self.state = "IDLE"
                self._last_sent = ""
                print("[SERIAL] ESP32 -> DONE (kembali siaga)")

    def update(
        self,
        detections: list[dict[str, int | float | str]],
        now: float | None = None,
    ) -> str | None:
        current_time = time.monotonic() if now is None else now
        self._poll_incoming(current_time)

        if self.state == "SORTING":
            if current_time - self._sort_started_at >= self.sort_timeout:
                print("[SERIAL] Timeout menunggu DONE dari ESP32, kembali IDLE.")
                self.state = "IDLE"
                self._last_sent = ""
            return None

        if self.state != "SCANNING":
            return None

        if current_time - self._scan_started_at >= self.scan_timeout:
            print("[SERIAL] Timeout: tidak ada objek terdeteksi, kembali IDLE.")
            self.state = "IDLE"
            self._candidate_category = None
            self._candidate_hits = 0
            return None

        if not detections:
            self._candidate_category = None
            self._candidate_hits = 0
            return None

        category = str(detections[0].get("category", ""))
        command = CATEGORY_TO_COMMAND.get(category)
        if command is None:
            return None

        if category == self._candidate_category:
            self._candidate_hits += 1
        else:
            self._candidate_category = category
            self._candidate_hits = 1

        if self._candidate_hits < self.confirm_frames:
            return None

        self.connection.write(f"{command}\n".encode("ascii"))
        self.connection.flush()
        self.state = "SORTING"
        self._sort_started_at = current_time
        self._last_sent = f"{command}: {category}"
        self._candidate_category = None
        self._candidate_hits = 0
        label = detections[0].get("label", "?")
        print(f"[SERIAL] PC -> ESP32: '{command}' ({category} / {label})")
        return command

    def close(self) -> None:
        self.connection.close()


def open_serial_sorter(
    port: str,
    baudrate: int,
    scan_timeout: float,
) -> SerialSorter:
    try:
        import serial
    except ImportError as error:
        raise RuntimeError(
            "pyserial is required for --serial-port. Install with: pip install pyserial"
        ) from error

    connection = serial.Serial(port=port, baudrate=baudrate, timeout=0)
    print(f"Connected to ESP32 serial: {port} @ {baudrate} baud")
    return SerialSorter(connection, scan_timeout=scan_timeout)


def capture_url_for(stream_url: str) -> str:
    parsed = urllib.parse.urlsplit(stream_url)
    if parsed.scheme != "http" or parsed.hostname is None:
        raise ValueError("Camera URL must be a valid HTTP URL.")

    stream_port = parsed.port or 81
    capture_port = stream_port - 1
    if capture_port < 1:
        raise ValueError("Cannot determine the camera capture endpoint port.")

    hostname = parsed.hostname
    if ":" in hostname:
        hostname = f"[{hostname}]"
    netloc = hostname if capture_port == 80 else f"{hostname}:{capture_port}"
    return urllib.parse.urlunsplit(
        (parsed.scheme, netloc, "/capture", "", "")
    )


def decode_frame(jpeg_bytes: bytes) -> np.ndarray:
    frame = cv2.imdecode(
        np.frombuffer(jpeg_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )
    if frame is None:
        raise ValueError("Camera returned an invalid JPEG frame.")
    return frame


def select_single_detection(
    detections: list[dict[str, int | float | str]],
) -> list[dict[str, int | float | str]]:
    if not detections:
        return []
    return [
        max(detections, key=lambda item: float(item["confidence"]))
    ]


def show_detection(
    frame: np.ndarray,
    detections: list[dict[str, int | float | str]],
    fps: float,
    source_name: str,
    serial_status: str | None = None,
) -> bool:
    display = draw_detections(frame, detections)
    cv2.putText(
        display,
        f"{source_name} | {fps:.1f} FPS | Objects: {len(detections)}",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )
    next_y = 56
    if serial_status is not None:
        cv2.putText(
            display,
            f"Serial: {serial_status}",
            (10, next_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2
        )
        next_y += 26
    if not detections:
        cv2.putText(
            display,
            "No objects above confidence threshold",
            (10, next_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )
    cv2.imshow("ESP32-CAM - Live Object Detection", display)
    return cv2.waitKey(1) & 0xFF == ord("q")


def run_mjpeg_stream(
    stream_url: str,
    detector: Detector,
    threshold: float,
    timeout: float,
    sorter: SerialSorter | None = None,
) -> None:
    with urllib.request.urlopen(stream_url, timeout=timeout) as response:
        if response.headers.get_content_type() != "multipart/x-mixed-replace":
            raise ValueError(
                "Camera response is not MJPEG. Use the URL ending in :81/stream."
            )
        print(f"Connected to MJPEG stream: {stream_url}")
        previous_frame_time = time.perf_counter()

        while True:
            frame = decode_frame(read_mjpeg_frame(response))
            detections = select_single_detection(
                detector.detect(frame, threshold)
            )
            if sorter is not None:
                sorter.update(detections)
            now = time.perf_counter()
            fps = 1.0 / (now - previous_frame_time)
            previous_frame_time = now
            serial_status = sorter.status_text if sorter is not None else None
            if show_detection(frame, detections, fps, "MJPEG", serial_status):
                return


def read_capture_image(capture_url: str, timeout: float) -> bytes:
    with urllib.request.urlopen(capture_url, timeout=timeout) as response:
        if response.headers.get_content_type() != "image/jpeg":
            raise ValueError(
                "Camera capture endpoint did not return an image/jpeg response."
            )
        image_bytes = response.read()
    if not image_bytes:
        raise ValueError("Camera capture endpoint returned an empty image.")
    return image_bytes


def run_capture_polling(
    capture_url: str,
    detector: Detector,
    threshold: float,
    timeout: float,
    sorter: SerialSorter | None = None,
) -> None:
    print(f"Using repeated JPEG capture as live fallback: {capture_url}")
    previous_frame_time = time.perf_counter()

    while True:
        frame = decode_frame(read_capture_image(capture_url, timeout))
        detections = select_single_detection(
            detector.detect(frame, threshold)
        )
        if sorter is not None:
            sorter.update(detections)
        now = time.perf_counter()
        fps = 1.0 / (now - previous_frame_time)
        previous_frame_time = now
        serial_status = sorter.status_text if sorter is not None else None
        if show_detection(
            frame, detections, fps, "JPEG capture fallback", serial_status
        ):
            return


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run Edge Impulse FOMO detection continuously on an ESP32-CAM "
            "stream and show bounding boxes in an OpenCV window."
        )
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_STREAM_URL,
        help="MJPEG stream URL (default: CAMERA_STREAM_URL or configured camera)"
    )
    parser.add_argument(
        "--capture-url",
        help="Optional single-JPEG URL for fallback (normally inferred from --url)"
    )
    parser.add_argument(
        "--source",
        choices=("auto", "stream", "capture"),
        default="auto",
        help="Try MJPEG first and fall back to repeated JPEG captures by default"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Minimum FOMO confidence from 0 to 1 (default: 0.5)"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Camera connection/read timeout in seconds (default: 5)"
    )
    parser.add_argument(
        "--serial-port",
        default=DEFAULT_SERIAL_PORT,
        help="ESP32 serial port for 2-way sorting handshake (e.g. COM3)"
    )
    parser.add_argument(
        "--baudrate",
        type=int,
        default=DEFAULT_BAUDRATE,
        help=f"ESP32 serial baudrate (default: {DEFAULT_BAUDRATE})"
    )
    parser.add_argument(
        "--scan-timeout",
        type=float,
        default=DEFAULT_SCAN_TIMEOUT,
        help=f"Seconds to wait for an object after ESP32 sends SCAN (default: {DEFAULT_SCAN_TIMEOUT})"
    )
    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero")
    if args.scan_timeout <= 0:
        parser.error("--scan-timeout must be greater than zero")

    sorter: SerialSorter | None = None
    try:
        capture_url = args.capture_url or capture_url_for(args.url)
        detector = FomoDetector(MODEL_PATH)
        if args.serial_port:
            sorter = open_serial_sorter(
                args.serial_port, args.baudrate, args.scan_timeout
            )
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"ERROR: Could not prepare the detector, camera, or serial port: {error}")
        return 1

    try:
        if args.source == "capture":
            run_capture_polling(
                capture_url, detector, args.threshold, args.timeout, sorter
            )
        else:
            try:
                run_mjpeg_stream(
                    args.url, detector, args.threshold, args.timeout, sorter
                )
            except CAMERA_ERRORS as error:
                if args.source == "stream":
                    raise
                print(f"WARNING: MJPEG stream unavailable: {error}")
                print(
                    "Falling back to /capture. This is live image polling, "
                    "not a continuous MJPEG video stream."
                )
                run_capture_polling(
                    capture_url, detector, args.threshold, args.timeout, sorter
                )
    except CAMERA_ERRORS as error:
        print(f"ERROR: Camera connection or inference failed: {error}")
        print(
            "Check that the camera and PC are on the same Wi-Fi, that the IP "
            "matches the ESP32 Serial Monitor, and that the URL is "
            "'http://<camera-ip>:81/stream'."
        )
        if isinstance(error, ConnectionResetError):
            print(
                "The camera closed the stream connection before returning "
                "HTTP headers. Check the ESP32 Serial Monitor for "
                "'Camera capture failed' or 'Send frame failed'."
            )
        return 1
    finally:
        if sorter is not None:
            sorter.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
