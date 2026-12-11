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
    if not detections:
        cv2.putText(
            display,
            "No objects above confidence threshold",
            (10, 56),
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
            now = time.perf_counter()
            fps = 1.0 / (now - previous_frame_time)
            previous_frame_time = now
            if show_detection(frame, detections, fps, "MJPEG"):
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
) -> None:
    print(f"Using repeated JPEG capture as live fallback: {capture_url}")
    previous_frame_time = time.perf_counter()

    while True:
        frame = decode_frame(read_capture_image(capture_url, timeout))
        detections = select_single_detection(
            detector.detect(frame, threshold)
        )
        now = time.perf_counter()
        fps = 1.0 / (now - previous_frame_time)
        previous_frame_time = now
        if show_detection(frame, detections, fps, "JPEG capture fallback"):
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
    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero")

    try:
        capture_url = args.capture_url or capture_url_for(args.url)
        detector = FomoDetector(MODEL_PATH)
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"ERROR: Could not prepare the detector or camera URL: {error}")
        return 1

    try:
        if args.source == "capture":
            run_capture_polling(
                capture_url, detector, args.threshold, args.timeout
            )
        else:
            try:
                run_mjpeg_stream(args.url, detector, args.threshold, args.timeout)
            except CAMERA_ERRORS as error:
                if args.source == "stream":
                    raise
                print(f"WARNING: MJPEG stream unavailable: {error}")
                print(
                    "Falling back to /capture. This is live image polling, "
                    "not a continuous MJPEG video stream."
                )
                run_capture_polling(
                    capture_url, detector, args.threshold, args.timeout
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
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
