from __future__ import annotations

import os
import sqlite3
import tempfile
import threading
import urllib.error
import urllib.request
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np

INPUT_SIZE = 96
GRID_SIZE = 12
CELL_SIZE = INPUT_SIZE // GRID_SIZE
LABELS = ("daun", "kertas", "komponen", "plastik_kresek", "tutup_botol")
CATEGORY_MAP = {
    "daun": "Organik",
    "kertas": "Organik",
    "komponen": "Lainnya",
    "plastik_kresek": "Anorganik",
    "tutup_botol": "Anorganik",
}
CATEGORY_COLORS = {
    "Organik": (60, 180, 75),
    "Anorganik": (255, 144, 30),
    "Lainnya": (180, 80, 180),
}


def prepare_model_input(
    frame: np.ndarray,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    if frame is None or frame.ndim != 3:
        raise ValueError("Camera frame must be a color image.")

    frame_height, frame_width = frame.shape[:2]
    if frame_width > frame_height:
        crop_width = INPUT_SIZE * frame_height // INPUT_SIZE
        crop_height = frame_height
    else:
        crop_width = frame_width
        crop_height = INPUT_SIZE * frame_width // INPUT_SIZE

    crop_x = (frame_width - crop_width) // 2
    crop_y = (frame_height - crop_height) // 2
    crop = frame[
        crop_y:crop_y + crop_height,
        crop_x:crop_x + crop_width
    ]
    resized = cv2.resize(
        crop,
        (INPUT_SIZE, INPUT_SIZE),
        interpolation=cv2.INTER_LINEAR
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    grayscale = (
        0.299 * rgb[:, :, 0]
        + 0.587 * rgb[:, :, 1]
        + 0.114 * rgb[:, :, 2]
    ) / 255.0
    model_input = grayscale[np.newaxis, np.newaxis, :, :].astype(np.float32)

    return model_input, (crop_x, crop_y, crop_width, crop_height)


def decode_fomo_output(
    output: np.ndarray,
    frame_shape: tuple[int, ...],
    crop: tuple[int, int, int, int],
    threshold: float,
) -> list[dict[str, int | float | str]]:
    expected_shape = (1, len(LABELS) + 1, GRID_SIZE, GRID_SIZE)
    if output.shape != expected_shape:
        raise ValueError(
            f"Unexpected FOMO output shape {output.shape}; expected {expected_shape}."
        )

    frame_height, frame_width = frame_shape[:2]
    crop_x, crop_y, crop_width, crop_height = crop
    scale_x = crop_width / INPUT_SIZE
    scale_y = crop_height / INPUT_SIZE
    detections: list[dict[str, int | float | str]] = []

    for label_index, label in enumerate(LABELS, start=1):
        scores = output[0, label_index]
        mask = (scores >= threshold).astype(np.uint8)
        component_count, component_map, stats, _ = cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )

        for component_id in range(1, component_count):
            grid_x, grid_y, grid_width, grid_height, _ = stats[component_id]
            component_scores = scores[component_map == component_id]
            confidence = float(component_scores.max())

            left = crop_x + round(grid_x * CELL_SIZE * scale_x)
            top = crop_y + round(grid_y * CELL_SIZE * scale_y)
            right = crop_x + round(
                (grid_x + grid_width) * CELL_SIZE * scale_x
            )
            bottom = crop_y + round(
                (grid_y + grid_height) * CELL_SIZE * scale_y
            )
            left = max(0, min(frame_width - 1, left))
            top = max(0, min(frame_height - 1, top))
            right = max(left + 1, min(frame_width, right))
            bottom = max(top + 1, min(frame_height, bottom))

            detections.append({
                "label": label,
                "category": CATEGORY_MAP[label],
                "confidence": confidence,
                "x": left,
                "y": top,
                "width": right - left,
                "height": bottom - top,
            })

    return detections


class FomoDetector:
    def __init__(self, model_path: Path):
        if not model_path.is_file():
            raise FileNotFoundError(f"TFLite model not found: {model_path}")

        if os.name == "nt" and not str(model_path).isascii():
            with tempfile.TemporaryDirectory(prefix="ei_tflite_") as directory:
                temporary_model = Path(directory) / "model.tflite"
                temporary_model.write_bytes(model_path.read_bytes())
                self._net = cv2.dnn.readNetFromTFLite(str(temporary_model))
        else:
            self._net = cv2.dnn.readNetFromTFLite(str(model_path))

        if self._net.empty():
            raise RuntimeError(f"Could not load TFLite model: {model_path}")

    def detect(
        self,
        frame: np.ndarray,
        threshold: float,
    ) -> list[dict[str, int | float | str]]:
        model_input, crop = prepare_model_input(frame)
        self._net.setInput(model_input)
        output = self._net.forward()
        return decode_fomo_output(output, frame.shape, crop, threshold)


def draw_detections(
    frame: np.ndarray,
    detections: list[dict[str, int | float | str]],
) -> np.ndarray:
    annotated = frame.copy()

    for detection in detections:
        category = str(detection["category"])
        color = CATEGORY_COLORS[category]
        x = int(detection["x"])
        y = int(detection["y"])
        width = int(detection["width"])
        height = int(detection["height"])
        confidence = float(detection["confidence"])
        label = f"{detection['label']} | {category} | {confidence:.0%}"

        cv2.rectangle(
            annotated,
            (x, y),
            (x + width, y + height),
            color,
            2
        )
        text_y = max(y - 8, 18)
        cv2.putText(
            annotated,
            label,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    return annotated


def read_mjpeg_frame(response: BinaryIO) -> bytes:
    while True:
        boundary = response.readline()
        if not boundary:
            raise EOFError("Camera MJPEG stream ended.")
        if boundary.strip().startswith(b"--"):
            break

    headers: dict[str, str] = {}
    while True:
        line = response.readline()
        if not line:
            raise EOFError("Camera stream ended while reading frame headers.")
        if not line.strip():
            break
        if b":" in line:
            name, value = line.decode("ascii", errors="ignore").split(":", 1)
            headers[name.strip().lower()] = value.strip()

    try:
        content_length = int(headers["content-length"])
    except (KeyError, ValueError) as error:
        raise ValueError("Camera frame is missing a valid Content-Length.") from error

    if content_length <= 0:
        raise ValueError("Camera returned an empty MJPEG frame.")

    jpeg_bytes = response.read(content_length)
    if len(jpeg_bytes) != content_length:
        raise EOFError("Camera stream returned a truncated frame.")

    return jpeg_bytes


class DetectionHistory:
    def __init__(self, database_path: Path):
        self._database_path = database_path
        database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(database_path)) as connection:
            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS detections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        detected_at TEXT NOT NULL,
                        label TEXT NOT NULL,
                        category TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        x INTEGER NOT NULL,
                        y INTEGER NOT NULL,
                        width INTEGER NOT NULL,
                        height INTEGER NOT NULL
                    )
                    """
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS detections_detected_at "
                    "ON detections(detected_at)"
                )

    def record(
        self,
        detected_at: str,
        detections: list[dict[str, int | float | str]],
    ) -> None:
        if not detections:
            return

        rows = [
            (
                detected_at,
                detection["label"],
                detection["category"],
                detection["confidence"],
                detection["x"],
                detection["y"],
                detection["width"],
                detection["height"],
            )
            for detection in detections
        ]
        with closing(sqlite3.connect(self._database_path, timeout=5)) as connection:
            with connection:
                connection.executemany(
                    """
                    INSERT INTO detections (
                        detected_at, label, category, confidence,
                        x, y, width, height
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows
                )

    def recent(self, limit: int = 100) -> list[dict[str, object]]:
        with closing(sqlite3.connect(self._database_path, timeout=5)) as connection:
            with connection:
                rows = connection.execute(
                    """
                    SELECT detected_at, label, category, confidence, x, y, width, height
                    FROM detections
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,)
                ).fetchall()

        columns = (
            "Timestamp",
            "AI classification",
            "Category",
            "Confidence",
            "X",
            "Y",
            "Width",
            "Height",
        )
        return [dict(zip(columns, row)) for row in rows]

    def counts_by_minute(self, hours: int = 24) -> list[tuple[str, str, int]]:
        since = (
            datetime.now().astimezone() - timedelta(hours=hours)
        ).isoformat(timespec="milliseconds")
        with closing(sqlite3.connect(self._database_path, timeout=5)) as connection:
            with connection:
                return connection.execute(
                    """
                    SELECT substr(detected_at, 1, 16) AS minute, category, COUNT(*)
                    FROM detections
                    WHERE detected_at >= ?
                    GROUP BY minute, category
                    ORDER BY minute
                    """,
                    (since,)
                ).fetchall()


class CameraInferenceService:
    def __init__(
        self,
        stream_url: str,
        model_path: Path,
        history: DetectionHistory,
        threshold: float = 0.5,
    ):
        self.stream_url = stream_url
        self._detector = FomoDetector(model_path)
        self._history = history
        self._threshold = threshold
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._response = None
        self._status = "Stopped"
        self._error: str | None = None
        self._frame: np.ndarray | None = None
        self._detections: list[dict[str, int | float | str]] = []
        self._timestamp: str | None = None

    @property
    def is_running(self) -> bool:
        return (
            self._thread is not None
            and self._thread.is_alive()
            and not self._stop_event.is_set()
        )

    def set_threshold(self, threshold: float) -> None:
        with self._lock:
            self._threshold = threshold

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._status = "Connecting to camera"
            self._error = None
            self._thread = threading.Thread(
                target=self._run,
                name="camera-inference",
                daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            response = self._response
            thread = self._thread
        if response is not None:
            response.close()
        if thread is not None:
            thread.join(timeout=1)
        with self._lock:
            if thread is None or not thread.is_alive():
                self._status = "Stopped"
                self._error = None

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            frame = self._frame.copy() if self._frame is not None else None
            return {
                "status": self._status,
                "error": self._error,
                "frame": frame,
                "detections": [detection.copy() for detection in self._detections],
                "timestamp": self._timestamp,
            }

    def _set_status(self, status: str, error: str | None = None) -> None:
        with self._lock:
            self._status = status
            self._error = error

    def _run(self) -> None:
        expected_errors = (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            EOFError,
            ValueError,
            cv2.error,
            sqlite3.Error,
        )

        while not self._stop_event.is_set():
            response = None
            try:
                response = urllib.request.urlopen(self.stream_url, timeout=5)
                if response.headers.get_content_type() != "multipart/x-mixed-replace":
                    raise ValueError(
                        "Camera response is not an MJPEG stream. "
                        "Use the camera URL ending in :81/stream."
                    )

                with self._lock:
                    self._response = response
                    self._status = "Camera connected"
                    self._error = None

                while not self._stop_event.is_set():
                    jpeg_bytes = read_mjpeg_frame(response)
                    frame = cv2.imdecode(
                        np.frombuffer(jpeg_bytes, dtype=np.uint8),
                        cv2.IMREAD_COLOR
                    )
                    if frame is None:
                        raise ValueError("Camera returned an invalid JPEG frame.")

                    with self._lock:
                        threshold = self._threshold
                    detections = self._detector.detect(frame, threshold)
                    detected_at = datetime.now().astimezone().isoformat(
                        timespec="milliseconds"
                    )
                    self._history.record(detected_at, detections)
                    annotated = draw_detections(frame, detections)

                    with self._lock:
                        self._frame = annotated
                        self._detections = detections
                        self._timestamp = detected_at
                        self._status = "Detecting"
                        self._error = None
            except expected_errors as error:
                if not self._stop_event.is_set():
                    self._set_status(
                        "Camera disconnected; reconnecting",
                        str(error)
                    )
            finally:
                with self._lock:
                    if self._response is response:
                        self._response = None
                if response is not None:
                    response.close()

            if not self._stop_event.is_set():
                self._stop_event.wait(2)

        self._set_status("Stopped")
