from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from inference import (
    CATEGORY_MAP,
    CameraInferenceService,
    DetectionHistory,
)

st.set_page_config(
    page_title="Smart Waste Bin — AI Dashboard",
    page_icon="♻️",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "tflite-model" / "tflite_learn_1189857_6.tflite"
DATABASE_PATH = Path(__file__).resolve().parent / "detections.sqlite3"
DEFAULT_STREAM_URL = os.environ.get(
    "CAMERA_STREAM_URL",
    "http://10.85.212.119:81/stream"
)


@st.cache_resource
def get_history(database_path: str) -> DetectionHistory:
    return DetectionHistory(Path(database_path))


def render_dashboard(
    service: CameraInferenceService,
    history: DetectionHistory,
) -> None:
    snapshot = service.snapshot()
    st.subheader("Live camera dan bounding box")
    st.caption(f"Status: {snapshot['status']}")
    if snapshot["error"]:
        st.error(f"Koneksi/inferensi: {snapshot['error']}")

    frame = snapshot["frame"]
    if frame is None:
        st.info("Tekan **Mulai stream & deteksi** untuk menghubungkan kamera.")
    else:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        st.image(frame_rgb, channels="RGB", use_container_width=True)

    detections = snapshot["detections"]
    counts_by_category = Counter(
        str(detection["category"]) for detection in detections
    )
    chart_rows = history.counts_by_minute(hours=24)
    total_24h = sum(row[2] for row in chart_rows)
    confidences = [
        float(detection["confidence"]) for detection in detections
    ]

    metrics = st.columns(4)
    metrics[0].metric("Objek di frame terbaru", len(detections))
    metrics[1].metric("Deteksi terekam (24 jam)", total_24h)
    metrics[2].metric(
        "Confidence tertinggi",
        f"{max(confidences):.1%}" if confidences else "—"
    )
    metrics[3].metric("Timestamp deteksi", snapshot["timestamp"] or "—")

    category_columns = st.columns(3)
    for column, category in zip(
        category_columns,
        ("Organik", "Anorganik", "Lainnya")
    ):
        column.metric(category, counts_by_category.get(category, 0))

    st.caption(
        "Jumlah frame terbaru adalah jumlah bounding box saat ini. "
        "Riwayat dan grafik mencatat deteksi per frame, bukan objek unik "
        "(model ini tidak mengaktifkan object tracking)."
    )

    st.subheader("Hasil klasifikasi AI")
    if detections:
        current_results = pd.DataFrame([
            {
                "Label": detection["label"],
                "Kategori": detection["category"],
                "Confidence": f"{float(detection['confidence']):.1%}",
                "X": detection["x"],
                "Y": detection["y"],
                "Lebar": detection["width"],
                "Tinggi": detection["height"],
            }
            for detection in detections
        ])
        st.dataframe(current_results, hide_index=True, use_container_width=True)
    else:
        st.info("Belum ada objek yang melewati confidence threshold.")

    st.subheader("Grafik jumlah deteksi per menit (24 jam)")
    if chart_rows:
        chart = pd.DataFrame(
            chart_rows,
            columns=("Waktu", "Kategori", "Jumlah")
        )
        chart = chart.pivot_table(
            index="Waktu",
            columns="Kategori",
            values="Jumlah",
            aggfunc="sum",
            fill_value=0
        )
        st.line_chart(chart, use_container_width=True)
    else:
        st.info("Grafik akan terisi setelah ada deteksi.")

    st.subheader("Riwayat klasifikasi terbaru")
    recent = history.recent(limit=100)
    if recent:
        history_table = pd.DataFrame(recent)
        history_table["Confidence"] = history_table["Confidence"].map(
            lambda value: f"{float(value):.1%}"
        )
        st.dataframe(history_table, hide_index=True, use_container_width=True)
    else:
        st.info("Belum ada riwayat deteksi.")


st.title("AI Smart Waste Bin Dashboard")
st.caption(
    "Edge Impulse FOMO TFLite · 96×96 grayscale · inference berjalan di PC"
)

with st.sidebar:
    st.header("Pengaturan")
    stream_url = st.text_input("URL stream kamera", value=DEFAULT_STREAM_URL)
    threshold = st.slider(
        "Confidence threshold",
        min_value=0.1,
        max_value=0.95,
        value=0.5,
        step=0.05
    )
    st.caption(f"Model: `{MODEL_PATH.name}`")
    category_summary = "; ".join(
        f"{label} = {category}"
        for label, category in CATEGORY_MAP.items()
    )
    st.caption(f"Kategori: {category_summary}.")

if not stream_url.startswith(("http://", "https://")):
    st.error("URL stream harus diawali dengan http:// atau https://.")
    st.stop()

history = get_history(str(DATABASE_PATH))
service = st.session_state.get("camera_service")
if service is None or service.stream_url != stream_url:
    if service is not None:
        service.stop()
    try:
        service = CameraInferenceService(
            stream_url=stream_url,
            model_path=MODEL_PATH,
            history=history,
            threshold=threshold
        )
    except (OSError, RuntimeError, cv2.error) as error:
        st.error(f"Gagal memuat model Edge Impulse: {error}")
        st.stop()
    st.session_state["camera_service"] = service

service.set_threshold(threshold)

start_column, stop_column = st.sidebar.columns(2)
if start_column.button("Mulai stream & deteksi", use_container_width=True):
    service.start()
if stop_column.button("Stop", use_container_width=True):
    service.stop()

if service.is_running:
    st.sidebar.success("Stream aktif")
else:
    st.sidebar.info("Stream berhenti")

st.fragment(run_every=1.0)(render_dashboard)(service, history)
