# Smart Waste Bin AI Dashboard

The dashboard reads the ESP32-CAM MJPEG stream and runs the Edge Impulse FOMO
TFLite model on the PC. The camera firmware can remain a stream server; the
dashboard uses the model from `tflite-model/tflite_learn_1189857_6.tflite`.

## Run

From the repository root:

```powershell
python -m pip install -r dashboard-streamlit\requirements.txt
streamlit run dashboard-streamlit\app.py
```

In the sidebar, set the camera URL to `http://<camera-ip>:81/stream`, then
select **Mulai stream & deteksi**. The default IP is copied from the capture
script and can be changed in the dashboard.

The dashboard shows the annotated stream, current-frame object count,
classification label, category, confidence, detection timestamp, detections
per minute for the last 24 hours, and recent history. History is stored in
`dashboard-streamlit/detections.sqlite3`.

The current category mapping is `daun` and `kertas` to **Organik**,
`plastik_kresek` and `tutup_botol` to **Anorganik**, and `komponen` to
**Lainnya**. The model does not enable object tracking, so history and charts
count detections per processed frame rather than unique physical objects.
