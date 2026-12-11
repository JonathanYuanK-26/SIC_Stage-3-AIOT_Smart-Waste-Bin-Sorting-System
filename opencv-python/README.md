# Live ESP32-CAM object detection

Run this from the repository root to show the ESP32-CAM image with live Edge
Impulse FOMO bounding boxes:

```powershell
python opencv-python\realtime-detection.py --url http://<camera-ip>:81/stream
```

Press `q` in the OpenCV window to quit. The default source tries the MJPEG
stream first. If the camera closes that connection, it falls back to repeated
requests to `http://<camera-ip>/capture`; this fallback is live image polling,
not continuous video. Use `--source stream` to disable the fallback or
`--source capture` to use image polling directly. Adjust model confidence with
`--threshold 0.5`.
If the model returns multiple boxes, the program displays only the box with
the highest confidence in each frame.

The stream URL can be overridden with `--url` or `CAMERA_STREAM_URL`. The
dataset capture program uses `CAMERA_CAPTURE_URL` to override its `/capture`
endpoint.

The model runs on the PC in this Python program, not on the ESP32-CAM. If
`:81/stream` is reset but `/capture` works, check the ESP32 Serial Monitor for
`Camera capture failed` or `Send frame failed`. Confirm the camera's current IP
from the serial output and that the PC and camera are on the same Wi-Fi.
