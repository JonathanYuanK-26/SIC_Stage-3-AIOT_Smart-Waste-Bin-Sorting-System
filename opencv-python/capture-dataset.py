
import cv2
import os
from datetime import datetime

# =====================================
# CONFIGURATION
# =====================================

ESP32_URL = "http://192.168.1.18/capture"

DATASET_DIR = "dataset"

CLASSES = {
    "1": "daun",
    "2": "kulit_buah",
    "3": "tutup_botol",
    "4": "plastik_kresek",
    "5": "botol_plastik",
    "6": "kertas",
    "7": "kaleng",
    "8": "baterai",
    "9": "unknown",
}

# =====================================
# CREATE DATASET FOLDERS
# =====================================

for class_name in CLASSES.values():
    folder = os.path.join(DATASET_DIR, class_name)
    os.makedirs(folder, exist_ok=True)

# =====================================
# CONNECT TO ESP32-CAM
# =====================================

print("Connecting to ESP32-CAM...")

cap = cv2.VideoCapture(ESP32_URL)

if not cap.isOpened():
    print("ERROR: Cannot connect to ESP32-CAM")
    print("Check ESP32 IP address and stream URL.")
    exit()

print("Connected successfully!")

# =====================================
# MAIN PROGRAM
# =====================================

selected_class = None

print("\n========== DATASET CAPTURE ==========")

for key, class_name in CLASSES.items():
    print(f"{key} : {class_name}")

print("S : Save image")
print("Q : Quit")

print("=====================================\n")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to read camera frame")
        continue

    display = frame.copy()

    # Display selected class
    if selected_class is not None:

        cv2.putText(
            display,
            f"CLASS: {selected_class}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Waste Dataset Capture", display)

    key = cv2.waitKey(1) & 0xFF

    # Select class
    if chr(key) in CLASSES:
        selected_class = CLASSES[chr(key)]
        print("Selected class:", selected_class)

    # Save image
    elif key == ord("s"):

        if selected_class is None:
            print("Select a class first!")
            continue

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        filename = f"{selected_class}_{timestamp}.jpg"

        save_path = os.path.join(
            DATASET_DIR,
            selected_class,
            filename
        )

        cv2.imwrite(save_path, frame)

        print("Image saved:", save_path)

    # Quit
    elif key == ord("q"):
        break

# =====================================
# CLEANUP
# =====================================

cap.release()
cv2.destroyAllWindows()

print("Dataset capture finished.")
