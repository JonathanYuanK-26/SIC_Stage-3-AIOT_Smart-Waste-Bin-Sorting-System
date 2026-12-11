
import os
import urllib.error
import urllib.request
import winsound
from datetime import datetime

import cv2
import numpy as np

# =====================================
# CONFIGURATION
# =====================================

ESP32_URL = os.environ.get(
    "CAMERA_CAPTURE_URL",
    "http://10.202.149.119/capture"
)

DATASET_DIR = "dataset"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

CLASSES = {
    "1": "daun",
    "2": "tutup_botol",
    "3": "plastik_kresek",
    "4": "kertas",
    "5": "baterai",
    "6": "komponen",
    "7": "background"
}


def read_camera_frame():
    with urllib.request.urlopen(ESP32_URL, timeout=5) as response:
        image_bytes = response.read()

    frame = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if frame is None:
        raise ValueError("ESP32-CAM returned an invalid JPEG image.")

    return frame


def count_category_images(class_name):
    folder = os.path.join(DATASET_DIR, class_name)
    with os.scandir(folder) as entries:
        return sum(
            1
            for entry in entries
            if entry.is_file()
            and os.path.splitext(entry.name)[1].lower() in IMAGE_EXTENSIONS
        )


def get_dataset_counts():
    return {
        class_name: count_category_images(class_name)
        for class_name in CLASSES.values()
    }


def print_dataset_counts(counts):
    print("\nSaved images by category:")
    for class_name in CLASSES.values():
        print(f"{class_name}: {counts[class_name]}")


def play_save_sound():
    try:
        winsound.Beep(1000, 250)
        winsound.Beep(1500, 350)
    except RuntimeError as error:
        print(f"WARNING: Could not play save sound: {error}")


# =====================================
# MAIN PROGRAM
# =====================================

def main():
    for class_name in CLASSES.values():
        folder = os.path.join(DATASET_DIR, class_name)
        os.makedirs(folder, exist_ok=True)

    image_counts = get_dataset_counts()
    print_dataset_counts(image_counts)

    selected_class = None
    frame = None

    print("\n========== DATASET CAPTURE ==========")

    for key, class_name in CLASSES.items():
        print(f"{key} : {class_name}")

    print("S : Capture and save image")
    print("Q : Quit")
    print("The camera is accessed only when S is pressed.")

    print("=====================================\n")

    try:
        while True:
            display = frame.copy() if frame is not None else np.zeros(
                (480, 640, 3),
                dtype=np.uint8
            )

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
                cv2.putText(
                    display,
                    f"SAVED: {image_counts[selected_class]}",
                    (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            prompt = (
                "Press S to capture another image"
                if frame is not None
                else "Press S to capture an image"
            )
            cv2.putText(
                display,
                prompt,
                (10, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow("Waste Dataset Capture", display)

            key = cv2.waitKey(50) & 0xFF

            if key == ord("q"):
                break

            if chr(key) in CLASSES:
                selected_class = CLASSES[chr(key)]
                print(
                    "Selected class:",
                    selected_class,
                    f"({image_counts[selected_class]} images)"
                )
                continue

            if key != ord("s"):
                continue

            if selected_class is None:
                print("Select a class first!")
                continue

            try:
                frame = read_camera_frame()
            except (urllib.error.URLError, TimeoutError, ValueError) as error:
                print(f"ERROR: Failed to capture frame from ESP32-CAM: {error}")
                print("Press S to retry or Q to quit.")
                continue

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{selected_class}_{timestamp}.jpg"
            save_path = os.path.join(
                DATASET_DIR,
                selected_class,
                filename
            )

            if not cv2.imwrite(save_path, frame):
                print("ERROR: Failed to save image:", save_path)
                continue

            play_save_sound()
            image_counts = get_dataset_counts()
            print("Image saved:", save_path)
            print_dataset_counts(image_counts)

    finally:
        cv2.destroyAllWindows()

    print("Dataset capture finished.")


if __name__ == "__main__":
    main()
