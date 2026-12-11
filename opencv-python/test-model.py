from __future__ import annotations

import argparse
import csv
from importlib.util import module_from_spec, spec_from_file_location
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INFERENCE_PATH = PROJECT_ROOT / "dashboard-streamlit" / "inference.py"
INFERENCE_SPEC = spec_from_file_location("dashboard_inference", INFERENCE_PATH)
if INFERENCE_SPEC is None or INFERENCE_SPEC.loader is None:
    raise ImportError(f"Could not load shared inference code: {INFERENCE_PATH.name}")
INFERENCE_MODULE = module_from_spec(INFERENCE_SPEC)
INFERENCE_SPEC.loader.exec_module(INFERENCE_MODULE)
FomoDetector = INFERENCE_MODULE.FomoDetector
LABELS = INFERENCE_MODULE.LABELS

MODEL_PATH = PROJECT_ROOT / "tflite-model" / "tflite_learn_1189857_6.tflite"
DEFAULT_DATASET = PROJECT_ROOT / "dataset"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
NO_DETECTION = "no_detection"


def printable_path(path: Path) -> str:
    return printable_text(str(path))


def printable_text(text: str) -> str:
    return text.encode("ascii", errors="backslashreplace").decode("ascii")


def image_paths_by_label(dataset_dir: Path) -> tuple[dict[str, list[Path]], list[str]]:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    images_by_label = {label: [] for label in LABELS}
    skipped_folders = []

    for folder in sorted(dataset_dir.iterdir()):
        if not folder.is_dir():
            continue

        files = sorted(
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if folder.name not in images_by_label:
            if files:
                skipped_folders.append(
                    printable_text(f"{folder.name} ({len(files)} images)")
                )
            continue
        images_by_label[folder.name].extend(files)

    return images_by_label, skipped_folders


def evaluate_dataset(
    detector: FomoDetector,
    images_by_label: dict[str, list[Path]],
    dataset_dir: Path,
    threshold: float,
    max_images: int | None,
) -> tuple[list[dict[str, object]], int]:
    samples = [
        (label, image_path)
        for label in LABELS
        for image_path in images_by_label[label]
    ]
    if max_images is not None:
        samples = samples[:max_images]

    results = []
    unreadable_count = 0

    for index, (true_label, image_path) in enumerate(samples, start=1):
        try:
            image_data = np.frombuffer(image_path.read_bytes(), dtype=np.uint8)
        except OSError:
            image_data = np.empty(0, dtype=np.uint8)
        frame = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        if frame is None:
            print(
                "WARNING: Could not read image; skipping: "
                f"{printable_path(image_path)}"
            )
            unreadable_count += 1
            continue

        detections = detector.detect(frame, threshold)
        if detections:
            best_detection = max(
                detections,
                key=lambda detection: float(detection["confidence"])
            )
            predicted_label = str(best_detection["label"])
            confidence = float(best_detection["confidence"])
        else:
            predicted_label = NO_DETECTION
            confidence = 0.0

        results.append({
            "image": str(image_path.relative_to(dataset_dir)),
            "true_label": true_label,
            "predicted_label": predicted_label,
            "confidence": confidence,
            "box_count": len(detections),
            "correct": predicted_label == true_label,
        })

        if index % 25 == 0 or index == len(samples):
            print(f"Evaluated {index}/{len(samples)} images")

    return results, unreadable_count


def print_metrics(results: list[dict[str, object]]) -> None:
    labels = (*LABELS, NO_DETECTION)
    confusion = {
        true_label: Counter()
        for true_label in LABELS
    }

    for result in results:
        true_label = str(result["true_label"])
        predicted_label = str(result["predicted_label"])
        confusion[true_label][predicted_label] += 1

    total = len(results)
    correct = sum(bool(result["correct"]) for result in results)
    detected = sum(
        result["predicted_label"] != NO_DETECTION
        for result in results
    )
    top_confidences = [
        float(result["confidence"])
        for result in results
        if result["predicted_label"] != NO_DETECTION
    ]
    accuracy = correct / total if total else 0.0
    detection_rate = detected / total if total else 0.0

    print("\nImage-level evaluation")
    print(f"Images evaluated: {total}")
    print(f"Correct predictions: {correct}/{total} ({accuracy:.1%})")
    print(f"Images with detections: {detected}/{total} ({detection_rate:.1%})")
    if top_confidences:
        mean_confidence = sum(top_confidences) / len(top_confidences)
        print(f"Mean top-detection confidence: {mean_confidence:.1%}")

    print("\nPer-class metrics")
    print(f"{'Label':<18} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Images':>8}")
    f1_scores = []

    for label in LABELS:
        true_positive = confusion[label][label]
        false_positive = sum(
            confusion[other_label][label]
            for other_label in LABELS
            if other_label != label
        )
        false_negative = sum(confusion[label][prediction] for prediction in labels) - true_positive
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        support = sum(confusion[label].values())
        f1_scores.append(f1)
        print(f"{label:<18} {precision:>9.1%} {recall:>9.1%} {f1:>9.1%} {support:>8}")

    macro_f1 = sum(f1_scores) / len(f1_scores)
    print(f"{'Macro average':<18} {'':>10} {'':>10} {macro_f1:>9.1%} {total:>8}")

    print("\nConfusion matrix (rows = folder label, columns = prediction)")
    print(f"{'True / Pred':<18}" + "".join(f"{label:>18}" for label in labels))
    for true_label in LABELS:
        values = "".join(
            f"{confusion[true_label][predicted_label]:>18}"
            for predicted_label in labels
        )
        print(f"{true_label:<18}{values}")


def write_csv_report(report_path: Path, results: list[dict[str, object]]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        "image",
        "true_label",
        "predicted_label",
        "confidence",
        "box_count",
        "correct",
    )
    with report_path.open("w", newline="", encoding="utf-8-sig") as report_file:
        writer = csv.DictWriter(report_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the Edge Impulse FOMO TFLite model against labeled image folders."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"Dataset root with one folder per class (default: {DEFAULT_DATASET})"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="FOMO detection confidence threshold (default: 0.5)"
    )
    parser.add_argument(
        "--max-images",
        type=int,
        help="Optional limit for a quick smoke test"
    )
    parser.add_argument(
        "--csv",
        type=Path,
        help="Optional path for per-image prediction results"
    )
    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0.0 and 1.0")
    if args.max_images is not None and args.max_images <= 0:
        parser.error("--max-images must be greater than zero")

    try:
        images_by_label, skipped_folders = image_paths_by_label(
            args.dataset.resolve()
        )
    except FileNotFoundError as error:
        parser.error(str(error))

    total_images = sum(len(paths) for paths in images_by_label.values())
    if not total_images:
        parser.error(
            f"No supported images found in folders matching model labels: "
            f"{', '.join(LABELS)}"
        )

    print(f"Model: {MODEL_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Dataset: {printable_path(args.dataset.resolve())}")
    print(f"Threshold: {args.threshold:.2f}")
    print("Images per model label:")
    for label in LABELS:
        print(f"  {label}: {len(images_by_label[label])}")
    for skipped_folder in skipped_folders:
        print(f"Skipping unsupported folder: {skipped_folder}")

    try:
        detector = FomoDetector(MODEL_PATH)
    except (OSError, RuntimeError, cv2.error) as error:
        parser.error(f"Could not load Edge Impulse model: {error}")

    results, unreadable_count = evaluate_dataset(
        detector,
        images_by_label,
        args.dataset.resolve(),
        args.threshold,
        args.max_images
    )
    print_metrics(results)
    if unreadable_count:
        print(f"Unreadable images skipped: {unreadable_count}")

    if args.csv:
        write_csv_report(args.csv.resolve(), results)
        print(
            "\nPer-image report saved to: "
            f"{printable_path(args.csv.resolve())}"
        )

    print(
        "\nNote: These are image-level metrics using the folder name as the "
        "ground-truth label and the highest-confidence detected box as the "
        "prediction. This dataset has no bounding-box annotations, so this "
        "does not measure localization quality or mAP. Use held-out test "
        "images for an unbiased estimate; training images produce optimistic "
        "scores."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
