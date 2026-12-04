import cv2

from src.config import (
    IMAGE_PATH,
    OUTPUT_DIR,
    DEVICE
)

from src.detector import WasteDetector

from src.visualization import (
    draw_detections,
    draw_statistics
)


def main():

    image = cv2.imread(
        str(IMAGE_PATH)
    )

    if image is None:

        raise FileNotFoundError(
            f"Image not found: {IMAGE_PATH}"
        )

    detector = WasteDetector()

    # Warm up both inference stages when possible
    detector.detect(image)

    detections = detector.detect(image)

    print("\n" + "=" * 60)

    print("HYBRID WASTE DETECTION RESULTS")

    print("=" * 60)

    print(f"Device: {DEVICE}")

    print(
        f"YOLO candidates: "
        f"{detector.last_window_count}"
    )

    print(
        f"Rejected candidates: "
        f"{detector.last_rejected_count}"
    )

    print(
        f"Detected objects: "
        f"{len(detections)}"
    )

    for index, detection in enumerate(detections):

        print(

            f"{index + 1}. "

            f"YOLO: {detection['yolo_label']} "

            f"({detection['yolo_confidence']:.2%}) "

            f"-> "

            f"Waste: {detection['label']} "

            f"({detection['confidence']:.2%})"
        )

    print("\nPerformance:")

    for key, value in detector.timings.items():

        print(f"{key}: {value:.2f} ms")

    output = draw_detections(
        image,
        detections
    )

    statistics = {

        "Model": "YOLO11n + MobileNetV3",

        "Device": str(DEVICE),

        "Objects": len(detections),

        "YOLO":
            f"{detector.timings['yolo_inference_ms']:.1f} ms",

        "Classifier":
            f"{detector.timings['classification_ms']:.1f} ms",

        "Total":
            f"{detector.timings['total_ms']:.1f} ms"
    }

    output = draw_statistics(
        output,
        statistics
    )

    output_path = (
        OUTPUT_DIR / "hybrid_detection.jpg"
    )

    if not cv2.imwrite(
        str(output_path),
        output
    ):

        raise RuntimeError("Unable to save output")

    print(f"\nSaved output: {output_path}")

    window_name = "Hybrid Image Detection"

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL
    )

    cv2.imshow(
        window_name,
        output
    )

    try:

        while True:

            key = cv2.waitKey(30) & 0xFF

            if key in (ord("q"), 27):

                break

            try:

                if cv2.getWindowProperty(

                    window_name,

                    cv2.WND_PROP_VISIBLE

                ) < 1:

                    break

            except cv2.error:

                break

    finally:

        cv2.destroyAllWindows()


if __name__ == "__main__":

    main()