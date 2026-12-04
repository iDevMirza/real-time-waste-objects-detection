import math

from ultralytics import YOLO

from src.config import (
    YOLO_MODEL_PATH,
    YOLO_DEVICE,
    YOLO_IMAGE_SIZE,
    YOLO_CONFIDENCE,
    YOLO_IOU_THRESHOLD,
    YOLO_ALLOWED_CLASSES,
    MAX_DETECTIONS,
    MIN_BOX_SIZE,
    USE_FP16
)


class YOLOLocalizer:

    def __init__(self):

        if not YOLO_MODEL_PATH.exists():

            raise FileNotFoundError(
                f"YOLO model not found: "
                f"{YOLO_MODEL_PATH}"
            )

        print("[YOLO] Loading model...", flush=True)

        self.model = YOLO(
            str(YOLO_MODEL_PATH),
            task="detect"
        )

        self.names = self.model.names

        # Support pretrained COCO or a future
        # single-class waste localisation model.
        allowed_names = YOLO_ALLOWED_CLASSES | {
            "waste"
        }

        self.allowed_class_ids = [
            class_id
            for class_id, name in self.names.items()
            if name.lower() in allowed_names
        ]

        if not self.allowed_class_ids:

            raise RuntimeError(
                "No allowed object classes found."
            )

        print(
            "[YOLO] Allowed classes:",
            [
                self.names[i]
                for i in self.allowed_class_ids
            ],
            flush=True
        )


    def detect(self, image):

        if image is None or image.size == 0:
            return []

        height, width = image.shape[:2]

        results = self.model.predict(
            source=image,
            imgsz=YOLO_IMAGE_SIZE,
            conf=YOLO_CONFIDENCE,
            iou=YOLO_IOU_THRESHOLD,
            device=YOLO_DEVICE,
            classes=self.allowed_class_ids,
            max_det=MAX_DETECTIONS,
            half=USE_FP16 and YOLO_DEVICE != "cpu",
            agnostic_nms=True,
            verbose=False
        )

        if not results:
            return []

        result = results[0]

        if result.boxes is None:
            return []

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        labels = result.boxes.cls.cpu().numpy()

        detections = []

        for box, score, class_id in zip(
            boxes,
            scores,
            labels
        ):

            x1 = max(0, math.floor(box[0]))
            y1 = max(0, math.floor(box[1]))

            x2 = min(width, math.ceil(box[2]))
            y2 = min(height, math.ceil(box[3]))

            box_width = x2 - x1
            box_height = y2 - y1

            if (
                box_width < MIN_BOX_SIZE
                or box_height < MIN_BOX_SIZE
            ):
                continue

            class_id = int(class_id)

            # Add small padding for classification
            padding_x = int(box_width * 0.05)
            padding_y = int(box_height * 0.05)

            crop_box = (
                max(0, x1 - padding_x),
                max(0, y1 - padding_y),
                min(width, x2 + padding_x),
                min(height, y2 + padding_y)
            )

            detections.append({
                "box": (x1, y1, x2, y2),
                "crop_box": crop_box,
                "yolo_class_id": class_id,
                "yolo_label": self.names[class_id],
                "yolo_confidence": float(score)
            })

        return detections