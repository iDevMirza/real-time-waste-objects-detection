import time
import torch
import numpy as np

from src.config import (
    DEVICE,
    USE_FP16,
    CLASS_NAMES,
    BATCH_SIZE,
    CONFIDENCE_THRESHOLD,
    DEBUG_DETECTIONS
)

from src.model import load_model

from src.preprocessing import preprocess_image

from src.yolo_localizer import YOLOLocalizer


class WasteDetector:

    def __init__(
        self,
        model=None,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        batch_size=BATCH_SIZE
    ):

        self.model = (
            model
            if model is not None
            else load_model()
        )

        self.localizer = YOLOLocalizer()

        self.confidence_threshold = (
            confidence_threshold
        )

        self.batch_size = batch_size

        self.last_inference_time = 0.0

        self.last_window_count = 0

        self.last_rejected_count = 0

        self.timings = {}


    def synchronize(self):

        if DEVICE.type == "cuda":

            torch.cuda.synchronize(DEVICE)


    @torch.inference_mode()
    def detect(self, image):

        total_start = time.perf_counter()

        self.last_window_count = 0
        self.last_rejected_count = 0
        self.last_inference_time = 0.0

        self.timings = {
            "yolo_inference_ms": 0.0,
            "preprocessing_ms": 0.0,
            "classification_ms": 0.0,
            "total_ms": 0.0
        }

        if image is None or image.size == 0:
            return []

        # ======================================
        # STAGE 1: YOLO LOCALISATION
        # ======================================

        start = time.perf_counter()

        candidates = self.localizer.detect(image)

        self.synchronize()

        self.timings["yolo_inference_ms"] = (
            time.perf_counter() - start
        ) * 1000

        self.last_window_count = len(candidates)

        detections = []

        # ======================================
        # STAGE 2: BATCH CLASSIFICATION
        # ======================================

        for start_index in range(
            0,
            len(candidates),
            self.batch_size
        ):

            batch_candidates = candidates[
                start_index:
                start_index + self.batch_size
            ]

            batch_images = []
            valid_candidates = []

            start = time.perf_counter()

            for candidate in batch_candidates:

                x1, y1, x2, y2 = candidate.get(
                    "crop_box",
                    candidate["box"]
                )

                crop = image[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                batch_images.append(
                    preprocess_image(crop)
                )

                valid_candidates.append(candidate)

            if not batch_images:
                continue

            inputs = torch.stack(
                batch_images
            ).to(DEVICE)

            if DEVICE.type == "cuda":

                inputs = inputs.contiguous(
                    memory_format=torch.channels_last
                )

            self.synchronize()

            self.timings["preprocessing_ms"] += (
                time.perf_counter() - start
            ) * 1000

            # ==================================
            # MOBILENETV3 INFERENCE
            # ==================================

            start = time.perf_counter()

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=(
                    USE_FP16
                    and DEVICE.type == "cuda"
                )
            ):

                logits = self.model(inputs)

            probabilities = torch.softmax(
                logits.float(),
                dim=1
            ).cpu().numpy()

            self.synchronize()

            self.timings["classification_ms"] += (
                time.perf_counter() - start
            ) * 1000

            # ==================================
            # CLASSIFICATION RESULTS
            # ==================================

            for candidate, probs in zip(
                valid_candidates,
                probabilities
            ):

                class_id = int(np.argmax(probs))

                confidence = float(
                    probs[class_id]
                )

                if DEBUG_DETECTIONS:

                    print(
                        f"YOLO: "
                        f"{candidate['yolo_label']} "
                        f"{candidate['yolo_confidence']:.2%}"
                        f" -> "
                        f"{CLASS_NAMES[class_id]} "
                        f"{confidence:.2%}"
                    )

                if confidence < self.confidence_threshold:

                    self.last_rejected_count += 1

                    continue

                detections.append({

                    "box": candidate["box"],

                    "class_id": class_id,

                    "label": CLASS_NAMES[class_id],

                    "confidence": confidence,

                    "probabilities": probs.copy(),

                    "yolo_label":
                        candidate["yolo_label"],

                    "yolo_confidence":
                        candidate["yolo_confidence"]
                })

        self.last_inference_time = (
            time.perf_counter() - total_start
        )

        self.timings["total_ms"] = (
            self.last_inference_time * 1000
        )

        return detections