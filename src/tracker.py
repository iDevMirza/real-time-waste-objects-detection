import time
import numpy as np

from src.config import (
    CLASS_NAMES,
    TRACK_IOU_THRESHOLD,
    TRACK_SMOOTHING,
    MIN_CONFIRMATIONS,
    MAX_MISSED,
    MAX_TRACK_AGE,
    NEW_TRACK_CONFIDENCE,
    EXISTING_TRACK_CONFIDENCE,
    PROBABILITY_SMOOTHING,
    LABEL_SWITCH_MARGIN,
    LABEL_SWITCH_CONFIRMATIONS
)


def calculate_iou(box_a, box_b):

    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])

    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    area_a = (
        max(0, box_a[2] - box_a[0])
        * max(0, box_a[3] - box_a[1])
    )

    area_b = (
        max(0, box_b[2] - box_b[0])
        * max(0, box_b[3] - box_b[1])
    )

    union = area_a + area_b - intersection

    return (
        intersection / union
        if union > 0
        else 0.0
    )


class ObjectTracker:

    def __init__(self):

        self.tracks = {}
        self.next_id = 1


    def reset(self):

        self.tracks.clear()
        self.next_id = 1


    # ==========================================
    # REMOVE EXPIRED TRACKS
    # ==========================================

    def remove_expired(self, timestamp):

        expired = []

        for track_id, track in self.tracks.items():

            age = max(
                0.0,
                timestamp - track["last_seen"]
            )

            if (
                age > MAX_TRACK_AGE
                or track["missed"] > MAX_MISSED
            ):

                expired.append(track_id)

        for track_id in expired:

            del self.tracks[track_id]


    # ==========================================
    # CREATE NEW OBJECT
    # ==========================================

    def create_track(self, detection, timestamp):

        if (
            detection["confidence"]
            < NEW_TRACK_CONFIDENCE
        ):

            return

        probabilities = np.asarray(
            detection["probabilities"],
            dtype=np.float32
        ).copy()

        class_id = int(np.argmax(probabilities))

        self.tracks[self.next_id] = {

            "id": self.next_id,

            "box": np.asarray(
                detection["box"],
                dtype=np.float32
            ),

            "raw_box": np.asarray(
                detection["box"],
                dtype=np.float32
            ),

            "probabilities": probabilities,

            "class_id": class_id,

            "label": CLASS_NAMES[class_id],

            "confidence":
                float(probabilities[class_id]),

            "yolo_label":
                detection["yolo_label"],

            "yolo_confidence":
                detection["yolo_confidence"],

            "last_seen": timestamp,

            "hits": 1,

            "missed": 0,

            "confirmed": MIN_CONFIRMATIONS <= 1,

            "pending_label": None,

            "pending_count": 0
        }

        self.next_id += 1


    # ==========================================
    # UPDATE EXISTING OBJECT
    # ==========================================

    def update_track(
        self,
        track,
        detection,
        timestamp
    ):

        new_box = np.asarray(
            detection["box"],
            dtype=np.float32
        )

        new_probabilities = np.asarray(
            detection["probabilities"],
            dtype=np.float32
        )

        # Bounding-box smoothing
        track["box"] = (
            (1 - TRACK_SMOOTHING)
            * track["box"]
            + TRACK_SMOOTHING * new_box
        )

        track["raw_box"] = new_box

        # Temporal probability smoothing
        track["probabilities"] = (
            (1 - PROBABILITY_SMOOTHING)
            * track["probabilities"]
            + PROBABILITY_SMOOTHING
            * new_probabilities
        )

        probabilities = track["probabilities"]

        current_id = track["class_id"]

        best_id = int(
            np.argmax(probabilities)
        )

        best_confidence = float(
            probabilities[best_id]
        )

        current_confidence = float(
            probabilities[current_id]
        )

        # ======================================
        # STABLE LABEL SWITCHING
        # ======================================

        if (
            best_id != current_id

            and best_confidence
            > current_confidence + LABEL_SWITCH_MARGIN

            and best_confidence
            >= NEW_TRACK_CONFIDENCE
        ):

            if track["pending_label"] == best_id:

                track["pending_count"] += 1

            else:

                track["pending_label"] = best_id

                track["pending_count"] = 1

            if (
                track["pending_count"]
                >= LABEL_SWITCH_CONFIRMATIONS
            ):

                track["class_id"] = best_id

                track["label"] = CLASS_NAMES[
                    best_id
                ]

                track["pending_label"] = None

                track["pending_count"] = 0

        else:

            track["pending_label"] = None

            track["pending_count"] = 0

        track["confidence"] = float(
            probabilities[track["class_id"]]
        )

        track["last_seen"] = timestamp

        # Require consecutive matches while
        # confirming a new object.
        if track["missed"] > 0 and not track["confirmed"]:

            track["hits"] = 1

        else:

            track["hits"] += 1

        track["missed"] = 0

        if track["hits"] >= MIN_CONFIRMATIONS:

            track["confirmed"] = True

        track["yolo_label"] = (
            detection["yolo_label"]
        )

        track["yolo_confidence"] = (
            detection["yolo_confidence"]
        )


    # ==========================================
    # MULTI-OBJECT ASSOCIATION
    # ==========================================

    def update(self, detections, timestamp=None):

        if timestamp is None:

            timestamp = time.perf_counter()

        self.remove_expired(timestamp)

        matches = []

        for track_id, track in self.tracks.items():

            for index, detection in enumerate(detections):

                if (
                    detection["confidence"]
                    < EXISTING_TRACK_CONFIDENCE
                ):

                    continue

                iou = calculate_iou(
                    track["raw_box"],
                    detection["box"]
                )

                if iou >= TRACK_IOU_THRESHOLD:

                    same_label_bonus = (
                        0.05
                        if track["label"]
                        == detection["label"]
                        else 0.0
                    )

                    score = iou + same_label_bonus

                    matches.append(
                        (score, track_id, index)
                    )

        matches.sort(reverse=True)

        used_tracks = set()
        used_detections = set()

        # One-to-one matching
        for _, track_id, index in matches:

            if track_id in used_tracks:
                continue

            if index in used_detections:
                continue

            self.update_track(
                self.tracks[track_id],
                detections[index],
                timestamp
            )

            used_tracks.add(track_id)

            used_detections.add(index)

        # Keep existing objects temporarily
        # when an inference misses them.
        for track_id, track in self.tracks.items():

            if track_id not in used_tracks:

                track["missed"] += 1

        # Register new objects independently
        for index, detection in enumerate(detections):

            if index in used_detections:
                continue

            self.create_track(
                detection,
                timestamp
            )

        self.remove_expired(timestamp)


    # ==========================================
    # RETURN VISIBLE OBJECTS
    # ==========================================

    def get_tracks(self):

        now = time.perf_counter()

        self.remove_expired(now)

        visible_tracks = []

        for track in self.tracks.values():

            if not track["confirmed"]:
                continue

            if (
                track["confidence"]
                < EXISTING_TRACK_CONFIDENCE
            ):

                continue

            visible_tracks.append(track)

        return visible_tracks