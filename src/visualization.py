import cv2

from src.config import CLASS_COLORS


def draw_detections(image, detections):

    output = image.copy()

    height, width = output.shape[:2]

    for detection in detections:

        x1, y1, x2, y2 = map(
            int,
            detection["box"]
        )

        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))

        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        if x2 <= x1 or y2 <= y1:

            continue

        label = detection["label"]

        confidence = detection["confidence"]

        color = CLASS_COLORS.get(
            label,
            (255, 255, 255)
        )

        track_id = detection.get("id")

        text = (
            f"{label.capitalize()} "
            f"{confidence:.1%}"
        )

        if track_id is not None:

            text = f"#{track_id} {text}"

        cv2.rectangle(

            output,

            (x1, y1),

            (x2, y2),

            color,

            2
        )

        font = cv2.FONT_HERSHEY_SIMPLEX

        font_scale = 0.55

        thickness = 1

        (text_width, text_height), baseline = (
            cv2.getTextSize(

                text,

                font,

                font_scale,

                thickness
            )
        )

        label_x = max(
            0,
            min(x1, width - text_width - 10)
        )

        label_y = max(
            0,
            y1 - text_height - 10
        )

        cv2.rectangle(

            output,

            (label_x, label_y),

            (
                min(
                    width - 1,
                    label_x + text_width + 10
                ),

                min(
                    height - 1,
                    label_y + text_height + baseline + 8
                )
            ),

            color,

            -1
        )

        cv2.putText(

            output,

            text,

            (
                label_x + 5,

                label_y + text_height + 3
            ),

            font,

            font_scale,

            (0, 0, 0),

            thickness,

            cv2.LINE_AA
        )

    return output


def draw_statistics(image, statistics):

    output = image.copy()

    lines = [

        f"{key}: {value}"

        for key, value in statistics.items()
    ]

    overlay = output.copy()

    cv2.rectangle(

        overlay,

        (0, 0),

        (
            min(output.shape[1], 340),

            min(
                output.shape[0],
                len(lines) * 22 + 10
            )
        ),

        (0, 0, 0),

        -1
    )

    output = cv2.addWeighted(

        overlay,

        0.65,

        output,

        0.35,

        0
    )

    for index, line in enumerate(lines):

        cv2.putText(

            output,

            line,

            (10, 20 + index * 22),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.48,

            (255, 255, 255),

            1,

            cv2.LINE_AA
        )

    return output