import cv2
import torch
import numpy as np

from src.config import (
    IMAGE_SIZE,
    MEAN,
    STD
)


MEAN_ARRAY = np.array(
    MEAN,
    dtype=np.float32
).reshape(1, 1, 3)

STD_ARRAY = np.array(
    STD,
    dtype=np.float32
).reshape(1, 1, 3)


def preprocess_image(image):

    if image is None or image.size == 0:

        raise ValueError("Empty input image")

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    image = image.astype(
        np.float32
    ) / 255.0

    image = (
        image - MEAN_ARRAY
    ) / STD_ARRAY

    image = np.transpose(
        image,
        (2, 0, 1)
    )

    image = np.ascontiguousarray(image)

    return torch.from_numpy(image)