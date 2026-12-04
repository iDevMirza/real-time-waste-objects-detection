import time

import torch
import timm

from src.config import (
    MODEL_PATH,
    MODEL_NAME,
    NUM_CLASSES,
    DEVICE,
    IMAGE_SIZE
)


def load_model():

    start_time = time.perf_counter()

    print("=" * 60)
    print("[MobileNetV3] Loading classifier")
    print(f"Architecture: {MODEL_NAME}")
    print(f"Checkpoint: {MODEL_PATH}")
    print(f"Device: {DEVICE}")
    print("=" * 60, flush=True)

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    model = timm.create_model(
        MODEL_NAME,
        pretrained=False,
        num_classes=NUM_CLASSES
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model = model.to(DEVICE)

    model.eval()

    model.requires_grad_(False)

    if DEVICE.type == "cuda":

        torch.backends.cudnn.benchmark = False

        model = model.to(
            memory_format=torch.channels_last
        )

        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    print(
        f"[MobileNetV3] Loaded in "
        f"{elapsed:.2f} seconds"
    )

    print("[MobileNetV3] Ready", flush=True)

    return model


if __name__ == "__main__":

    model = load_model()

    dummy_input = torch.randn(
        1,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE
    )

    with torch.inference_mode():

        output = model(dummy_input)

    print("Output shape:", output.shape)

    assert output.shape == (1, NUM_CLASSES)

    print("Model test successful")