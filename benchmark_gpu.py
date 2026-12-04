import torch
import time

from src.model import load_model

from src.config import DEVICE, IMAGE_SIZE


model = load_model()

print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("Model device:", next(model.parameters()).device)

if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))


for batch_size in [1, 8, 16, 32]:

    inputs = torch.randn(
        batch_size,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE
    )

    if DEVICE.type == "cuda":

        inputs = inputs.contiguous(
            memory_format=torch.channels_last
        )

    iterations = 20

    with torch.inference_mode():

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=DEVICE.type == "cuda"
        ):

            # Warm-up
            for _ in range(5):

                model(inputs)

            if DEVICE.type == "cuda":

                torch.cuda.synchronize()

            start = time.perf_counter()

            for _ in range(iterations):

                model(inputs)

            if DEVICE.type == "cuda":

                torch.cuda.synchronize()

            elapsed = (
                time.perf_counter() - start
            )

    batch_latency = (
        elapsed / iterations
    ) * 1000

    throughput = (
        batch_size * iterations / elapsed
    )

    print("\n" + "-" * 50)

    print("Batch size:", batch_size)

    print(
        f"Batch latency: {batch_latency:.2f} ms"
    )

    print(
        f"Per image: "
        f"{batch_latency / batch_size:.2f} ms"
    )

    print(
        f"Throughput: {throughput:.2f} images/sec"
    )