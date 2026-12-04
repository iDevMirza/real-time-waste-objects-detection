import torch

print("=" * 60)
print("GPU INFORMATION")
print("=" * 60)

print("PyTorch version:", torch.__version__)
print("PyTorch CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():

    print("GPU count:", torch.cuda.device_count())
    print("GPU name:", torch.cuda.get_device_name(0))

    properties = torch.cuda.get_device_properties(0)

    print(
        "Total GPU memory:",
        round(properties.total_memory / 1024**3, 2),
        "GB"
    )

    print("cuDNN version:", torch.backends.cudnn.version())

else:

    print("WARNING: PyTorch is running on CPU.")

print("=" * 60)