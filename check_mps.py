
import torch
import platform

print("========== SYSTEM INFO ==========")

print("Python:", platform.python_version())
print("Architecture:", platform.machine())
print("PyTorch:", torch.__version__)

print("\n========== GPU INFO ==========")

print("MPS Built:", torch.backends.mps.is_built())
print("MPS Available:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():

    device = torch.device("mps")

    x = torch.randn(1000, 1000, device=device)
    y = torch.randn(1000, 1000, device=device)

    result = torch.matmul(x, y)

    print("\nMPS GPU Test: SUCCESS")
    print("Device:", result.device)
    print("Result Shape:", result.shape)

else:
    print("\nMPS GPU is not available.")
    print("Check macOS, Python architecture and PyTorch installation.")
