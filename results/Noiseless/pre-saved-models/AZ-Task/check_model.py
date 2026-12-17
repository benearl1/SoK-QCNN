import torch

file_path = "qmlp-az-run1-layer2-Amplitude.pt"

data = torch.load(
    file_path,
    map_location="cpu",
    weights_only=True
)

print("Object type:", type(data))

if isinstance(data, dict):
    print("\nKeys in file:")
    for key in data.keys():
        print("-", key)

    print("\nContents:")
    for key, value in data.items():
        if isinstance(value, torch.Tensor):
            print(
                f"{key}: shape={tuple(value.shape)}, "
                f"dtype={value.dtype}"
            )
        else:
            print(f"{key}: {type(value)}")
elif isinstance(data, torch.Tensor):
    print("Tensor shape:", data.shape)
    print(data)
