# make_test_files.py
import json
import struct
import numpy as np
from safetensors.numpy import save_file

weight = np.arange(12, dtype=np.float32).reshape(3, 4)  # 0 .. 11
bias = 100 + np.arange(4, dtype=np.float32)  # 100 .. 103

# written by the official library: PyTorch-style [4] bias, with __metadata__
save_file(
    {"fc1.weight": weight, "fc1.bias": bias},
    "python.safetensors",
    metadata={"format": "pt"},
)


def write_raw(path, header, data):
    text = json.dumps(header).encode()
    text += b" " * ((8 - (8 + len(text)) % 8) % 8)  # pad to a multiple of 8
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text + data)


w, b = weight.tobytes(), bias.tobytes()  # 48 bytes, 16 bytes
F32 = "F32"

# bias stored first: tests the sort
write_raw(
    "reversed.safetensors",
    {
        "fc1.weight": {"dtype": F32, "shape": [3, 4], "data_offsets": [16, 64]},
        "fc1.bias": {"dtype": F32, "shape": [4], "data_offsets": [0, 16]},
    },
    b + w,
)
# 4 empty bytes between the tensors
write_raw(
    "gap.safetensors",
    {
        "fc1.weight": {"dtype": F32, "shape": [3, 4], "data_offsets": [0, 48]},
        "fc1.bias": {"dtype": F32, "shape": [4], "data_offsets": [52, 68]},
    },
    w + bytes(4) + b,
)
# bias missing
write_raw(
    "missing.safetensors",
    {"fc1.weight": {"dtype": F32, "shape": [3, 4], "data_offsets": [0, 48]}},
    w,
)
# weight stored as [4, 3]
write_raw(
    "transposed.safetensors",
    {
        "fc1.weight": {"dtype": F32, "shape": [4, 3], "data_offsets": [0, 48]},
        "fc1.bias": {"dtype": F32, "shape": [4], "data_offsets": [48, 64]},
    },
    w + b,
)

# last 10 bytes cut off
data = open("python.safetensors", "rb").read()
open("truncated.safetensors", "wb").write(data[:-10])
