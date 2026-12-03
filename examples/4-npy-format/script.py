import numpy as np

# Create a sample 2D array
data = np.array(
    [[1.5, 2.5, 3.5], [4.5, 5.5, 6.5], [7.5, 8.5, 9.5], [10.5, 11.5, 12.5]],
    dtype=np.float32,
)

# 1. Save the array to disk (automatically appends .npy if omitted)
np.save("array.npy", data)

# 2. Load the array back into memory
loaded_data = np.load("array.npy")

print(data)
print(loaded_data.shape)  # (4, 3)
print(loaded_data.dtype)  # float32

loaded_data = np.load("t.npy")
print(loaded_data)
print(loaded_data.shape)
print(loaded_data.dtype)
