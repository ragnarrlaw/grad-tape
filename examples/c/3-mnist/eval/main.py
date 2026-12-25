import numpy as np
import torch
from safetensors.torch import load_file

DATA = "./examples/3-mnist/data/mnist"


def load_images(path):
    data = np.fromfile(path, dtype=np.uint8, offset=16)
    return torch.from_numpy(data.reshape(-1, 784).astype(np.float32) / 255.0)


def load_labels(path):
    return torch.from_numpy(
        np.fromfile(path, dtype=np.uint8, offset=8).astype(np.int64)
    )


images = load_images(f"{DATA}/train-images-idx3-ubyte")
labels = load_labels(f"{DATA}/train-labels-idx1-ubyte")
train_x, train_y = images[:55000], labels[:55000]
val_x, val_y = images[55000:], labels[55000:]
test_x = load_images(f"{DATA}/t10k-images-idx3-ubyte")
test_y = load_labels(f"{DATA}/t10k-labels-idx1-ubyte")


def make_model():
    return torch.nn.Sequential(
        torch.nn.Linear(784, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10)
    )


@torch.no_grad()
def accuracy(model, x, y):
    return (model(x).argmax(dim=1) == y).sum().item()


hosea = load_file("./examples/3-mnist/train/mnist_8.safetensors")
for name, tensor in hosea.items():
    print(name, tuple(tensor.shape))

model = make_model()
with torch.no_grad():
    model[0].weight.copy_(hosea["linear1.weight"].T)
    model[0].bias.copy_(hosea["linear1.bias"].reshape(128))
    model[2].weight.copy_(hosea["linear2.weight"].T)
    model[2].bias.copy_(hosea["linear2.bias"].reshape(10))
print(
    f"comparison 1 - Hosea weights in PyTorch: {accuracy(model, test_x, test_y)} / 10000"
)

torch.manual_seed(42)
model = make_model()
for layer in (model[0], model[2]):
    torch.nn.init.normal_(layer.weight, std=(2.0 / layer.in_features) ** 0.5)
    torch.nn.init.zeros_(layer.bias)

optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
loss_fn = torch.nn.CrossEntropyLoss()
best_correct, best_state = -1, None

for epoch in range(10):
    perm = torch.randperm(55000)
    loss_sum, batches = 0.0, 0
    for start in range(0, 55000, 64):
        idx = perm[start : start + 64]
        optimizer.zero_grad()
        loss = loss_fn(model(train_x[idx]), train_y[idx])
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()
        batches += 1
    correct = accuracy(model, val_x, val_y)
    print(
        f"epoch {epoch + 1}: train loss {loss_sum / batches:.6f} | val {correct} / 5000 ({correct / 50:.2f}%)"
    )
    if correct > best_correct:
        best_correct = correct
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
print(
    f"comparison 2 - PyTorch-trained, test: {accuracy(model, test_x, test_y)} / 10000"
)
