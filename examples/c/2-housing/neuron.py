import torch

X = torch.tensor(
    [
        [0.8, 2, 3.0],
        [1.2, 3, 1.0],
        [1.5, 3, 2.0],
        [2.0, 4, 0.5],
        [0.6, 1, 4.0],
        [1.0, 2, 1.5],
        [2.5, 5, 2.5],
        [1.8, 4, 3.5],
    ],
    dtype=torch.float32,
)
y = torch.tensor(
    [[1.7], [3.0], [3.25], [4.6], [0.9], [2.3], [5.25], [3.7]], dtype=torch.float32
)

W = torch.zeros(3, 1, requires_grad=True)  # [in, out]
b = torch.zeros(1, 1, requires_grad=True)
optimizer = torch.optim.SGD([W, b], lr=0.02)

for epoch in range(1, 2001):
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(X @ W + b, y)  # mean
    loss.backward()
    optimizer.step()
    if epoch in (1, 10, 100, 1000, 2000):
        print(f"epoch {epoch}: loss {loss.item():.6f}")

print("W:", W.detach().flatten().tolist(), "b:", b.item())
