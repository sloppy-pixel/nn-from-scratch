import numpy as np
import matplotlib.pyplot as plt
from network import NeuralNetwork

# Load MNIST
def load_mnist():
    from urllib.request import urlretrieve
    import os
    if not os.path.exists("mnist.npz"):
        urlretrieve("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz", "mnist.npz")
    data = np.load("mnist.npz")
    return data["x_train"], data["y_train"], data["x_test"], data["y_test"]

x_train, y_train, x_test, y_test = load_mnist()

# Flatten and normalize
x_train = x_train.reshape(-1, 784) / 255.0
x_test = x_test.reshape(-1, 784) / 255.0

# Network: 784 inputs -> 128 hidden -> 64 hidden -> 10 outputs
nn = NeuralNetwork([784, 128, 64, 10])

epochs = 50
lr = 0.1
batch_size = 64
losses = []

for epoch in range(epochs):
    # Shuffle
    idx = np.random.permutation(len(x_train))
    x_train, y_train = x_train[idx], y_train[idx]

    for i in range(0, len(x_train), batch_size):
        xb = x_train[i:i+batch_size]
        yb = y_train[i:i+batch_size]
        nn.forward(xb)
        nn.backward(yb, lr)

    # Epoch loss and accuracy
    preds = nn.forward(x_train)
    loss = nn.compute_loss(preds, y_train)
    acc = np.mean(nn.predict(x_train) == y_train)
    losses.append(loss)

    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.4f}, Accuracy: {acc*100:.1f}%")

# Test accuracy
test_acc = np.mean(nn.predict(x_test) == y_test)
print(f"\nTest Accuracy: {test_acc*100:.1f}%")

# Plot loss
plt.plot(losses)
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig("loss.png")
print("Loss plot saved.")