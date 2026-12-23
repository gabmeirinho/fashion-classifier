"""Downloads Fashion-MNIST and turns it into tensors."""

from torchvision.datasets import FashionMNIST


def load(train, device="cpu", root="data"):
    """Return (images, labels). Images have shape (N, 1, 28, 28), values 0 to 1.

    The dataset is small, so all of it goes to the device at once. That is much
    faster than sending it to the GPU one batch at a time.
    """
    dataset = FashionMNIST(root, train=train, download=True)
    images = dataset.data.unsqueeze(1).float() / 255
    return images.to(device), dataset.targets.to(device)
