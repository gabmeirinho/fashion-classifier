"""The neural network, and the names of the clothes it recognises."""

from torch import nn

CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


class FashionCNN(nn.Module):
    """Takes 28x28 grayscale images and returns one score per class."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            self._block(1, 32),  # 28x28 -> 14x14
            self._block(32, 64),  # 14x14 -> 7x7
            self._block(64, 128),  # 7x7 -> 3x3
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 3 * 3, len(CLASSES)),
        )

    @staticmethod
    def _block(channels_in, channels_out):
        return nn.Sequential(
            nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels_out),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
