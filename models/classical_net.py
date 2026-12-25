import torch
from torch import nn

class ClassicalMNISTClassifier(nn.Module):
    """Classical comparison model with a similar CNN feature extractor."""
    def __init__(self, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 2, kernel_size=5), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(2, 16, kernel_size=5), nn.ReLU(), nn.MaxPool2d(2),
            nn.Dropout2d(0.15), nn.Flatten(),
            nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.net(x)
