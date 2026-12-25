import math
import torch
from torch import nn
from .quantum_layer import build_quantum_layer

class HybridMNISTClassifier(nn.Module):
    def __init__(self, num_classes=2, num_qubits=2, quantum_reps=1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 2, kernel_size=5), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(2, 16, kernel_size=5), nn.ReLU(), nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
        )
        # 28 -> 24 -> 12 -> 8 -> 4; 16 channels x 4 x 4 = 256
        self.classical = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, num_qubits),
        )
        self.quantum, self.circuit, self.qnn = build_quantum_layer(
            num_qubits=num_qubits, reps=quantum_reps
        )
        self.classifier = nn.Linear(num_qubits, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.classical(x)
        x = math.pi * torch.tanh(x)
        x = self.quantum(x)
        return self.classifier(x)
