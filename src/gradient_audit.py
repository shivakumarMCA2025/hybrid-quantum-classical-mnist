"""Quick forward/backward check: confirms gradients reach the quantum connector."""
import torch
from models.hybrid_net import HybridMNISTClassifier

def main():
    model = HybridMNISTClassifier(num_classes=2, num_qubits=2)
    x = torch.rand(2, 1, 28, 28)
    y = torch.tensor([0, 1])
    loss = torch.nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    print("Loss:", float(loss.detach()))
    for name, parameter in model.named_parameters():
        if "quantum" in name:
            grad = None if parameter.grad is None else float(parameter.grad.norm())
            print(f"{name}: gradient norm = {grad}")
if __name__ == "__main__":
    main()
