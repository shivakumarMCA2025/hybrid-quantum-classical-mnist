import argparse, json, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from models.hybrid_net import HybridMNISTClassifier
from models.classical_net import ClassicalMNISTClassifier
from src.data import get_mnist_loaders
from src.utils import set_seed

def run_epoch(model, loader, optimizer, criterion, device, training):
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    grad_norms = []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                if hasattr(model, "quantum"):
                    grads = [p.grad.detach().norm().item() for p in model.quantum.parameters()
                             if p.grad is not None]
                    if grads:
                        grad_norms.append(sum(grads))
                optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.size(0)
    return total_loss / max(count, 1), correct / max(count, 1), grad_norms

def train_one(model, train_loader, test_loader, epochs, lr, device, name, output_dir):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    history = {"train_loss": [], "test_loss": [], "train_accuracy": [],
               "test_accuracy": [], "quantum_gradient_norm": []}
    for epoch in range(1, epochs + 1):
        start = time.time()
        tr_loss, tr_acc, grads = run_epoch(model, train_loader, optimizer, criterion, device, True)
        te_loss, te_acc, _ = run_epoch(model, test_loader, optimizer, criterion, device, False)
        history["train_loss"].append(tr_loss)
        history["test_loss"].append(te_loss)
        history["train_accuracy"].append(tr_acc)
        history["test_accuracy"].append(te_acc)
        history["quantum_gradient_norm"].append(sum(grads) / len(grads) if grads else 0.0)
        print(f"{name} | epoch {epoch}/{epochs} | train loss {tr_loss:.4f} acc {tr_acc:.3f} "
              f"| test loss {te_loss:.4f} acc {te_acc:.3f} | {time.time()-start:.1f}s")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), Path(output_dir) / f"{name}_model.pt")
    with open(Path(output_dir) / f"{name}_metrics.json", "w") as f:
        json.dump(history, f, indent=2)
    return history

def save_comparison(histories, output_dir):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for metric, ylabel in [("test_accuracy", "Test accuracy"), ("train_loss", "Training loss")]:
        plt.figure()
        for name, hist in histories.items():
            plt.plot(range(1, len(hist[metric])+1), hist[metric], marker="o", label=name)
        plt.xlabel("Epoch"); plt.ylabel(ylabel); plt.legend(); plt.tight_layout()
        plt.savefig(Path(output_dir) / f"{metric}_comparison.png", dpi=150); plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["binary", "multiclass", "compare"], default="binary")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-limit", type=int, default=500)
    parser.add_argument("--test-limit", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, "(Qiskit statevector simulation is CPU-oriented)")
    classes = (0, 1) if args.mode == "binary" else (0, 1, 2, 3)
    qubits = len(classes)
    train_loader, test_loader = get_mnist_loaders(
        classes, args.train_limit, args.test_limit, args.batch_size,
        args.data_dir, seed=args.seed
    )
    histories = {}
    if args.mode in ("binary", "multiclass", "compare"):
        hybrid = HybridMNISTClassifier(len(classes), qubits)
        histories["hybrid"] = train_one(hybrid, train_loader, test_loader, args.epochs,
                                         args.lr, device, "hybrid", args.output_dir)
    if args.mode == "compare":
        classical = ClassicalMNISTClassifier(len(classes))
        histories["classical"] = train_one(classical, train_loader, test_loader, args.epochs,
                                            args.lr, device, "classical", args.output_dir)
    save_comparison(histories, args.output_dir)
    print("Saved metrics, checkpoints, and plots in", args.output_dir)

if __name__ == "__main__":
    main()
