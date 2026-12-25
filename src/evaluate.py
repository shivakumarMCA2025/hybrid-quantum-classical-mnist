import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, classification_report
import torch
from models.hybrid_net import HybridMNISTClassifier
from src.data import get_mnist_loaders

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["binary", "multiclass"], default="binary")
    p.add_argument("--checkpoint", default="outputs/hybrid_model.pt")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    classes = (0, 1) if args.mode == "binary" else (0, 1, 2, 3)
    loader, test_loader = get_mnist_loaders(classes, 500, 200, args.batch_size)
    model = HybridMNISTClassifier(len(classes), len(classes))
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in test_loader:
            pred = model(x).argmax(1)
            y_true.extend(y.tolist()); y_pred.extend(pred.tolist())
    cm = confusion_matrix(y_true, y_pred)
    Path("outputs").mkdir(exist_ok=True)
    disp = ConfusionMatrixDisplay(cm, display_labels=list(classes))
    disp.plot(cmap="Blues", values_format="d")
    plt.tight_layout(); plt.savefig("outputs/confusion_matrix.png", dpi=150); plt.close()
    print(classification_report(y_true, y_pred, target_names=[str(c) for c in classes]))
    print("Saved outputs/confusion_matrix.png")

if __name__ == "__main__":
    main()
