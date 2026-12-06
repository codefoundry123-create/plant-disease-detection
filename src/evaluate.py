import argparse
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader
from .config import TEST_CSV, MODELS, RESULTS, WORKERS, CPU_THREADS
from .dataset import LeafDataset
from .models import build_model

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["cnn", "mobilenetv2"], required=True)
    p.add_argument("--batch-size", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(CPU_THREADS)
    path = MODELS / f"{a.model}_best.pth"
    if not path.exists():
        raise FileNotFoundError(f"Train model first: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    classes = ckpt["class_names"]
    ds = LeafDataset(TEST_CSV, classes, ckpt["image_size"], False)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=WORKERS)
    model = build_model(a.model, len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    actual, predicted = [], []
    with torch.no_grad():
        for x, y in dl:
            predicted.extend(model(x).argmax(1).tolist())
            actual.extend(y.tolist())
    report = classification_report(actual, predicted, target_names=classes, zero_division=0)
    print(report)
    (RESULTS / f"{a.model}_report.txt").write_text(report, encoding="utf-8")
    matrix = confusion_matrix(actual, predicted)
    fig, ax = plt.subplots(figsize=(max(8, len(classes)), max(6, len(classes) * 0.65)))
    ConfusionMatrixDisplay(matrix, display_labels=classes).plot(ax=ax, xticks_rotation=90, colorbar=False)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{a.model}_confusion_matrix.png", dpi=140)
    plt.close(fig)
    print("Saved evaluation results to", RESULTS)

if __name__ == "__main__":
    main()
