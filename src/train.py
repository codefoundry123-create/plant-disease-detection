import argparse, json, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from .config import TRAIN_CSV, VAL_CSV, CLASSES_JSON, MODELS, RESULTS, IMAGE_SIZE, BATCH_SIZE, WORKERS, CPU_THREADS
from .dataset import LeafDataset
from .models import build_model

def epoch_run(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss = correct = total = 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to("cpu"), y.to("cpu")
            if training:
                optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * y.size(0)
            correct += (output.argmax(1) == y).sum().item()
            total += y.size(0)
    return total_loss / total, correct / total

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["cnn", "mobilenetv2"], required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    p.add_argument("--pretrained", choices=["true", "false"], default="true")
    p.add_argument("--threads", type=int, default=CPU_THREADS)
    a = p.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.set_num_threads(a.threads)
    classes = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
    train_ds = LeafDataset(TRAIN_CSV, classes, a.image_size, True)
    val_ds = LeafDataset(VAL_CSV, classes, a.image_size, False)
    train_dl = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=WORKERS)
    val_dl = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, num_workers=WORKERS)
    model = build_model(a.model, len(classes), a.pretrained == "true")
    optimizer = torch.optim.Adam((v for v in model.parameters() if v.requires_grad), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best = -1
    history = []
    print(f"Training {a.model} on CPU with {len(classes)} classes.")
    for e in range(1, a.epochs + 1):
        tl, ta = epoch_run(model, train_dl, criterion, optimizer)
        vl, va = epoch_run(model, val_dl, criterion)
        history.append({"epoch": e, "train_loss": tl, "train_accuracy": ta, "val_loss": vl, "val_accuracy": va})
        print(f"Epoch {e}/{a.epochs} | train loss={tl:.4f} acc={ta:.4f} | val loss={vl:.4f} acc={va:.4f}")
        if va > best:
            best = va
            torch.save({"model_name": a.model, "model_state": model.state_dict(),
                        "class_names": classes, "image_size": a.image_size},
                       MODELS / f"{a.model}_best.pth")
    pd.DataFrame(history).to_csv(RESULTS / f"{a.model}_history.csv", index=False)
    print(f"Best validation accuracy: {best:.4f}")
    print("Checkpoint:", MODELS / f"{a.model}_best.pth")

if __name__ == "__main__":
    main()
