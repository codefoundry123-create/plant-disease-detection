import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from .config import DATA, PROCESSED

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXTERNAL_EVALUATION_ROOT = DATA / "external"


def reject_external_evaluation_source(source: Path) -> None:
    """Keep the external evaluation collection out of train/validation prep."""
    source = Path(source).expanduser().resolve()
    external_root = EXTERNAL_EVALUATION_ROOT.resolve()
    if source == external_root or external_root in source.parents:
        raise ValueError(
            "External evaluation data cannot be used as a training/validation source."
        )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    source = Path(args.source).expanduser().resolve()
    reject_external_evaluation_source(source)
    if not source.exists():
        raise FileNotFoundError(f"Dataset folder not found: {source}")

    rows = []
    folders = sorted(p for p in source.rglob("*")
                     if p.is_dir() and p.name.lower().startswith("tomato___"))
    for folder in folders:
        label = folder.name.split("___", 1)[1]
        for image in folder.rglob("*"):
            if image.is_file() and image.suffix.lower() in EXTENSIONS:
                rows.append({"path": str(image.resolve()), "label": label})

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("No Tomato___ image folders found. Set --source to the folder containing class folders.")
    classes = sorted(frame.label.unique().tolist())

    train_val, test = train_test_split(frame, test_size=0.15, random_state=args.seed, stratify=frame.label)
    train, val = train_test_split(train_val, test_size=0.1765, random_state=args.seed, stratify=train_val.label)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED / "train.csv", index=False)
    val.to_csv(PROCESSED / "val.csv", index=False)
    test.to_csv(PROCESSED / "test.csv", index=False)
    (PROCESSED / "classes.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
    print(f"Images: {len(frame):,} | classes: {len(classes)}")
    print(f"Train: {len(train):,} | validation: {len(val):,} | test: {len(test):,}")
    print("Classes:", ", ".join(classes))
    print("Manifests saved in:", PROCESSED)

if __name__ == "__main__":
    main()
