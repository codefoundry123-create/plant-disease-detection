"""Configuration for the separate tomato-leaf validation detector."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DETECTOR_DATA = ROOT / "data" / "processed" / "tomato_leaf_detector"
TRAIN_CSV = DETECTOR_DATA / "train.csv"
VAL_CSV = DETECTOR_DATA / "val.csv"

MODELS = ROOT / "models"
RESULTS = ROOT / "results"
CHECKPOINT_PATH = MODELS / "tomato_leaf_detector_best.pth"
HISTORY_PATH = RESULTS / "tomato_leaf_detector_history.csv"

ARCHITECTURE = "mobilenet_v2"
CLASS_NAMES = ["not_tomato_leaf", "tomato_leaf"]
IMAGE_SIZE = 160
BATCH_SIZE = 8
WORKERS = 0
CPU_THREADS = 2
SEED = 42

NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)

for directory in (MODELS, RESULTS):
    directory.mkdir(parents=True, exist_ok=True)
