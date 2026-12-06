from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
TRAIN_CSV = PROCESSED / "train.csv"
VAL_CSV = PROCESSED / "val.csv"
TEST_CSV = PROCESSED / "test.csv"
CLASSES_JSON = PROCESSED / "classes.json"
IMAGE_SIZE = 160
BATCH_SIZE = 8
WORKERS = 0
CPU_THREADS = 2

for folder in (PROCESSED, MODELS, RESULTS):
    folder.mkdir(parents=True, exist_ok=True)
