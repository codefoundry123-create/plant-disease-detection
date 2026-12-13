# Tomato Leaf Disease Detection

An educational deep-learning project that classifies tomato leaf images into 10 categories using PyTorch and transfer learning.

## Models

This project implements two image classification models:

- **Basic CNN:** A custom convolutional neural network used as a baseline.
- **MobileNetV2:** A pretrained model using transfer learning.

## Dataset

Dataset: [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset)

This project uses the color tomato leaf images from PlantVillage.

- Total images: 18,160
- Number of classes: 10
- Training split: 70%
- Validation split: 15%
- Test split: 15%

The dataset is not included in this repository. Download it separately and place it in the following directory:

`data/raw/PlantVillage-Dataset/`

The expected image directory is:

`data/raw/PlantVillage-Dataset/raw/color/`

## Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Pillow
- Scikit-learn
- Matplotlib
- Streamlit

## Installation

Clone this repository:

```bash
git clone https://github.com/codefoundry123-create/plant-disease-detection.git
cd plant-disease-detection
```

Create and activate a virtual environment on Windows:

```bash
py -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Prepare the Dataset

After downloading and placing PlantVillage in the expected directory, run:

```bash
python -m src.prepare_data --source "data/raw/PlantVillage-Dataset/raw/color" --seed 42
```

This creates training, validation, and test CSV manifests in `data/processed/`.

The CSV files contain image paths and labels. The original images are not copied.

## Train the Models

Train the baseline CNN:

```bash
python -m src.train --model cnn --epochs 5 --batch-size 8 --image-size 160 --threads 2
```

Train MobileNetV2 using pretrained ImageNet weights:

```bash
python -m src.train --model mobilenetv2 --epochs 5 --batch-size 8 --image-size 160 --pretrained true --threads 2
```

The first pretrained MobileNetV2 run downloads the required ImageNet weights.

## Model Evaluation

Evaluate the CNN:

```bash
python -m src.evaluate --model cnn
```

Evaluate MobileNetV2:

```bash
python -m src.evaluate --model mobilenetv2
```

Evaluation reports and confusion matrices are saved in `results/`.

## Results

Initial MobileNetV2 evaluation on the held-out PlantVillage test split:

| Metric | Result |
|---|---:|
| Test accuracy | 91% |
| Macro F1-score | 0.89 |
| Weighted F1-score | 0.91 |

These are rounded results from the current experiment. Results may vary with different training settings.

The Basic CNN was initially trained for only one epoch, so its results should not be treated as a controlled comparison with the five-epoch MobileNetV2 experiment.

## Make a Prediction

```bash
python -m src.predict --model mobilenetv2 --image "path/to/leaf.jpg"
```

## Run the Streamlit Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

`http://localhost:8501`

Upload a tomato leaf image and click Classify.

## FastAPI Backend Deployment

The separate FastAPI backend is intended for controlled integration and CPU
inference. It does not change the Streamlit application above.

### Runtime files and dependencies

Use Python 3.10 or newer and install the backend runtime dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-api.txt
```

Install a CPU build of PyTorch and the matching torchvision build for the
deployment platform. The two versions must be a supported pair. The API does
not need the training dataset, but it requires these model files at these exact
paths:

- `models/fine_tuning/tomato_leaf_detector_20261210_222023_259057.pth`
- `models/mobilenetv2_best.pth`

The disease classifier checkpoint is intentionally excluded from Git by the
existing `models/*.pth` ignore rule. Provision that file through a secure
artifact transfer process before startup. The service checks both
checkpoints against `src/api/calibration_config.json`; a missing or mismatched
file leaves the API unready. Keep checkpoint files and calibration settings
together as one release. Do not edit calibration values to accommodate a
different checkpoint.

### Start the API

Run one Uvicorn worker per container or host process:

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 1
```

The only API-specific environment variable is:

| Variable | Default | Allowed values | Purpose |
|---|---:|---|---|
| `TOMATOCARE_MAX_CONCURRENT_INFERENCES` | `1` | `1` or `2` | Maximum simultaneous prediction and Grad-CAM requests in this process. |

Keep the default of `1` unless load testing on the target CPU and memory limit
supports `2`. Each additional worker loads its own copy of both models and has
an independent request gate, so multiple workers multiply memory use and the
effective concurrency. Add capacity by running separately budgeted instances
behind the existing reverse proxy rather than increasing Uvicorn workers
without measurement. The process uses CPU inference and configures PyTorch to
use two CPU threads. No deployment memory benchmark has been recorded; measure
startup, prediction, Grad-CAM, and peak memory with the target hardware and
maximum supported image size before setting resource limits.

### Upload and proxy limits

The API accepts one JPEG, PNG, WEBP, or BMP image up to 10 MiB. It rejects image
dimensions over 4096 by 4096 or over 16 million pixels before full decoding.
The HTTP request body limit is 10 MiB plus 64 KiB for multipart framing. Set the
reverse proxy request-body limit to at least 11 MiB (for example,
`client_max_body_size 11m` in Nginx) so valid maximum-size uploads reach the
application. Keep a request timeout long enough for CPU inference. The decoded
image and Grad-CAM buffers use more memory than the compressed upload; the
image-size limit is not a per-request memory guarantee.

### Health, readiness, and logs

- `GET /health` is a liveness check. It returns HTTP 200 while the app can
  answer; inspect its `status` and `models_loaded` fields for model state.
- `GET /ready` is the readiness check. It returns HTTP 200 only after both
  checkpoints, calibration, and request admission are initialized; otherwise
  it returns HTTP 503. Route traffic only to ready instances.
- `POST /v1/predict` and `POST /v1/gradcam` accept multipart form data with a
  file field named `file`.

Use Uvicorn's normal INFO-level logging in production. Initialization and
unexpected server errors include diagnostic details in server logs, while API
responses are sanitized. Restrict log access and retention appropriately; do
not add uploaded image contents or checkpoint contents to logs. Keep debug
mode disabled. This API does not provide authentication, so expose it only on a
trusted network or through access controls already provided by the deployment
environment.

### Deployment scope

This backend has been checked for local API behavior and model artifact
integrity, but no independent field-image evaluation results are present in
this repository. The external evaluation collection is a scaffold and must not
be treated as validation evidence. PlantVillage training results do not
establish performance on field images or suitability for agronomic diagnosis.
Use controlled integration and evaluate representative field images before
relying on predictions operationally. The model returns one of ten disease
classes when the tomato-leaf detector accepts an image; its uncertainty output
is a review signal, not a guarantee of correctness.

## Flutter Frontend

The Flutter frontend is in [`flutter_app/`](flutter_app/README.md). It supports
camera/gallery selection and local validation; build-time backend configuration
and FastAPI contracts are documented there. It does not upload images or run
predictions yet.

## Project Structure

```text
plant-disease-detection/
├── data/
│   └── processed/
│       └── classes.json
├── models/
├── results/
│   ├── mobilenetv2_report.txt
│   ├── mobilenetv2_history.csv
│   └── mobilenetv2_confusion_matrix.png
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── models.py
│   ├── prepare_data.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── app.py
├── requirements.txt
└── README.md
```

## Limitations

- The model is trained on PlantVillage images, which generally have controlled backgrounds.
- Performance on real-world field images may be lower.
- The existing Streamlit interface and standalone classifier still use the ten-class classifier without the FastAPI tomato-leaf detector.
- The FastAPI calibration and thresholds are based on the available validation data; no independent field-image evaluation results are included here.
- Calibrated scores and uncertainty states do not guarantee correctness or establish agronomic diagnostic suitability.
- This is an educational demonstration, not a professional plant disease diagnostic system.

## Future Improvements

- Improve classification of difficult disease categories.
- Integrate the FastAPI backend with a client application.
- Evaluate using independent real-world field images.
