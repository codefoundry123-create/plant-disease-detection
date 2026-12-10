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
- The classifier always selects one of its 10 tomato classes, even when an unrelated image is uploaded.
- Confidence scores are not calibrated probabilities.
- This is an educational demonstration, not a professional plant disease diagnostic system.

## Future Improvements

- Add tomato leaf detection and unsupported-image rejection.
- Improve classification of difficult disease categories.
- Evaluate using independent real-world field images.
- Explore model explainability techniques.