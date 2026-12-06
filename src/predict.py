import argparse
import torch
from PIL import Image
from .config import MODELS, CPU_THREADS
from .dataset import make_transform
from .models import build_model

def predict_image(image, model_name):
    path = MODELS / f"{model_name}_best.pth"
    if not path.exists():
        raise FileNotFoundError(f"Train {model_name} first; missing {path}")
    torch.set_num_threads(CPU_THREADS)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    classes = ckpt["class_names"]
    model = build_model(model_name, len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    if isinstance(image, (str, bytes)):
        image = Image.open(image)
    image = image.convert("RGB")
    tensor = make_transform(ckpt["image_size"], False)(image).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
    score, index = probs.max(0)
    return classes[index.item()], score.item()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["cnn", "mobilenetv2"], default="mobilenetv2")
    p.add_argument("--image", required=True)
    a = p.parse_args()
    label, score = predict_image(a.image, a.model)
    print("Prediction:", label)
    print(f"Confidence: {score:.1%} (not a guarantee of correctness)")

if __name__ == "__main__":
    main()
