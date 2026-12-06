import torch.nn as nn
from torchvision import models

class BasicCNN(nn.Module):
    # Small convolutional neural network used as the baseline.
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))

def build_model(name, num_classes, pretrained=True):
    if name == "cnn":
        return BasicCNN(num_classes)
    if name == "mobilenetv2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        for parameter in model.features.parameters():
            parameter.requires_grad = False
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)
        return model
    raise ValueError("Choose cnn or mobilenetv2")
