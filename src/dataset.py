import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

def make_transform(size, training=False):
    ops = [transforms.Resize((size, size))]
    if training:
        ops += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10)]
    ops += [
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
    return transforms.Compose(ops)

class LeafDataset(Dataset):
    def __init__(self, csv_path, classes, image_size=160, training=False):
        self.data = pd.read_csv(csv_path)
        self.class_to_idx = {name: i for i, name in enumerate(classes)}
        self.transform = make_transform(image_size, training)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image = Image.open(row.path).convert("RGB")
        return self.transform(image), self.class_to_idx[row.label]
