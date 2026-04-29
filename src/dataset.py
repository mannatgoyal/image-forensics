import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


class ForensicsDataset(Dataset):
    """Binary classification dataset (real vs fake)."""

    def __init__(self, real_dir: str, fake_dir: str, img_size: int = 224):
        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.samples = []

        # Load real images (label=0)
        if os.path.exists(real_dir):
            for fname in os.listdir(real_dir):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')):
                    self.samples.append((os.path.join(real_dir, fname), 0))

        # Load fake images (label=1)
        if os.path.exists(fake_dir):
            for fname in os.listdir(fake_dir):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')):
                    self.samples.append((os.path.join(fake_dir, fname), 1))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert('RGB')
        image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.float32)
