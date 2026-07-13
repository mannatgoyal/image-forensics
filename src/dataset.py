import os
import io
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


class JpegCompressionAugmentation:
    """Dynamically applies JPEG compression to a PIL image to simulate real-world compression."""

    def __init__(self, quality_range=(20, 50), quality=None):
        self.quality_range = quality_range
        self.quality = quality

    def __call__(self, img: Image.Image) -> Image.Image:
        # Determine quality
        if self.quality is not None:
            q = self.quality
        else:
            q = random.randint(*self.quality_range)

        # Compress to memory buffer and reopen
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=q)
        buffer.seek(0)
        compressed_img = Image.open(buffer)
        compressed_img.load()  # Ensure data is loaded before buffer is closed
        return compressed_img.convert("RGB")


class ForensicsDataset(Dataset):
    """Binary classification dataset (real vs fake) with optional JPEG compression augmentation."""

    def __init__(
        self,
        real_dir: str,
        fake_dir: str,
        img_size: int = 128,
        apply_jpeg: bool = False,
        jpeg_quality: int = None,
        jpeg_quality_range: tuple = (20, 50)
    ):
        self.apply_jpeg = apply_jpeg
        
        # Base transform without normalization
        self.base_transform = T.Compose([
            T.Resize((img_size, img_size)),
        ])

        # JPEG compression augmentation
        self.jpeg_aug = JpegCompressionAugmentation(
            quality_range=jpeg_quality_range,
            quality=jpeg_quality
        )

        # Final tensor transformation
        self.tensor_transform = T.Compose([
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
        
        # Apply base resize
        image = self.base_transform(image)
        
        # Apply JPEG compression augmentation if requested
        if self.apply_jpeg:
            image = self.jpeg_aug(image)
            
        # Convert to tensor and normalize
        image = self.tensor_transform(image)
        
        return image, torch.tensor(label, dtype=torch.float32)
