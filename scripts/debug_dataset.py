import os
import sys
import torch

# Add src/ to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from dataset import ForensicsDataset


def main():
    real_dir = "data/raw/images/real"
    fake_dir = "data/raw/images/fake"

    dataset = ForensicsDataset(real_dir, fake_dir, apply_jpeg=True)

    print(f"Dataset length: {len(dataset)}")

    image, label = dataset[0]

    print(f"Image shape: {image.shape}")
    print(f"Label: {label.item()}")


if __name__ == "__main__":
    main()
