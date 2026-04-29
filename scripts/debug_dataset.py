import torch
from dataset import ForensicsDataset


def main():
    real_dir = "data/raw/images/real"
    fake_dir = "data/raw/images/fake"

    dataset = ForensicsDataset(real_dir, fake_dir)

    print(f"Dataset length: {len(dataset)}")

    image, label = dataset[0]

    print(f"Image shape: {image.shape}")
    print(f"Label: {label.item()}")


if __name__ == "__main__":
    main()
