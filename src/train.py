import os
import re
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import models
from dataset import ForensicsDataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from collections import defaultdict
import matplotlib.pyplot as plt


class SRMLayer(nn.Module):
    """SRM (Spatial Rich Model) filter layer to extract noise residuals."""

    def __init__(self):
        super().__init__()
        # Define 3 standard 5x5 SRM high-pass kernels
        k1 = torch.tensor([[0, 0, 0, 0, 0],
                           [0, 0, 0, 0, 0],
                           [0, 0, -1, 1, 0],
                           [0, 0, 0, 0, 0],
                           [0, 0, 0, 0, 0]], dtype=torch.float32) / 2.0

        k2 = torch.tensor([[0, 0, 0, 0, 0],
                           [0, 0, 0, 0, 0],
                           [0, 0, -1, 0, 0],
                           [0, 0, 1, 0, 0],
                           [0, 0, 0, 0, 0]], dtype=torch.float32) / 2.0

        k3 = torch.tensor([[0, 0, 0, 0, 0],
                           [0, -1, 2, -1, 0],
                           [0, 2, -4, 2, 0],
                           [0, -1, 2, -1, 0],
                           [0, 0, 0, 0, 0]], dtype=torch.float32) / 8.0

        # Stack kernels for RGB channels
        kernels = torch.stack([k1, k2, k3])  # (3, 5, 5)

        # Weight shape: (out_channels, in_channels, kernel_size, kernel_size) -> (3, 3, 5, 5)
        weights = torch.zeros((3, 3, 5, 5))
        for i in range(3):
            # Apply kernel i to RGB channels (weighted by standard grayscale coefficients)
            weights[i, 0, :, :] = kernels[i] * 0.299
            weights[i, 1, :, :] = kernels[i] * 0.587
            weights[i, 2, :, :] = kernels[i] * 0.114

        self.conv = nn.Conv2d(3, 3, kernel_size=5, stride=1, padding=2, bias=False)
        self.conv.weight = nn.Parameter(weights, requires_grad=False)

    def forward(self, x):
        return self.conv(x)


class ForensicsClassifier(nn.Module):
    """ResNet18-based binary classifier with SRM noise residual fusion."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.srm = SRMLayer()
        self.backbone = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )

        # Modify the first conv layer of ResNet18 to accept 6 channels (RGB + SRM)
        old_conv = self.backbone.conv1
        new_conv = nn.Conv2d(
            in_channels=6,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias
        )

        # Copy the pre-trained weights for the first 3 channels (RGB)
        # Initialize next 3 channels (SRM residuals) with a scaled version of pre-trained weights
        with torch.no_grad():
            new_conv.weight[:, :3, :, :] = old_conv.weight
            new_conv.weight[:, 3:, :, :] = old_conv.weight * 0.1

        self.backbone.conv1 = new_conv
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 1)

    def forward(self, x):
        residuals = self.srm(x)
        x_combined = torch.cat([x, residuals], dim=1)
        return self.backbone(x_combined)


def parse_source_ids(path):
    """Parses filenames of authentic and tampered images to extract original source IDs.
    Authentic: Au_ani_00001.jpg -> ani00001
    Tampered: Tp_D_CND_M_N_ani00018_sec00096_00138.tif -> ani00018, sec00096
    """
    fname = os.path.basename(path)
    # Match standard CASIA source pattern like "ani00018"
    ids = re.findall(r"[a-zA-Z]{3}\d{5}", fname)

    # Fallback for authentic files structured as Au_<cat>_<id>
    if fname.startswith("Au_"):
        parts = fname.split("_")
        if len(parts) >= 3:
            category = parts[1]
            id_part = parts[2].split(".")[0]
            # Normalize to 5 digits (e.g. ani00001)
            src_id = f"{category}{id_part}"
            ids.append(src_id)

    # Lowercase and deduplicate
    return list(set([x.lower() for x in ids]))


def get_group_splits(samples, train_ratio=0.8, seed=42):
    """Computes leak-proof training and validation splits.
    Images that share any source image IDs are kept together in the same split.
    """
    import random

    img_to_sources = {}
    source_to_imgs = defaultdict(list)

    for idx, (path, _) in enumerate(samples):
        src_ids = parse_source_ids(path)
        img_to_sources[idx] = src_ids
        for s_id in src_ids:
            source_to_imgs[s_id].append(idx)

    # Find connected components of image indices
    visited_imgs = set()
    components = []

    for idx in range(len(samples)):
        if idx in visited_imgs:
            continue

        comp = []
        queue = [idx]
        visited_imgs.add(idx)

        while queue:
            curr = queue.pop(0)
            comp.append(curr)
            for s_id in img_to_sources[curr]:
                for neighbor_img in source_to_imgs[s_id]:
                    if neighbor_img not in visited_imgs:
                        visited_imgs.add(neighbor_img)
                        queue.append(neighbor_img)
        components.append(comp)

    # Greedily partition components into train/validation splits
    rng = random.Random(seed)
    rng.shuffle(components)

    total_images = len(samples)
    target_train = int(train_ratio * total_images)

    train_indices = []
    val_indices = []
    curr_train_count = 0

    for comp in components:
        if curr_train_count + len(comp) <= target_train or len(train_indices) == 0:
            train_indices.extend(comp)
            curr_train_count += len(comp)
        else:
            val_indices.extend(comp)

    # Diagnostic leakage check
    train_sources = set()
    for idx in train_indices:
        train_sources.update(img_to_sources[idx])

    val_sources = set()
    for idx in val_indices:
        val_sources.update(img_to_sources[idx])

    intersection = train_sources.intersection(val_sources)
    print(f"\n[Leak-Proof Split Validation]")
    print(f"Total Images: {total_images} | Components: {len(components)}")
    print(f"Train set: {len(train_indices)} images | Val set: {len(val_indices)} images")
    print(f"Shared source IDs between Train/Val: {len(intersection)}")
    if len(intersection) > 0:
        print(f"[WARNING] Potential data leakage of source IDs: {intersection}")
    else:
        print(f"[SUCCESS] 0 source ID overlap. Splits are statistically independent.")

    return train_indices, val_indices


def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs, device, model_name):
    print(f"\n--- Training {model_name} ---")

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images).squeeze()

            if outputs.dim() == 0:
                outputs = outputs.unsqueeze(0)

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)

        avg_train_loss = total_loss / total_train
        train_acc = 100 * correct_train / total_train

        # Simple epoch-level validation on clean images
        model.eval()
        total_val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images).squeeze()

                if outputs.dim() == 0:
                    outputs = outputs.unsqueeze(0)

                loss = criterion(outputs, labels)
                total_val_loss += loss.item() * images.size(0)
                preds = (torch.sigmoid(outputs) > 0.5).float()
                correct_val += (preds == labels).sum().item()
                total_val += labels.size(0)

        avg_val_loss = total_val_loss / total_val
        val_acc = 100 * correct_val / total_val

        print(
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"Train Loss: {avg_train_loss:.4f} Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {avg_val_loss:.4f} Val Acc: {val_acc:.2f}%"
        )


def evaluate_model(model, val_indices, real_dir, fake_dir, jpeg_quality, device):
    """Evaluates a model's performance on the validation set under a specific JPEG quality compression."""
    if jpeg_quality is None:
        dataset = ForensicsDataset(real_dir, fake_dir, apply_jpeg=False)
    else:
        dataset = ForensicsDataset(
            real_dir, fake_dir, apply_jpeg=True, jpeg_quality=jpeg_quality
        )

    val_subset = Subset(dataset, val_indices)
    loader = DataLoader(val_subset, batch_size=16, shuffle=False)

    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images).squeeze()

            if outputs.dim() == 0:
                outputs = outputs.unsqueeze(0)

            probs = torch.sigmoid(outputs).cpu().numpy()
            preds = (probs > 0.5).astype(float)

            all_labels.extend(labels.numpy())
            if preds.ndim == 0:
                all_preds.append(float(preds))
                all_probs.append(float(probs))
            else:
                all_preds.extend(preds)
                all_probs.extend(probs)

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = 0.5

    return acc, f1, auc


def generate_and_save_plot(results_baseline, results_robust, qualities):
    """Plots and saves the comparative performance curves."""
    x_labels = [str(q) if q is not None else "Clean" for q in qualities]

    acc_base = [results_baseline[q][0] * 100 for q in qualities]
    auc_base = [results_baseline[q][2] for q in qualities]

    acc_rob = [results_robust[q][0] * 100 for q in qualities]
    auc_rob = [results_robust[q][2] for q in qualities]

    plt.figure(figsize=(12, 5))

    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(x_labels, acc_base, marker="o", linestyle="--", color="crimson", label="Baseline (No Aug)")
    plt.plot(x_labels, acc_rob, marker="s", linestyle="-", color="dodgerblue", label="Robust (JPEG Aug)")
    plt.xlabel("JPEG Quality Level")
    plt.ylabel("Validation Accuracy (%)")
    plt.title("Accuracy vs. JPEG Compression")
    plt.grid(True)
    plt.legend()

    # AUC-ROC Plot
    plt.subplot(1, 2, 2)
    plt.plot(x_labels, auc_base, marker="o", linestyle="--", color="crimson", label="Baseline (No Aug)")
    plt.plot(x_labels, auc_rob, marker="s", linestyle="-", color="dodgerblue", label="Robust (JPEG Aug)")
    plt.xlabel("JPEG Quality Level")
    plt.ylabel("AUC-ROC")
    plt.title("AUC-ROC vs. JPEG Compression")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/evaluation_comparison.png", dpi=300)
    print("\nSaved evaluation comparison plot to: outputs/evaluation_comparison.png")
    plt.close()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    real_dir = "data/raw/images/real"
    fake_dir = "data/raw/images/fake"

    # Base dataset for group split initialization
    base_dataset = ForensicsDataset(real_dir, fake_dir)
    train_indices, val_indices = get_group_splits(base_dataset.samples, train_ratio=0.8)

    # Initialize datasets
    dataset_no_jpeg = ForensicsDataset(real_dir, fake_dir, apply_jpeg=False)
    dataset_with_jpeg = ForensicsDataset(real_dir, fake_dir, apply_jpeg=True)

    # Build dataloaders
    train_loader_base = DataLoader(Subset(dataset_no_jpeg, train_indices), batch_size=16, shuffle=True)
    train_loader_robust = DataLoader(Subset(dataset_with_jpeg, train_indices), batch_size=16, shuffle=True)
    val_loader_clean = DataLoader(Subset(dataset_no_jpeg, val_indices), batch_size=16, shuffle=False)

    # Define loss function
    criterion = nn.BCEWithLogitsLoss()
    num_epochs = 10

    # 1. TRAIN BASELINE MODEL
    model_baseline = ForensicsClassifier(pretrained=True).to(device)
    optimizer_base = torch.optim.Adam(model_baseline.parameters(), lr=1e-4)
    train_model(
        model_baseline,
        train_loader_base,
        val_loader_clean,
        criterion,
        optimizer_base,
        num_epochs,
        device,
        "Baseline Model (Without JPEG Aug)",
    )

    # Save baseline weights
    os.makedirs("models", exist_ok=True)
    torch.save(model_baseline.state_dict(), "models/baseline_model.pth")
    print("Saved baseline model to models/baseline_model.pth")

    # 2. TRAIN ROBUST MODEL
    model_robust = ForensicsClassifier(pretrained=True).to(device)
    optimizer_robust = torch.optim.Adam(model_robust.parameters(), lr=1e-4)
    train_model(
        model_robust,
        train_loader_robust,
        val_loader_clean,
        criterion,
        optimizer_robust,
        num_epochs,
        device,
        "Robust Model (With JPEG Aug)",
    )

    # Save robust weights (and default model)
    torch.save(model_robust.state_dict(), "models/robust_model.pth")
    torch.save(model_robust.state_dict(), "models/forensics_model.pth")
    print("Saved robust model to models/robust_model.pth and models/forensics_model.pth")

    # 3. BENCHMARK & EVALUATION ACROSS JPEG QUALITY LEVELS
    qualities = [None, 90, 70, 50, 30, 10]
    results_baseline = {}
    results_robust = {}

    print("\n================ BENCHMARKING RESULTS ================")
    print(f"{'Quality':<10} | {'Baseline Acc (%)':<18} | {'Baseline AUC':<12} | {'Robust Acc (%)':<16} | {'Robust AUC':<10}")
    print("-" * 79)

    for q in qualities:
        acc_b, f1_b, auc_b = evaluate_model(model_baseline, val_indices, real_dir, fake_dir, q, device)
        acc_r, f1_r, auc_r = evaluate_model(model_robust, val_indices, real_dir, fake_dir, q, device)

        results_baseline[q] = (acc_b, f1_b, auc_b)
        results_robust[q] = (acc_r, f1_r, auc_r)

        q_str = "Clean" if q is None else f"JPEG {q}"
        print(
            f"{q_str:<10} | "
            f"{acc_b*100:<18.2f} | {auc_b:<12.4f} | "
            f"{acc_r*100:<16.2f} | {auc_r:<10.4f}"
        )

    # Save comparison plot
    generate_and_save_plot(results_baseline, results_robust, qualities)


if __name__ == "__main__":
    main()
