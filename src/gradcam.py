import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import argparse


class GradCAM:
    """Grad-CAM for ResNet18."""

    def __init__(self, model, layer_name="backbone.layer4"):
        self.model = model
        self.gradients = None
        self.activations = None

        # Register hooks
        for name, module in self.model.named_modules():
            if name == layer_name:
                module.register_forward_hook(self._forward_hook)
                module.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor):  # ✅ NOW CORRECTLY INSIDE CLASS
        self.model.zero_grad()
        output = self.model(input_tensor)

        # Binary classifier → scalar
        output = output.squeeze()
        output.backward()

        gradients = self.gradients[0]     # (C, H, W)
        activations = self.activations[0] # (C, H, W)

        # Channel weights
        weights = gradients.mean(dim=(1, 2))  # (C,)

        # Weighted combination
        heatmap = torch.zeros_like(activations[0])

        for i in range(len(weights)):
            heatmap += weights[i] * activations[i]

        heatmap = torch.relu(heatmap)

        heatmap = heatmap.detach().cpu().numpy()
        heatmap = cv2.resize(heatmap, (224, 224))

        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        heatmap = (heatmap * 255).astype(np.uint8)

        return heatmap


class ForensicsClassifier(nn.Module):
    """ResNet18-based binary classifier."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 1)

    def forward(self, x):
        return self.backbone(x)


def load_image(image_path):
    """Robust loader (handles .tif safely)"""
    pil_image = Image.open(image_path).convert("RGB")
    image = np.array(pil_image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image


def apply_gradcam(image_path, model_path, output_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = ForensicsClassifier(pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Create Grad-CAM
    gradcam = GradCAM(model)

    # Load image safely
    image = load_image(image_path)

    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    image_resized = cv2.resize(image, (224, 224))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    input_tensor = transform(image_resized).unsqueeze(0).to(device)

    # Generate heatmap
    heatmap = gradcam.generate(input_tensor)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Resize heatmap to original image size
    heatmap_color = cv2.resize(heatmap_color, (image.shape[1], image.shape[0]))

    overlay = cv2.addWeighted(image, 0.5, heatmap_color, 0.4, 0)

    cv2.imwrite(output_path, overlay)
    print(f"Grad-CAM saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--model", type=str, default="models/forensics_model.pth")
    parser.add_argument("--output", type=str, default="outputs/gradcam/gradcam_output.png")
    args = parser.parse_args()

    apply_gradcam(args.image, args.model, args.output)