# Compression-Aware Image Forensics

## Problem Statement
Detecting whether an image is authentic or tampered (forgeries, splicing, etc.) is a critical challenge. However, images shared online are often subjected to heavy JPEG compression, which destroys the subtle high-frequency artifacts that forensic models typically rely on. This project aims to build a robust binary classification model (real vs. fake) that can maintain accuracy even when analyzing highly compressed images.

## Key Idea
The core concept is **compression-aware training**. By introducing JPEG compression augmentation during the dataset loading process, the model learns to identify robust forensic traces that survive the compression process, rather than overfitting to fragile artifacts.

## Dataset
- **Source:** A subset of the CASIA 2.0 dataset.
- **Location:** 
  - Real images: `data/raw/images/real/`
  - Fake/Tampered images: `data/raw/images/fake/`

## Method
1. **Model Architecture:** A ResNet18-based Convolutional Neural Network (CNN) fine-tuned for binary classification using `BCEWithLogitsLoss`.
2. **Data Augmentation:** JPEG compression (quality 20–50) applied during loading to simulate real-world social media compression and improve model robustness.
3. **Explainability:** Grad-CAM is implemented to generate heatmaps highlighting the regions in the image that the model focuses on to make its predictions.

## Results
- **Validation Accuracy:** ~73% on the validation set.

## Example Usage

### Training the Model
To train the model from scratch, run:
```bash
python src/train.py
```
*Note: The script expects the dataset to be in `data/raw/images/`. After training, the model weights will be saved to `models/forensics_model.pth`.*

### Grad-CAM Inference
To generate an explainability heatmap for a specific image, run:
```bash
python src/gradcam.py --image path/to/your/image.jpg
```
*By default, this will load the model from `models/forensics_model.pth` and save the resulting heatmap overlay to `outputs/gradcam/gradcam_output.png`.*

## Project Structure
```text
image-forensics/
│
├── data/                 # Dataset folder
│   ├── raw/
│   └── processed/
│
├── src/                  # Source code
│   ├── dataset.py        # PyTorch Dataset implementation
│   ├── train.py          # Training loop and model definition
│   └── gradcam.py        # Grad-CAM visualization logic
│
├── models/               # Saved model weights
│   └── forensics_model.pth
│
├── outputs/              # Outputs and logs
│   ├── gradcam/          # Generated Grad-CAM heatmaps
│   └── logs/
│
├── README.md             # Project documentation
├── requirements.txt      # Python dependencies
└── .gitignore            # Git ignore file
```

## Future Improvements
- Expand the dataset to include a wider variety of manipulation types.
- Experiment with more advanced architectures (e.g., EfficientNet, Vision Transformers) or frequency-domain inputs.
- Incorporate comprehensive evaluation metrics (AUC-ROC, F1-Score).
