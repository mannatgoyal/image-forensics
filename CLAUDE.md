# CLAUDE.md

## Project: Compression-Aware Image Forensics (MVP)

### Overview
This project builds a binary classifier (real vs fake) using the CASIA 2.0 dataset.

The key novelty is robustness to heavy JPEG compression (quality 20–50).

---

## Data Structure

data/raw/
├── images/
│   ├── real/
│   └── fake/
├── masks/

---

## Existing Code

- create_subset.py → dataset preparation (DONE)
- dataset.py → PyTorch Dataset (ForensicsDataset) (DONE)
- train.py → training script (TO BE IMPLEMENTED)

---

## Task Objectives

- Train a binary classifier (real vs fake)
- Use pretrained ResNet18
- Apply JPEG compression during training
- Implement minimal training loop
- Later: add Grad-CAM visualization

---

## Instructions for Claude (CRITICAL)

- Always prefer **creating or editing files directly**
- Do NOT ask unnecessary questions
- Do NOT give explanations unless explicitly asked
- Assume dataset and dataset.py are already correct
- Keep code minimal and runnable
- Do NOT introduce frameworks (no Kedro, no abstractions)

---

## Coding Constraints

- Use PyTorch only
- Use BCEWithLogitsLoss
- Output must be a single logit (binary classification)
- Use Adam optimizer (lr=1e-4)
- Use GPU if available
- Keep scripts simple and executable

---

## Execution Behavior

When given a task:
1. Directly create or modify the required file
2. Do not return explanations
3. Output only the final code
4. Prioritize working code over completeness

---

## Important Notes

- This is NOT a segmentation task
- Masks are not required for training at this stage
- Focus on classification first