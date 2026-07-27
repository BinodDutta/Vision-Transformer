# Food Vision Transformer (ViT) 🍕🍣🥩

A PyTorch implementation of a Vision Transformer (ViT) trained to classify images into three distinct categories: **Pizza**, **Sushi**, and **Steak**.

## Overview

This project explores the mechanics of Vision Transformers from scratch, breaking down images into patches, applying self-attention, and utilizing a learnable `[CLS]` token (`nn.Parameter`) to aggregate global image context for the final prediction.

## Architecture Highlights

- **Framework:** PyTorch
- **Model:** Vision Transformer (ViT)
- **Patch Embedding:** Non-overlapping image patches linearly projected into embeddings.
- **Classification Head:** An MLP head interpreting the final state of the `[CLS]` token to output logits for our 3 target classes.

## Classes

The model is trained on a focused dataset containing the following labels:
1. `pizza`
2. `sushi`
3. `steak`

## Installation

Ensure you have PyTorch and torchvision installed. 

```bash
# Clone the repository
git clone https://github.com/BinodDutta/Vision-Transformer.git
cd vit-food-vision

# Install required packages
pip install torch torchvision matplotlib
```

## Quick Start

```python
import torch
from model import VisionTransformer # Assuming your model class is here

# 1. Initialize the model for 3 classes
model = VisionTransformer(num_classes=3)

# 2. Load a dummy image tensor (Batch Size, Channels, Height, Width)
dummy_image = torch.randn(1, 3, 224, 224)

# 3. Perform a forward pass
logits = model(dummy_image)
print(logits.shape) # Output: torch.Size([1, 3])
```

## Training

*(Add instructions here on how to prepare the dataset and run your training script, e.g., `python train.py`)*

## Connect

- **GitHub:** [@BinodDutta](https://github.com/BinodDutta)
- **X (Twitter):** [@BinodDutta007](https://x.com/BinodDutta007)
