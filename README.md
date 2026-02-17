# Receipt Classifier

Binary image classifier to distinguish receipt images from non-receipt images using transfer learning with EfficientNet-B0.

## Quick Start

### 1. Install Dependencies

```bash
# Using Poetry (recommended)
cd receipt-classifier
poetry install

# Or using pip
pip install torch torchvision pillow tqdm scikit-learn matplotlib seaborn
```

### 2. Prepare Data

```bash
# Copy your receipt images to data/receipts/
cp /path/to/your/receipts/*.jpg data/receipts/

# Add non-receipt images to data/non_receipts/
cp /path/to/non_receipts/*.jpg data/non_receipts/
```

### 3. Train the Model

```bash
poetry run python src/models/train.py
```

Training will:
- Load EfficientNet-B0 pretrained on ImageNet
- Fine-tune on your receipt/non-receipt dataset
- Save the best model to `checkpoints/best_model.pth`
- Export to ONNX format for fast inference

### 4. Run Inference

```bash
# Classify a single image
poetry run python src/inference.py --image path/to/image.jpg

# Classify entire directory
poetry run python src/inference.py --dir path/to/folder/

# Filter receipts only (confidence > 0.9)
poetry run python src/inference.py --dir path/to/folder/ --threshold 0.9 --output receipts_only/
```

## Project Structure

```
receipt-classifier/
├── src/
│   ├── models/
│   │   ├── classifier.py    # Model architecture
│   │   └── train.py         # Training script
│   ├── data/
│   │   ├── dataset.py       # Dataset loading and transforms
│   │   └── prepare_data.py  # Data utilities
│   ├── inference.py         # Inference on new images
│   └── config.py            # Configuration
├── data/
│   ├── receipts/            # Receipt images
│   └── non_receipts/        # Non-receipt images
├── checkpoints/             # Saved models
└── notebooks/
    └── training_analysis.ipynb
```

## Model Details

- **Architecture**: EfficientNet-B0 (pretrained)
- **Input**: 224x224 RGB images
- **Output**: Binary classification (receipt vs non-receipt)
- **Training**: Transfer learning with frozen base, fine-tuned classifier head
- **Data Augmentation**: Random rotation, brightness/contrast, horizontal flip

## Performance

Expected accuracy on balanced dataset: 95-98%
Inference time per image: ~10ms on CPU, ~2ms on GPU

## Requirements

- Python 3.11-3.14
- PyTorch 2.0+
- ~500MB disk space for model
- 4GB+ RAM for training
