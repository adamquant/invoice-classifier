# Configuration
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

# Data paths
RECEIPTS_DIR = DATA_DIR / "receipts"
NON_RECEIPTS_DIR = DATA_DIR / "non_receipts"

# Model paths
MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"
ONNX_PATH = CHECKPOINT_DIR / "model.onnx"

# Training configuration
BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# Image configuration
IMAGE_SIZE = 224
NUM_CLASSES = 2

# Data splits
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.2

# Early stopping
EARLY_STOPPING_PATIENCE = 5

# Confidence threshold for inference
CONFIDENCE_THRESHOLD = 0.9

# Class names
CLASS_NAMES = ["non_receipt", "receipt"]
