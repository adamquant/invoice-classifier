#!/bin/bash
# Quick setup script for receipt-classifier

set -e

echo "🚀 Receipt Classifier Setup"
echo "============================"

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python_version"

# Check if we're in the right directory
if [ ! -f "pyproject.toml" ]; then
    echo "❌ Error: Please run this script from the receipt-classifier directory"
    exit 1
fi

# Install dependencies
echo ""
echo "📦 Installing dependencies..."
if command -v poetry &> /dev/null; then
    echo "Using Poetry..."
    poetry install
    RUN_PREFIX="poetry run"
else
    echo "Poetry not found, using pip..."
    pip install torch torchvision pillow tqdm scikit-learn matplotlib seaborn
    RUN_PREFIX=""
fi

# Generate non-receipt images
echo ""
echo "🎨 Generating synthetic non-receipt images..."
$RUN_PREFIX python src/data/collect_non_receipts.py --generate 50

# Check data balance
echo ""
echo "📊 Dataset status:"
receipts=$(ls data/receipts/*.jpg 2>/dev/null | wc -l)
non_receipts=$(ls data/non_receipts/*.jpg 2>/dev/null | wc -l)
echo "  Receipts: $receipts"
echo "  Non-receipts: $non_receipts"
echo "  Total: $((receipts + non_receipts))"

if [ "$receipts" -eq 0 ]; then
    echo ""
    echo "⚠️  Warning: No receipt images found!"
    echo "   Please copy your receipt images to: data/receipts/"
fi

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Train the model:"
echo "   $RUN_PREFIX python src/models/train.py"
echo ""
echo "2. Classify an image:"
echo "   $RUN_PREFIX python src/inference.py --image path/to/image.jpg"
echo ""
echo "3. Classify a directory:"
echo "   $RUN_PREFIX python src/inference.py --dir path/to/folder/"
echo ""
