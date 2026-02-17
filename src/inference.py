import argparse
import os
import torch
from pathlib import Path
from PIL import Image
from torchvision import transforms
import json
from tqdm import tqdm
import shutil
from datetime import datetime, timedelta

from src.models.classifier import get_model
from src.config import MODEL_PATH, IMAGE_SIZE, CONFIDENCE_THRESHOLD, CLASS_NAMES


IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif', '.webp'}


def load_model(model_path=None):
    """
    Load the trained model.
    
    Args:
        model_path: Path to model checkpoint (default: MODEL_PATH from config)
        
    Returns:
        Loaded model and device
    """
    device = torch.device("mps" if torch.backends.mps.is_available() else 
                         "cuda" if torch.cuda.is_available() else "cpu")
    
    model = get_model(num_classes=2, freeze_backbone=False)
    
    if model_path is None:
        model_path = MODEL_PATH
    
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Please train the model first with: python src/models/train.py"
        )
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, device


def get_inference_transform():
    """Get transforms for inference."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])


def classify_image(image_path, model, device):
    """
    Classify a single image.
    
    Args:
        image_path: Path to image file
        model: Loaded model
        device: Device to run on
        
    Returns:
        Dictionary with classification results
    """
    image = Image.open(image_path).convert('RGB')
    transform = get_inference_transform()
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = probabilities.max(1)

    pred_class = CLASS_NAMES[predicted.item()]
    confidence_score = confidence.item()
    prob_non_receipt = probabilities[0][0].item()
    prob_receipt = probabilities[0][1].item()
    
    return {
        "image_path": str(image_path),
        "predicted_class": pred_class,
        "is_receipt": pred_class == "receipt",
        "confidence": confidence_score,
        "probabilities": {
            "non_receipt": prob_non_receipt,
            "receipt": prob_receipt
        }
    }


def is_image_file(filepath):
    """Check if file is an image based on extension."""
    return Path(filepath).suffix.lower() in IMAGE_EXTENSIONS


def is_within_date_range(filepath, since_date):
    """
    Check if file was created or modified within the date range.
    
    Args:
        filepath: Path to file
        since_date: datetime object representing cutoff date
        
    Returns:
        True if file created OR modified after since_date
    """
    try:
        stat = os.stat(filepath)
        # st_ctime: creation time (macOS/Windows) or metadata change (Linux)
        # st_mtime: modification time
        creation_time = datetime.fromtimestamp(stat.st_ctime)
        mod_time = datetime.fromtimestamp(stat.st_mtime)
        
        return creation_time >= since_date or mod_time >= since_date
    except (OSError, IOError):
        return False


def find_image_files(root_dir):
    """
    Efficiently find all image files in directory tree using os.walk.
    
    Args:
        root_dir: Root directory to search
        
    Returns:
        List of Path objects for image files
    """
    image_files = []
    root_path = Path(root_dir)
    
    for dirpath, dirnames, filenames in os.walk(root_path):
        # Skip hidden directories for efficiency
        dirnames[:] = [d for d in dirnames if not d.startswith('.')]
        
        for filename in filenames:
            if is_image_file(filename):
                image_files.append(Path(dirpath) / filename)
    
    return image_files


def classify_directory_with_date_filter(
    directory, 
    model, 
    device, 
    since_date=None,
    threshold=CONFIDENCE_THRESHOLD,
    output_dir=None
):
    """
    Classify images in a directory with date filtering.
    Only copies positively identified receipts to output/positives folder.
    
    Args:
        directory: Path to directory containing images
        model: Loaded model
        device: Device to run on
        since_date: datetime object - only process files created/modified after this date
        threshold: Confidence threshold for considering an image a receipt
        output_dir: Directory to save results and copy positive receipts
        
    Returns:
        List of classification results for positive receipts
    """
    directory = Path(directory)
    
    # Default since_date to 6 months ago if not provided
    if since_date is None:
        since_date = datetime.now() - timedelta(days=180)
    
    print(f"\n{'='*60}")
    print(f"CUSTOM DIRECTORY CLASSIFICATION MODE")
    print(f"{'='*60}")
    print(f"Searching directory: {directory}")
    print(f"Date filter: Files created or modified after {since_date.strftime('%Y-%m-%d')}")
    print(f"Confidence threshold: {threshold}")
    
    print("\nScanning for image files...")
    image_paths = find_image_files(directory)
    print(f"Found {len(image_paths)} image files")

    if not image_paths:
        print("No image files found. Exiting.")
        return []

    print(f"\nFiltering by date range (since {since_date.strftime('%Y-%m-%d')})...")
    filtered_paths = [
        p for p in image_paths
        if is_within_date_range(p, since_date)
    ]
    print(f"Found {len(filtered_paths)} images within date range")

    if not filtered_paths:
        print("No images within date range. Exiting.")
        return []

    if output_dir is None:
        output_dir = Path("results")
    else:
        output_dir = Path(output_dir)

    positives_dir = output_dir / "positives"
    positives_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nPositives will be saved to: {positives_dir}")

    print(f"\nRunning classifier on {len(filtered_paths)} images...")
    results = []
    positives_count = 0

    for img_path in tqdm(filtered_paths, desc="Classifying"):
        try:
            result = classify_image(img_path, model, device)
            is_confident_receipt = result["is_receipt"] and result["confidence"] >= threshold

            if is_confident_receipt:
                results.append(result)
                positives_count += 1

                dest_path = positives_dir / img_path.name
                counter = 1
                while dest_path.exists():
                    stem = img_path.stem
                    suffix = img_path.suffix
                    dest_path = positives_dir / f"{stem}_{counter}{suffix}"
                    counter += 1
                
                shutil.copy2(img_path, dest_path)
                result["copied_to"] = str(dest_path)
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    # Summary
    print(f"\n{'='*60}")
    print(f"CLASSIFICATION COMPLETE")
    print(f"{'='*60}")
    print(f"Total images scanned: {len(image_paths)}")
    print(f"Images within date range: {len(filtered_paths)}")
    print(f"Positive receipts found (confidence >= {threshold}): {positives_count}")
    print(f"Receipts copied to: {positives_dir}")
    
    # Save results to JSON
    results_path = output_dir / "classification_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to: {results_path}")
    
    # Create text log with filenames
    if results:
        receipts_list_path = output_dir / "positives_list.txt"
        with open(receipts_list_path, 'w') as f:
            for r in results:
                f.write(f"{Path(r['image_path']).name}\n")
        print(f"Positive receipts list: {receipts_list_path}")
    
    return results


def classify_directory(directory, model, device, threshold=CONFIDENCE_THRESHOLD, 
                       output_dir=None, copy_receipts=False, organize=False):
    """
    Classify all images in a directory.
    
    Args:
        directory: Path to directory containing images
        model: Loaded model
        device: Device to run on
        threshold: Confidence threshold for considering an image a receipt
        output_dir: Optional directory to save results or copy receipts
        copy_receipts: If True, copy receipt images to output_dir
        organize: If True, organize images into receipts_pred/ and non_receipts_pred/ folders
        
    Returns:
        List of classification results
    """
    directory = Path(directory)
    
    image_paths = [
        p for p in directory.rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not image_paths:
        print(f"No images found in {directory}")
        return []

    print(f"Found {len(image_paths)} images to classify")

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    receipts_dir = None
    non_receipts_dir = None
    if organize and output_dir:
        receipts_dir = output_dir / "receipts_pred"
        non_receipts_dir = output_dir / "non_receipts_pred"
        receipts_dir.mkdir(parents=True, exist_ok=True)
        non_receipts_dir.mkdir(parents=True, exist_ok=True)
        print(f"Organizing results into:")
        print(f"  - {receipts_dir}")
        print(f"  - {non_receipts_dir}")

    results = []
    receipts_found = 0

    for img_path in tqdm(image_paths, desc="Classifying"):
        try:
            result = classify_image(img_path, model, device)
            results.append(result)

            is_confident_receipt = result["is_receipt"] and result["confidence"] >= threshold

            if is_confident_receipt:
                receipts_found += 1
                if organize and output_dir and receipts_dir is not None:
                    dest_path = receipts_dir / img_path.name
                    shutil.copy2(img_path, dest_path)
                elif copy_receipts and output_dir:
                    dest_path = output_dir / img_path.name
                    shutil.copy2(img_path, dest_path)
            else:
                if organize and output_dir and non_receipts_dir is not None:
                    dest_path = non_receipts_dir / img_path.name
                    shutil.copy2(img_path, dest_path)
                    
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    # Summary
    print(f"\n{'='*60}")
    print(f"Classification complete!")
    print(f"Total images: {len(results)}")
    print(f"Receipts found (confidence >= {threshold}): {receipts_found}")
    print(f"Non-receipts: {len(results) - receipts_found}")
    
    if organize and output_dir and receipts_dir is not None and non_receipts_dir is not None:
        print(f"\nOrganized folders:")
        print(f"  - Receipts: {receipts_dir} ({receipts_found} images)")
        print(f"  - Non-receipts: {non_receipts_dir} ({len(results) - receipts_found} images)")
    elif copy_receipts and output_dir:
        print(f"Receipts copied to: {output_dir}")
    
    # Save results to JSON
    if output_dir:
        results_path = output_dir / "classification_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nDetailed results saved to: {results_path}")
        
        # Create text log files with just filenames
        receipts_list_path = output_dir / "receipts_list.txt"
        non_receipts_list_path = output_dir / "non_receipts_list.txt"
        
        with open(receipts_list_path, 'w') as f:
            for r in results:
                if r["is_receipt"] and r["confidence"] >= threshold:
                    f.write(f"{Path(r['image_path']).name}\n")
        
        with open(non_receipts_list_path, 'w') as f:
            for r in results:
                if not (r["is_receipt"] and r["confidence"] >= threshold):
                    f.write(f"{Path(r['image_path']).name}\n")
        
        print(f"Receipt list: {receipts_list_path}")
        print(f"Non-receipt list: {non_receipts_list_path}")
    
    return results


def parse_date(date_string):
    """Parse date string in YYYY-MM-DD format."""
    try:
        return datetime.strptime(date_string, "%Y-%m-%d")
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid date format: '{date_string}'. Use YYYY-MM-DD format."
        )


def main():
    parser = argparse.ArgumentParser(description="Classify images as receipts or non-receipts")
    parser.add_argument("--image", type=str, help="Path to single image")
    parser.add_argument("--dir", type=str, help="Path to directory of images")
    parser.add_argument("--custom-dir", type=str, 
                       help="Custom mode: path to directory tree to search recursively")
    parser.add_argument("--since-date", type=parse_date,
                       help="Date filter (YYYY-MM-DD). Default: 6 months ago. "
                            "Only process files created or modified after this date.")
    parser.add_argument("--model", type=str, help="Path to model checkpoint (optional)")
    parser.add_argument("--threshold", type=float, default=CONFIDENCE_THRESHOLD,
                       help=f"Confidence threshold (default: {CONFIDENCE_THRESHOLD})")
    parser.add_argument("--output", type=str, help="Output directory for results")
    parser.add_argument("--copy-receipts", action="store_true",
                       help="Copy receipt images to output directory")
    parser.add_argument("--organize", action="store_true",
                       help="Organize images into receipts_pred/ and non_receipts_pred/ folders")
    
    args = parser.parse_args()
    
    # Validate arguments
    modes = [args.image, args.dir, args.custom_dir]
    active_modes = [m for m in modes if m is not None]
    if len(active_modes) == 0:
        parser.error("Please specify one mode: --image, --dir, or --custom-dir")
    elif len(active_modes) > 1:
        parser.error("Please specify only one mode: --image, --dir, or --custom-dir")
    
    # Load model
    print("Loading model...")
    model, device = load_model(args.model)
    print(f"Model loaded. Using device: {device}")
    
    # Run inference based on mode
    if args.image:
        result = classify_image(args.image, model, device)
        print("\n" + "="*60)
        print(f"Image: {result['image_path']}")
        print(f"Classification: {result['predicted_class'].upper()}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Receipt Probability: {result['probabilities']['receipt']:.2%}")
        print("="*60)
        
        if result["is_receipt"] and result["confidence"] >= args.threshold:
            print(f"\n✓ This appears to be a receipt (confidence >= {args.threshold})")
        else:
            print(f"\n✗ This does not appear to be a receipt")
    
    elif args.custom_dir:
        # Custom mode with date filtering and positives-only output
        classify_directory_with_date_filter(
            args.custom_dir, 
            model, 
            device,
            since_date=args.since_date,
            threshold=args.threshold,
            output_dir=args.output
        )
    
    else:
        classify_directory(
            args.dir, model, device,
            threshold=args.threshold,
            output_dir=args.output,
            copy_receipts=args.copy_receipts,
            organize=args.organize
        )


if __name__ == "__main__":
    main()
