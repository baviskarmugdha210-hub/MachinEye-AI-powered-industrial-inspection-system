
# Import libraries for command-line arguments, randomization, and system operations.
import argparse
import random
import sys
from pathlib import Path

# Import numerical computing and deep learning libraries.
import numpy as np
import torch

# Import PIL for image loading and processing.
from PIL import Image


# Determine the project root directory using the script's location.
ROOT = Path(__file__).resolve().parents[1]

# Add the project root to Python's module search path.
sys.path.insert(0, str(ROOT))


# Import application configuration and anomaly detection utilities.
import config
from anomaly_detector import FeatureExtractor, IMAGE_SIZE, FEATURE_GRID, score_image, to_tensor
from common import load_calibration, save_calibration


# Define the maximum number of feature vectors stored in the memory bank.
MEMORY_SIZE = 10000

# Define supported image file extensions.
SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


# Load and optionally crop images belonging to the specified component.
def load_images(folder, component, crop):

    # Recursively collect supported image files from the input directory.
    paths = sorted(
        p for p in Path(folder).rglob("*")
        if p.suffix.lower() in SUFFIXES
    )

    # Stop execution if the specified directory contains no supported images.
    if not paths:
        sys.exit(f"No images found in {folder}")

    # Import the inspection module only when component cropping is requested.
    if crop:
        import inspection

    images = []

    # Process each image individually.
    for path in paths:

        # Open the image and convert it to RGB format.
        image = Image.open(path).convert("RGB")

        if crop:
            # Detect mechanical components using the existing object detection model.
            found = [
                d for d in inspection.detect(image, 0.25)
                if d["Component"].lower() == component
            ]

            # Skip images where the required component cannot be detected.
            if not found:
                continue

            # Select the detection with the highest confidence score.
            best = max(found, key=lambda d: d["Confidence"])

            # Crop the detected component with additional surrounding padding.
            image, _ = inspection.padded_crop(
                image, best["Coordinates"]
            )

        # Add the processed image to the collection.
        images.append(image)

    return images


# Main function responsible for training and calibrating the anomaly model.
def main():

    # Initialize the command-line argument parser.
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Accept the component type for which the anomaly model will be trained.
    parser.add_argument(
        "component",
        choices=sorted(config.ANOMALY_MODELS)
    )

    # Accept the directory containing images of normal components.
    parser.add_argument(
        "folder",
        help="folder of photos of good parts"
    )

    # Enable optional automatic cropping of detected components.
    parser.add_argument(
        "--crop",
        action="store_true",
        help="crop each photo to the detected part"
    )

    # Parse the supplied command-line arguments.
    args = parser.parse_args()

    # Set fixed random seeds for reproducible training and sampling.
    random.seed(42)
    torch.manual_seed(42)

    # Load the normal component images from the specified directory.
    images = load_images(args.folder, args.component, args.crop)

    # Require a minimum number of usable images before training.
    if len(images) < 10:
        sys.exit(
            f"Only {len(images)} usable images. Use at least 10 (30 or more is better)."
        )

    # Randomly shuffle images before splitting them into training and validation sets.
    random.shuffle(images)

    # Reserve approximately 20% of images for held-out calibration.
    hold = max(3, len(images) // 5)
    held_out, train = images[:hold], images[hold:]

    # Initialize the pretrained ResNet18 feature extractor.
    extractor = FeatureExtractor()

    # Extract visual feature vectors from all training images without gradient calculations.
    with torch.inference_mode():
        features = torch.cat([
            extractor(to_tensor(img))[0] for img in train
        ])

    # Randomly select up to 10,000 feature vectors for the memory bank.
    keep = torch.randperm(len(features))[:MEMORY_SIZE]
    memory_bank = features[keep].contiguous()

    # Select the output model filename based on the component being trained.
    model_name = (
        "bolt_comparison.pt"
        if args.component == "bolt"
        else f"{args.component}_custom.pt"
    )

    # Define the destination path for the trained anomaly model.
    out = Path(config.MODEL_DIR) / "anomaly" / model_name

    # Create the output directory if it does not already exist.
    out.parent.mkdir(parents=True, exist_ok=True)

    # Save the feature memory bank and model configuration.
    torch.save({
        "category": args.component,       # Component associated with the model.
        "backbone": "ResNet18",            # Feature extraction architecture.
        "image_size": IMAGE_SIZE,          # Required input image dimensions.
        "feature_grid": FEATURE_GRID,      # Spatial feature grid dimensions.
        "memory_bank": memory_bank,        # Stored normal feature representations.
        "training_images": len(train),     # Number of images used for training.
    }, out)

    # Normalize memory bank vectors for cosine similarity calculations.
    bank = torch.nn.functional.normalize(
        memory_bank, p=2, dim=1
    )

    # Calculate anomaly scores for the held-out normal images.
    scores = np.array([
        score_image(img, extractor, bank)[0]
        for img in held_out
    ])

    # Calculate the anomaly threshold using the mean, standard deviation,
    # and maximum score of the held-out normal images.
    limit = max(
        scores.mean() + 3 * scores.std(),
        scores.max() * 1.1
    )

    # Update calibration settings for components other than Bolt.
    if args.component != "bolt":

        # Load existing calibration data.
        data = load_calibration()

        # Retrieve the existing configuration for the selected component.
        entry = data.get(args.component.capitalize(), {})

        # Store the newly calculated anomaly threshold and calibration details.
        entry["anomaly_limit"] = {
            "limit": round(float(limit), 4),
            "samples": len(scores),
            "mean": round(float(scores.mean()), 4),
            "max": round(float(scores.max()), 4),
            "updated_at": "trained",
        }

        # Update the component's calibration entry.
        data[args.component.capitalize()] = entry

        # Save the updated calibration configuration.
        save_calibration(data)

    else:
        # Prevent experimental Bolt candidate calibration from modifying live settings.
        print("Bolt candidate calibration NOT applied to live calibration.json.")

    # Display training, calibration, model output, and threshold information.
    print(
        f"Trained on {len(train)} images, calibrated on {len(held_out)} held-out images."
    )
    print(
        f"Saved {out.relative_to(ROOT)}  |  anomaly limit {limit:.4f}"
    )


# Execute the main training function when this script is run directly.
if __name__ == "__main__":
    main()
