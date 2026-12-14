import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from anomaly_detector import FeatureExtractor, IMAGE_SIZE, FEATURE_GRID, score_image, to_tensor
from common import load_calibration, save_calibration

MEMORY_SIZE = 10000
SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def load_images(folder, component, crop):
    paths = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in SUFFIXES)
    if not paths:
        sys.exit(f"No images found in {folder}")
    if crop:
        import inspection

    images = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        if crop:
            found = [d for d in inspection.detect(image, 0.25) if d["Component"].lower() == component]
            if not found:
                continue
            best = max(found, key=lambda d: d["Confidence"])
            image, _ = inspection.padded_crop(image, best["Coordinates"])
        images.append(image)
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("component", choices=sorted(config.ANOMALY_MODELS))
    parser.add_argument("folder", help="folder of photos of good parts")
    parser.add_argument("--crop", action="store_true", help="crop each photo to the detected part")
    args = parser.parse_args()

    random.seed(42)
    torch.manual_seed(42)

    images = load_images(args.folder, args.component, args.crop)
    if len(images) < 10:
        sys.exit(f"Only {len(images)} usable images. Use at least 10 (30 or more is better).")

    random.shuffle(images)
    hold = max(3, len(images) // 5)
    held_out, train = images[:hold], images[hold:]

    extractor = FeatureExtractor()
    with torch.inference_mode():
        features = torch.cat([extractor(to_tensor(img))[0] for img in train])
    keep = torch.randperm(len(features))[:MEMORY_SIZE]
    memory_bank = features[keep].contiguous()

    model_name = (
    "bolt_candidate.pt"
    if args.component == "bolt"
    else f"{args.component}_custom.pt"
    )
    out = Path(config.MODEL_DIR) / "anomaly" / model_name
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "category": args.component, "backbone": "ResNet18", "image_size": IMAGE_SIZE,
        "feature_grid": FEATURE_GRID, "memory_bank": memory_bank, "training_images": len(train),
    }, out)

    bank = torch.nn.functional.normalize(memory_bank, p=2, dim=1)
    scores = np.array([score_image(img, extractor, bank)[0] for img in held_out])
    limit = max(scores.mean() + 3 * scores.std(), scores.max() * 1.1)

    if args.component != "bolt":
        data = load_calibration()
        entry = data.get(args.component.capitalize(), {})
        entry["anomaly_limit"] = {
            "limit": round(float(limit), 4),
            "samples": len(scores),
            "mean": round(float(scores.mean()), 4),
            "max": round(float(scores.max()), 4),
            "updated_at": "trained",
        }
        data[args.component.capitalize()] = entry
        save_calibration(data)
    else:
        print("Bolt candidate calibration NOT applied to live calibration.json.")

    print(f"Trained on {len(train)} images, calibrated on {len(held_out)} held-out images.")
    print(f"Saved {out.relative_to(ROOT)}  |  anomaly limit {limit:.4f}")


if __name__ == "__main__":
    main()
