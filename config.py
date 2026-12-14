"""Paths and constants shared by the whole app. Importing this is cheap (no ML libraries)."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
IMAGE_DIR = os.path.join(BASE_DIR, "captured_images")
ASSET_DIR = os.path.join(BASE_DIR, "assets")
MODEL_DIR = os.path.join(BASE_DIR, "models")

COMPONENT_MODEL = os.path.join(MODEL_DIR, "best (3).pt")
GEAR_MODEL = os.path.join(MODEL_DIR, "gear_defect_best.pt")

COMPONENTS = ["Bearing", "Bolt", "Gear", "Nut"]

# Anomaly models, best candidate first. A model trained with training/train_anomaly.py
# (<component>_custom.pt) always wins over the older files.
_ANOMALY = os.path.join(MODEL_DIR, "anomaly")
ANOMALY_MODELS = {
    "nut": [
        os.path.join(_ANOMALY, "nut_custom.pt"),
        os.path.join(_ANOMALY, "version_v3", "metal_nut_anomaly_v3.pt"),
    ],
    "bolt": [
    	os.path.join(_ANOMALY, "bolt_candidate.pt"),
    	os.path.join(_ANOMALY, "bolt_custom.pt"),
    	os.path.join(_ANOMALY, "bolt_anomaly.pt"),
    ],
    "bearing": [
        os.path.join(_ANOMALY, "bearing_custom.pt"),
    ],
}

# Limit measured on validation images for the original nut model (P95).
FACTORY_LIMITS = {"metal_nut_anomaly_v3.pt": 0.232996}

# Gear model classes mapped to the three defect categories shown to users.
GEAR_DEFECT_TYPES = {"break": "Broken", "lack": "Broken", "scratch": "Scratch"}


def anomaly_model_path(component):
    for path in ANOMALY_MODELS.get(component.lower(), []):
        if os.path.isfile(path):
            return path
    return None


def model_status():
    """Which models are installed, by display name. Only checks files."""
    status = {
        "Component detector": os.path.isfile(COMPONENT_MODEL),
        "Gear defect detector": os.path.isfile(GEAR_MODEL),
    }
    for name in ("nut", "bolt", "bearing"):
        status[f"{name.capitalize()} anomaly screening"] = anomaly_model_path(name) is not None
    return status

