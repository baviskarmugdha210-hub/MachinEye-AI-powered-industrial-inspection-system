# Import os for handling file and directory paths.
import os

# Define the root directory of the application.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Define directories for application data, images, assets, and trained models.
DATA_DIR = os.path.join(BASE_DIR, "data")
IMAGE_DIR = os.path.join(BASE_DIR, "captured_images")
ASSET_DIR = os.path.join(BASE_DIR, "assets")
MODEL_DIR = os.path.join(BASE_DIR, "models")


# Define paths to the primary component detection and gear defect models.
COMPONENT_MODEL = os.path.join(MODEL_DIR, "best (3).pt")
GEAR_MODEL = os.path.join(MODEL_DIR, "gear_defect_best.pt")


# List all mechanical components supported by the inspection system.
COMPONENTS = ["Bearing", "Bolt", "Gear", "Nut"]

# Define available anomaly detection models for individual components.
# Models trained using training/train_anomaly.py are given higher priority.
# Older models are used as fallbacks when preferred models are unavailable.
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

# Define default anomaly thresholds for models that require factory calibration.
FACTORY_LIMITS = {"metal_nut_anomaly_v3.pt": 0.232996}

# Map gear model output classes to defect descriptions displayed in the application.
GEAR_DEFECT_TYPES = {"break": "Broken", "lack": "Broken", "scratch": "Scratch"}

# Return the first available anomaly model for the specified component.
def anomaly_model_path(component):

    # Check model paths in priority order and return the first existing file.
    for path in ANOMALY_MODELS.get(component.lower(), []):
        if os.path.isfile(path):
            return path

    # Return None if no compatible anomaly model is installed.
    return None

# Check the availability of all detection and anomaly models.
def model_status():
    """Return the installation status of all configured inspection models."""

    # Check whether the primary detection models are available.
    status = {
        "Component detector": os.path.isfile(COMPONENT_MODEL),
        "Gear defect detector": os.path.isfile(GEAR_MODEL),
    }

    # Check whether an anomaly screening model exists for each component.
    for name in ("nut", "bolt", "bearing"):
        status[f"{name.capitalize()} anomaly screening"] = anomaly_model_path(name) is not None

    # Return the complete model availability status.
    return status
