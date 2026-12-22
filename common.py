# Import libraries for file handling, data processing, and image management.
import os
import re
import json
import shutil

# Import utilities for handling image data and timestamps.
from io import BytesIO
from datetime import datetime

# Import libraries for tabular data and image processing.
import pandas as pd
from PIL import Image

# Import application configuration and required directory paths.
import config
from config import BASE_DIR, DATA_DIR, IMAGE_DIR


# Define paths for inspection records, application settings, and calibration data.
CSV_PATH = os.path.join(DATA_DIR, "inspection_records.csv")
SETTINGS_FILE = os.path.join(DATA_DIR, "settings.json")
CALIBRATION_FILE = os.path.join(DATA_DIR, "calibration.json")


# Create the required data and image directories if they do not exist.
for folder in (DATA_DIR, IMAGE_DIR):
    os.makedirs(folder, exist_ok=True)


# Define default application settings used when no saved configuration exists.
DEFAULT_SETTINGS = {
    "confidence": 0.5,                  # Minimum confidence for object detection.
    "save_images": True,                # Enable saving inspection images.
    "camera_resolution": "1280x720",    # Default camera resolution.
    "camera_fps": 20,                   # Default camera frame rate.
}


# Define the column structure for the inspection records CSV file.
COLUMNS = [
    "Inspection ID", "Date & Time", "Part Type", "Result", "Fault",
    "Image Path", "Annotated Image Path", "Detected Components", "Detection Details",
]


# Read a JSON file and return its contents as a dictionary.
def _read_json(path):
    if os.path.isfile(path):
        try:
            # Open the file and load its JSON contents.
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)

            # Return the data only if it is a valid dictionary.
            if isinstance(data, dict):
                return data

        # Handle missing, corrupted, or inaccessible JSON files.
        except (json.JSONDecodeError, OSError):
            pass

    # Return an empty dictionary if valid data is unavailable.
    return {}


# Safely write dictionary data to a JSON file.
def _write_json(path, data):
    # Ensure the destination directory exists.
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Write data to a temporary file before replacing the original.
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    # Replace the original file with the completed temporary file.
    os.replace(temporary, path)


# Load saved settings and merge them with the default configuration.
def load_settings():
    return {**DEFAULT_SETTINGS, **_read_json(SETTINGS_FILE)}


# Save application settings to the JSON configuration file.
def save_settings(settings):
    _write_json(SETTINGS_FILE, settings)


# Load saved calibration parameters from the calibration JSON file.
def load_calibration():
    return _read_json(CALIBRATION_FILE)


# Save updated calibration parameters to the JSON file.
def save_calibration(data):
    _write_json(CALIBRATION_FILE, data)


# Retrieve the anomaly detection threshold for a specified component.
def anomaly_limit(component):
    """Return the calibrated threshold, factory default, or None if unavailable."""

    # Retrieve calibration data for the specified component.
    entry = load_calibration().get(component.capitalize(), {})

    # Check whether a calibrated anomaly threshold is available.
    limit = entry.get("anomaly_limit", {}).get("limit")
    if limit:
        return float(limit)

    # Fall back to the factory-defined threshold for the anomaly model.
    path = config.anomaly_model_path(component)
    return config.FACTORY_LIMITS.get(os.path.basename(path)) if path else None


# Define the accepted format for short inspection IDs.
SHORT_ID = re.compile(r"^INS-\d{1,6}$")


# Convert older timestamp-based inspection IDs into short sequential IDs.
def _shorten_ids(records):
    """Convert legacy inspection IDs into short sequential IDs once."""

    # Identify records whose inspection IDs do not match the new format.
    ids = records["Inspection ID"].astype(str)
    old = ~ids.str.match(SHORT_ID)

    # Return unchanged records if no conversion is required.
    if records.empty or not old.any():
        return records, False

    # Create a backup of the original CSV before modifying inspection IDs.
    backup = os.path.join(DATA_DIR, "inspection_records_before_short_ids.csv")
    if os.path.isfile(CSV_PATH) and not os.path.isfile(backup):
        shutil.copy(CSV_PATH, backup)

    # Find the highest existing numeric inspection ID.
    taken = ids[~old].str[4:].astype(int)
    number = int(taken.max()) if len(taken) else 0

    # Sort older records by inspection date before assigning new IDs.
    dates = pd.to_datetime(records.loc[old, "Date & Time"], errors="coerce")

    # Assign sequential IDs to older inspection records.
    for index in dates.sort_values(na_position="last").index:
        number += 1
        records.at[index, "Inspection ID"] = f"INS-{number:04d}"

    # Return the updated records and indicate that changes were made.
    return records, True


# Load inspection records from the CSV file.
def load_records():

    # Return an empty DataFrame with the expected columns if the file is missing.
    if not os.path.exists(CSV_PATH):
        return pd.DataFrame(columns=COLUMNS)

    try:
        # Read existing inspection records into a DataFrame.
        records = pd.read_csv(CSV_PATH)

    # Handle empty, malformed, or inaccessible CSV files.
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
        return pd.DataFrame(columns=COLUMNS)

    # Add any missing columns to maintain a consistent data structure.
    for column in COLUMNS:
        if column not in records.columns:
            records[column] = ""

    # Arrange columns in the predefined order.
    records = records[COLUMNS]

    # Convert older inspection IDs into the current short ID format.
    records, changed = _shorten_ids(records)

    # Save the records if any inspection IDs were updated.
    if changed:
        save_records(records)

    return records


# Save inspection records to the CSV file.
def save_records(records):

    # Ensure the data directory exists.
    os.makedirs(DATA_DIR, exist_ok=True)

    # Write records to a temporary CSV file.
    temporary = CSV_PATH + ".tmp"
    records.to_csv(temporary, index=False)

    # Replace the existing CSV with the updated file.
    os.replace(temporary, CSV_PATH)


# Generate the next sequential inspection ID.
def _next_id(records):

    # Extract existing inspection IDs and convert their numeric portions.
    ids = records["Inspection ID"].astype(str)
    numbers = ids[ids.str.match(SHORT_ID)].str[4:].astype(int)

    # Return the next available ID using a four-digit format.
    return f"INS-{(int(numbers.max()) if len(numbers) else 0) + 1:04d}"


# Convert supported image formats into raw byte data.
def _to_bytes(image):

    # Return None when no image is provided.
    if image is None:
        return None

    # Return existing byte data without additional conversion.
    if isinstance(image, (bytes, bytearray)):
        return bytes(image)

    # Convert PIL images into PNG byte data using an in-memory buffer.
    if isinstance(image, Image.Image):
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    # Raise an error if the image format is unsupported.
    raise TypeError("Unsupported image format.")


# Save an image to the application's image directory.
def save_image(image, filename):

    # Convert the image into bytes before saving.
    data = _to_bytes(image)

    # Return an empty path if no image is available.
    if data is None:
        return ""

    # Construct the destination image path.
    path = os.path.join(IMAGE_DIR, filename)

    # Write image bytes to the destination file.
    with open(path, "wb") as file:
        file.write(data)

    # Return the image path relative to the application directory.
    return os.path.relpath(path, BASE_DIR)


# Validate an image path and return its absolute path if the file exists.
def get_image_path(path):

    # Reject empty or invalid path values.
    if not isinstance(path, str) or not path.strip():
        return None

    # Resolve relative paths using the application's base directory.
    full = path if os.path.isabs(path) else os.path.join(BASE_DIR, path)

    # Return the resolved path only if the image file exists.
    return full if os.path.isfile(full) else None


# Save an inspection record along with its original and annotated images.
def save_inspection(part, result, fault, image, annotated_image,
                    detected_components, detection_details):

    # Load existing inspection records and generate a new inspection ID.
    records = load_records()
    inspection_id = _next_id(records)

    # Track saved image paths for cleanup if an error occurs.
    saved = []

    try:
        # Initialize image paths as empty values.
        original_path = annotated_path = ""

        # Save images only when image storage is enabled in application settings.
        if load_settings().get("save_images", True):

            # Save the original inspection image.
            original_path = save_image(image, f"{inspection_id}_original.png")

            # Save the AI-annotated inspection image.
            annotated_path = save_image(annotated_image, f"{inspection_id}_annotated.png")

            # Store saved paths for possible cleanup.
            saved = [original_path, annotated_path]

        # Prepare the inspection details as a dictionary.
        row = {
            "Inspection ID": inspection_id,  # Unique inspection identifier.
            "Date & Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Part Type": str(part),          # Inspected component type.
            "Result": str(result),           # Inspection decision.
            "Fault": str(fault or ""),       # Detected defect or fault description.
            "Image Path": original_path,     # Path to the original image.
            "Annotated Image Path": annotated_path,  # Path to the annotated image.
            "Detected Components": json.dumps(detected_components, default=str),
            "Detection Details": json.dumps(detection_details, default=str),
        }

        # Append the new inspection record and save the updated CSV.
        save_records(pd.concat([records, pd.DataFrame([row])], ignore_index=True))

        # Return the generated inspection ID after successful saving.
        return inspection_id

    # Handle errors during image or inspection record saving.
    except Exception:

        # Remove any images already saved during the failed operation.
        for path in saved:
            full = get_image_path(path)

            if full:
                try:
                    os.remove(full)

                # Ignore cleanup errors and preserve the original exception.
                except OSError:
                    pass

        # Re-raise the original exception for the calling function to handle.
        raise
