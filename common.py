import os
import re
import json
import shutil
from io import BytesIO
from datetime import datetime

import pandas as pd
from PIL import Image

import config
from config import BASE_DIR, DATA_DIR, IMAGE_DIR

CSV_PATH = os.path.join(DATA_DIR, "inspection_records.csv")
SETTINGS_FILE = os.path.join(DATA_DIR, "settings.json")
CALIBRATION_FILE = os.path.join(DATA_DIR, "calibration.json")

for folder in (DATA_DIR, IMAGE_DIR):
    os.makedirs(folder, exist_ok=True)

DEFAULT_SETTINGS = {
    "confidence": 0.5,
    "save_images": True,
    "camera_resolution": "1280x720",
    "camera_fps": 20,
}

COLUMNS = [
    "Inspection ID", "Date & Time", "Part Type", "Result", "Fault",
    "Image Path", "Annotated Image Path", "Detected Components", "Detection Details",
]


def _read_json(path):
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)
    os.replace(temporary, path)


def load_settings():
    return {**DEFAULT_SETTINGS, **_read_json(SETTINGS_FILE)}


def save_settings(settings):
    _write_json(SETTINGS_FILE, settings)


def load_calibration():
    return _read_json(CALIBRATION_FILE)


def save_calibration(data):
    _write_json(CALIBRATION_FILE, data)


def anomaly_limit(component):
    """Score above which a part is flagged: calibrated value, else factory value, else None."""
    entry = load_calibration().get(component.capitalize(), {})
    limit = entry.get("anomaly_limit", {}).get("limit")
    if limit:
        return float(limit)
    path = config.anomaly_model_path(component)
    return config.FACTORY_LIMITS.get(os.path.basename(path)) if path else None


# ---------- inspection records ----------

SHORT_ID = re.compile(r"^INS-\d{1,6}$")


def _shorten_ids(records):
    """Older records used long timestamp IDs. Give them short sequential ones once."""
    ids = records["Inspection ID"].astype(str)
    old = ~ids.str.match(SHORT_ID)
    if records.empty or not old.any():
        return records, False

    backup = os.path.join(DATA_DIR, "inspection_records_before_short_ids.csv")
    if os.path.isfile(CSV_PATH) and not os.path.isfile(backup):
        shutil.copy(CSV_PATH, backup)

    taken = ids[~old].str[4:].astype(int)
    number = int(taken.max()) if len(taken) else 0

    dates = pd.to_datetime(records.loc[old, "Date & Time"], errors="coerce")
    for index in dates.sort_values(na_position="last").index:
        number += 1
        records.at[index, "Inspection ID"] = f"INS-{number:04d}"
    return records, True


def load_records():
    if not os.path.exists(CSV_PATH):
        return pd.DataFrame(columns=COLUMNS)
    try:
        records = pd.read_csv(CSV_PATH)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
        return pd.DataFrame(columns=COLUMNS)

    for column in COLUMNS:
        if column not in records.columns:
            records[column] = ""
    records = records[COLUMNS]

    records, changed = _shorten_ids(records)
    if changed:
        save_records(records)
    return records


def save_records(records):
    os.makedirs(DATA_DIR, exist_ok=True)
    temporary = CSV_PATH + ".tmp"
    records.to_csv(temporary, index=False)
    os.replace(temporary, CSV_PATH)


def _next_id(records):
    ids = records["Inspection ID"].astype(str)
    numbers = ids[ids.str.match(SHORT_ID)].str[4:].astype(int)
    return f"INS-{(int(numbers.max()) if len(numbers) else 0) + 1:04d}"


# ---------- images ----------

def _to_bytes(image):
    if image is None:
        return None
    if isinstance(image, (bytes, bytearray)):
        return bytes(image)
    if isinstance(image, Image.Image):
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()
    raise TypeError("Unsupported image format.")


def save_image(image, filename):
    data = _to_bytes(image)
    if data is None:
        return ""
    path = os.path.join(IMAGE_DIR, filename)
    with open(path, "wb") as file:
        file.write(data)
    return os.path.relpath(path, BASE_DIR)


def get_image_path(path):
    if not isinstance(path, str) or not path.strip():
        return None
    full = path if os.path.isabs(path) else os.path.join(BASE_DIR, path)
    return full if os.path.isfile(full) else None


def save_inspection(part, result, fault, image, annotated_image,
                    detected_components, detection_details):
    records = load_records()
    inspection_id = _next_id(records)
    saved = []

    try:
        original_path = annotated_path = ""
        if load_settings().get("save_images", True):
            original_path = save_image(image, f"{inspection_id}_original.png")
            annotated_path = save_image(annotated_image, f"{inspection_id}_annotated.png")
            saved = [original_path, annotated_path]

        row = {
            "Inspection ID": inspection_id,
            "Date & Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Part Type": str(part),
            "Result": str(result),
            "Fault": str(fault or ""),
            "Image Path": original_path,
            "Annotated Image Path": annotated_path,
            "Detected Components": json.dumps(detected_components, default=str),
            "Detection Details": json.dumps(detection_details, default=str),
        }
        save_records(pd.concat([records, pd.DataFrame([row])], ignore_index=True))
        return inspection_id

    except Exception:
        for path in saved:
            full = get_image_path(path)
            if full:
                try:
                    os.remove(full)
                except OSError:
                    pass
        raise
