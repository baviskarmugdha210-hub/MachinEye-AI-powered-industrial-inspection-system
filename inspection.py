"""Detection, screening, decisions and annotation. No Streamlit code lives here."""
import os
from collections import Counter, deque
from datetime import datetime

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO

import config
from anomaly_detector import load_anomaly_model, score_image
from common import anomaly_limit

# BGR colours that match the web palette
GREEN = (107, 157, 31)
RED = (69, 69, 214)
GREY = (168, 153, 139)
WHITE = (255, 255, 255)

_models = {}


def _cached(key, loader):
    if key not in _models:
        _models[key] = loader()
    return _models[key]


def component_model():
    return _cached("component", lambda: YOLO(config.COMPONENT_MODEL))


def gear_model():
    return _cached("gear", lambda: YOLO(config.GEAR_MODEL))


def nut_rust_classifier():
    def load():
        path = os.path.join(
            config.BASE_DIR, "models", "nut_rust_classifier",
            "nut_rust_resnet18.pt"
        )
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()

        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(checkpoint["mean"], checkpoint["std"]),
        ])
        return model, transform

    return _cached("nut_rust_classifier", load)


def nut_discoloration_score(crop):
    model, transform = nut_rust_classifier()
    tensor = transform(crop.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)
    return float(probabilities[0, 1].item())


def anomaly_model(component):
    if config.anomaly_model_path(component) is None:
        return None
    return _cached(("anomaly", component), lambda: load_anomaly_model(component))


# ---------- detection ----------

def new_item(name, confidence, box):
    return {
        "Component": name, "Confidence": round(confidence, 3), "Coordinates": box,
        "Anomaly Score": None, "Anomaly Limit": None, "Anomaly Finding": "Not assessed",
        "Nut Discoloration Score": None,
        "Gear Defect Score": None, "Gear Defect Finding": "Not assessed",
        "Gear Defect Classes": [], "Gear Defect Boxes": [],
        "Defect Type": "", "Reason": "", "Defect Box": None,
    }


def detect(image, confidence):
    model = component_model()
    result = model.predict(source=image, conf=confidence, imgsz=640, verbose=False)[0]
    items = []
    if result.boxes is not None:
        for box in result.boxes:
            coords = [int(v) for v in box.xyxy[0].tolist()]
            items.append(new_item(model.names[int(box.cls[0])], float(box.conf[0]), coords))
    return items


# ---------- anomaly screening (nut, bolt, bearing) ----------

def padded_crop(image, box, margin=0.15):
    """Crop a part with some context and pad it to a square using the border colour.

    Returns the square image and the position of its top-left corner in the full image."""
    x1, y1, x2, y2 = box
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    left, top = max(0, x1 - mx), max(0, y1 - my)
    right, bottom = min(image.width, x2 + mx), min(image.height, y2 + my)
    crop = image.crop((left, top, right, bottom))

    array = np.asarray(crop)
    border = np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]])
    fill = tuple(int(v) for v in np.median(border, axis=0))

    side = max(crop.size)
    square = Image.new("RGB", (side, side), fill)
    offset = ((side - crop.width) // 2, (side - crop.height) // 2)
    square.paste(crop, offset)
    return square, (left - offset[0], top - offset[1])


def classify_defect(crop, patch_map, limit):
    """Name the flagged area Rust, Scratch or Broken and say why.

    This is a rule-based reading of the flagged region (colour, shape, size). It is a
    guide for the inspector, not a trained classifier."""
    side = crop.size[0]
    rgb = np.asarray(crop)

    scores = cv2.resize(patch_map.astype(np.float32), (side, side), interpolation=cv2.INTER_CUBIC)
    flagged = (scores >= max(limit * 0.9, scores.max() * 0.75)).astype(np.uint8)
    cleaned = cv2.morphologyEx(flagged, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    flagged = cleaned if cleaned.any() else flagged

    ys, xs = np.nonzero(flagged)
    box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    area = float(flagged.mean())

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[flagged.astype(bool)]
    rust = float(np.mean((hsv[:, 0] >= 3) & (hsv[:, 0] <= 25) & (hsv[:, 1] >= 70) & (hsv[:, 2] >= 40)))

    contours, _ = cv2.findContours(flagged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    (_, _), (w, h), _ = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    elongation = max(w, h) / max(1.0, min(w, h))

    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    _, part = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([part[0], part[-1], part[:, 0], part[:, -1]])
    if np.median(border) > 127:  # the background should be the dark side
        part = 255 - part
    outline, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solidity = 1.0
    if outline:
        biggest = max(outline, key=cv2.contourArea)
        hull = cv2.contourArea(cv2.convexHull(biggest))
        solidity = cv2.contourArea(biggest) / hull if hull else 1.0

    if rust >= 0.30:
        return "Rust", f"{rust:.0%} of the flagged area is reddish-brown", box
    if solidity < 0.95 or area >= 0.20:
        why = (f"the part outline is irregular (solidity {solidity:.2f})" if solidity < 0.95
               else f"a large area ({area:.0%} of the part) differs from normal")
        return "Broken", why, box
    if elongation >= 2.5:
        return "Scratch", f"the flagged area is a narrow streak (length {elongation:.1f}x its width)", box
    if area < 0.06:
        return "Scratch", "a small surface mark differs from normal", box
    return "Broken", f"a sizeable area ({area:.0%} of the part) differs from normal", box


def screen_anomaly(image, item):
    name = item["Component"].lower()
    label = item["Component"]
    item["Anomaly Finding"] = "Not screened"

    model = anomaly_model(name)
    if model is None:
        item["Reason"] = f"No {name} anomaly model is installed."
        return
    limit = anomaly_limit(name)
    if limit is None:
        item["Reason"] = f"The {name} anomaly limit is not calibrated yet (Calibration & Standards)."
        return

    try:
        crop, (ox, oy) = padded_crop(image, item["Coordinates"])
        score, patch_map = score_image(crop, *model)
    except Exception as error:
        item["Reason"] = f"Screening failed: {error}"
        return

    item["Anomaly Score"] = round(score, 4)
    item["Anomaly Limit"] = round(limit, 4)

    if score < limit:
        item["Anomaly Finding"] = "No anomaly signal"
        item["Reason"] = ""

        if name == "nut":
            try:
                rust_score = nut_discoloration_score(crop)
                item["Nut Discoloration Score"] = round(rust_score, 4)

                if rust_score >= 0.30:
                    item["Anomaly Finding"] = "Possible discoloration"
                    item["Defect Type"] = "Possible Rust / Discoloration"
                    item["Reason"] = (
                        f"Possible Rust / Discoloration: classifier score "
                        f"{rust_score:.3f} is at or above the experimental "
                        f"0.300 screening limit. Manual inspection required."
                    )
            except Exception as error:
                item["Anomaly Finding"] = "Screening unavailable"
                item["Reason"] = f"Nut discoloration screening failed: {error}"

        return

    kind, why, box = classify_defect(crop, patch_map, limit)
    item["Anomaly Finding"] = "Potential anomaly"
    item["Defect Type"] = kind
    item["Defect Box"] = [box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy]
    item["Reason"] = f"{kind}: {why}. Score {score:.3f} is above the {limit:.3f} limit."


# ---------- gear defects ----------

def screen_gear(image, item):
    item["Gear Defect Finding"] = "Screening unavailable"
    try:
        model = gear_model()
        x1, y1, x2, y2 = item["Coordinates"]
        x1, x2 = max(0, min(x1, image.width)), max(0, min(x2, image.width))
        y1, y2 = max(0, min(y1, image.height)), max(0, min(y2, image.height))
        if x2 - x1 < 10 or y2 - y1 < 10:
            raise ValueError("gear crop is too small")

        prediction = model.predict(source=image.crop((x1, y1, x2, y2)), conf=0.25,
                                   imgsz=640, verbose=False)[0]
        boxes = []
        if prediction.boxes is not None:
            for box in prediction.boxes:
                dx1, dy1, dx2, dy2 = [int(v) for v in box.xyxy[0].tolist()]
                boxes.append({
                    "Class": model.names[int(box.cls[0])],
                    "Confidence": round(float(box.conf[0]), 3),
                    "Coordinates": [x1 + dx1, y1 + dy1, x1 + dx2, y1 + dy2],
                })
    except Exception as error:
        item["Reason"] = f"Gear screening failed: {error}"
        return

    item["Gear Defect Boxes"] = boxes
    item["Gear Defect Classes"] = sorted({b["Class"] for b in boxes})

    if not boxes:
        item["Gear Defect Finding"] = "No defect detected by model"
        item["Reason"] = ""
        return

    item["Gear Defect Score"] = max(b["Confidence"] for b in boxes)
    item["Gear Defect Finding"] = "Potential defect"
    types = sorted({config.GEAR_DEFECT_TYPES.get(c.lower(), c.capitalize()) for c in item["Gear Defect Classes"]})
    item["Defect Type"] = ", ".join(types)
    item["Reason"] = (f"The gear model found {', '.join(item['Gear Defect Classes'])} "
                      f"({item['Gear Defect Score']:.0%} confidence).")


def screen_item(image, item):
    name = item["Component"].lower()
    if name == "gear":
        screen_gear(image, item)
    elif name in config.ANOMALY_MODELS:
        screen_anomaly(image, item)
    else:
        item["Reason"] = f"{item['Component']} has no defect screening."
    return item


def screen(image, items):
    for item in items:
        screen_item(image, item)
    return items


# ---------- decision ----------

def verdict(item):
    """'defect', 'clear' or 'unscreened' for one detected component."""
    finding = item.get("Gear Defect Finding") if item["Component"].lower() == "gear" \
        else item.get("Anomaly Finding")
    if finding in (
        "Potential defect",
        "Potential anomaly",
        "Possible discoloration",
    ):
        return "defect"
    if finding in ("No defect detected by model", "No anomaly signal"):
        return "clear"
    return "unscreened"


def decide(items):
    if not items:
        return "REVIEW REQUIRED", "No supported component was found in the image."

    defects = [f"{i['Component']}: {i['Defect Type'] or 'defect'}" for i in items if verdict(i) == "defect"]
    if defects:
        return "REJECT", "Defects found - " + "; ".join(defects) + "."

    open_items = [i for i in items if verdict(i) == "unscreened"]
    if open_items:
        notes = sorted({f"{i['Component']} ({i['Reason'] or 'not screened'})" for i in open_items})
        return "REVIEW REQUIRED", "Not fully screened - " + "; ".join(notes)

    return "ACCEPT", "Every detected component passed screening."


# ---------- drawing ----------

def label_box(frame, text, x, y, color):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    top = max(0, y - h - 8)
    cv2.rectangle(frame, (x, top), (x + w + 8, top + h + 8), color, -1)
    cv2.putText(frame, text, (x + 4, top + h + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)


def annotate(image, items):
    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    for item in items:
        state = verdict(item)
        color = {"defect": RED, "clear": GREEN}.get(state, GREY)
        x1, y1, x2, y2 = item["Coordinates"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        text = f"{item['Component']} {item['Confidence']:.0%}"
        if state == "defect":
            text += f" | {item['Defect Type'] or 'Defect'}"
        label_box(frame, text, x1, y1, color)

        regions = [item["Defect Box"]] if item.get("Defect Box") else []
        regions += [b["Coordinates"] for b in item.get("Gear Defect Boxes", [])]
        for rx1, ry1, rx2, ry2 in regions:
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), RED, 3)
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


# ---------- calibration ----------

def calibrate_limit(component, images, confidence=0.25):
    """Score images of known-good parts and derive the anomaly limit for this camera setup."""
    model = anomaly_model(component)
    if model is None:
        raise FileNotFoundError(f"No anomaly model is installed for {component}.")

    scores = []
    for image in images:
        found = [d for d in detect(image, confidence) if d["Component"].lower() == component]
        if found:
            best = max(found, key=lambda d: d["Confidence"])
            crop, _ = padded_crop(image, best["Coordinates"])
            scores.append(score_image(crop, *model)[0])

    if not scores:
        raise ValueError(f"No {component} was detected in the uploaded images.")

    values = np.array(scores)
    limit = max(values.mean() + 3 * values.std(), values.max() * 1.1) if len(values) >= 5 \
        else values.max() * 1.25
    return {
        "limit": round(float(limit), 4), "samples": len(values),
        "mean": round(float(values.mean()), 4), "max": round(float(values.max()), 4),
        "updated_at": datetime.now().strftime("%d %b %Y, %H:%M"),
    }


# ---------- live tracking ----------

class Track:
    """Remembers what recent frames said about one tracked part so the verdict stays steady."""

    def __init__(self):
        self.labels = deque(maxlen=10)
        self.flags = deque(maxlen=6)
        self.types = deque(maxlen=6)
        self.note = ""
        self.flagged = False
        self.screened = -999
        self.last_seen = 0

    def label(self):
        return Counter(self.labels).most_common(1)[0][0]

    def add(self, item):
        state = verdict(item)
        if state == "unscreened":
            self.note = item["Reason"]
            return
        self.note = ""
        self.flags.append(state == "defect")
        if state == "defect":
            self.types.append(item["Defect Type"])

    def state(self):
        if self.note and not self.flags:
            return "review"
        if len(self.flags) < 3:
            return "checking"
        share = sum(self.flags) / len(self.flags)
        # needs a clear majority to flag, and a clear majority of normal frames to unflag
        self.flagged = share > 0.34 if self.flagged else share >= 0.6
        return "defect" if self.flagged else "clear"

    def defect_type(self):
        return Counter(self.types).most_common(1)[0][0] if self.types else "Defect"


class LiveInspector:

    def __init__(self, confidence, interval=8):
        self.model = YOLO(config.COMPONENT_MODEL)
        self.confidence = confidence
        self.interval = interval
        self.frame = 0
        self.tracks = {}

    def process(self, bgr):
        self.frame += 1
        result = self.model.track(source=bgr, persist=True, tracker="bytetrack.yaml",
                                  conf=self.confidence, imgsz=640, verbose=False)[0]
        pil = None
        shown = []

        for index, box in enumerate(result.boxes if result.boxes is not None else []):
            coords = [int(v) for v in box.xyxy[0].tolist()]
            item = new_item(self.model.names[int(box.cls[0])], float(box.conf[0]), coords)
            track_id = int(box.id[0]) if box.id is not None else -(index + 1)

            track = self.tracks.setdefault(track_id, Track())
            track.labels.append(item["Component"])
            track.last_seen = self.frame
            item["Component"] = track.label()

            if self.frame - track.screened >= self.interval:
                pil = pil or Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                screen_item(pil, item)
                track.add(item)
                track.screened = self.frame
            shown.append((track_id, item, track))

        for track_id, item, track in shown:
            self.draw(bgr, track_id, item, track)

        self.tracks = {k: t for k, t in self.tracks.items() if self.frame - t.last_seen <= 60}
        return bgr

    def draw(self, frame, track_id, item, track):
        state = track.state()
        color = {"defect": RED, "clear": GREEN}.get(state, GREY)
        text = {
            "defect": f"DEFECT: {track.defect_type()}",
            "clear": "OK",
            "checking": "Checking...",
            "review": "Not screened",
        }[state]

        x1, y1, x2, y2 = item["Coordinates"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label_box(frame, f"#{track_id} {item['Component']} | {text}", x1, y1, color)
        if state == "review" and track.note:
            cv2.putText(frame, track.note[:60], (x1, min(frame.shape[0] - 8, y2 + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
