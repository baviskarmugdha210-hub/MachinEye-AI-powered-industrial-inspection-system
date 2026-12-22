import os  # file path helpers (building model paths)
from collections import Counter, deque  # Counter = majority vote; deque = fixed-size rolling window
from datetime import datetime  # timestamp for calibration results
import cv2  # OpenCV: image processing and drawing
import numpy as np  # numerical arrays
from PIL import Image  # Pillow: image objects (crop, paste, size)
import torch  # PyTorch: deep learning runtime
import torch.nn as nn  # neural network layers (used to replace ResNet's last layer)
from torchvision import models, transforms  # ResNet architecture + image preprocessing
from ultralytics import YOLO  # YOLO object detection models
import config  # project settings (model paths, component lists, etc.)
from anomaly_detector import load_anomaly_model, score_image  # anomaly model loader and scorer
from common import anomaly_limit  # reads the calibrated anomaly threshold for a component

GREEN = (107, 157, 31)  # colour for "OK" parts (BGR order used by OpenCV)
RED = (69, 69, 214)  # colour for defective parts
GREY = (168, 153, 139)  # colour for unscreened / still-checking parts
WHITE = (255, 255, 255)  # label text colour

_models = {}  # cache dictionary so each model is loaded only once

def _cached(key, loader):  # generic "load once, reuse" helper
    if key not in _models:  # model not loaded yet?
        _models[key] = loader()  # call the loader function and store the result
    return _models[key]  # return the cached model

def component_model():  # returns the YOLO model that detects Bearing/Bolt/Gear/Nut
    return _cached("component", lambda: YOLO(config.COMPONENT_MODEL))  # load from configured path, cached

def gear_model():  # returns the YOLO model that finds gear defects
    return _cached("gear", lambda: YOLO(config.GEAR_MODEL))  # load from configured path, cached

def bolt_classifier():
    def load():
        path = os.path.join(config.BASE_DIR, "models", "bolt_classifier.pt")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(checkpoint["classes"]))
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
        return model, transform, checkpoint["classes"]
    return _cached("bolt_classifier", load)


def classify_bolt(crop):
    model, transform, classes = bolt_classifier()
    tensor = transform(crop.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    index = int(probabilities.argmax().item())
    return classes[index], float(probabilities[index].item())


def nut_rust_classifier():  # returns (ResNet18 rust classifier, its preprocessing)
    def load():  # inner loader, runs only on first call
        path = os.path.join(  # build the path to the weights file
            config.BASE_DIR, "models", "nut_rust_classifier",  # folder inside the project
            "nut_rust_resnet18.pt"  # weights file name
        )
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)  # load saved checkpoint onto CPU
        model = models.resnet18(weights=None)  # create an empty ResNet18 (no pretrained weights)
        model.fc = nn.Linear(model.fc.in_features, 2)  # replace final layer with 2 outputs (normal / rust)
        model.load_state_dict(checkpoint["state_dict"])  # fill the network with the trained weights
        model.eval()  # inference mode (disables dropout/batchnorm updates)

        transform = transforms.Compose([  # chain of preprocessing steps
            transforms.Resize((224, 224)),  # resize to ResNet's input size
            transforms.ToTensor(),  # convert image to a tensor with values 0-1
            transforms.Normalize(checkpoint["mean"], checkpoint["std"]),  # normalise with training mean/std
        ])
        return model, transform  # give back both

    return _cached("nut_rust_classifier", load)  # load once and cache

def nut_discoloration_score(crop):  # probability (0-1) that a nut crop is rusty
    model, transform = nut_rust_classifier()  # get cached classifier + preprocessing
    tensor = transform(crop.convert("RGB")).unsqueeze(0)  # preprocess and add batch dimension
    with torch.no_grad():  # no gradients needed for inference
        probabilities = torch.softmax(model(tensor), dim=1)  # convert raw outputs into probabilities
    return float(probabilities[0, 1].item())  # probability of class 1 (rust) as a Python float

def anomaly_model(component):  # returns the anomaly model for a component, or None
    if config.anomaly_model_path(component) is None:  # no model file configured for it
        return None  # signal "not available"
    return _cached(("anomaly", component), lambda: load_anomaly_model(component))  # load and cache per component

def new_item(name, confidence, box):  # builds a blank result record for one detected part
    return {
        "Component": name, "Confidence": round(confidence, 3), "Coordinates": box,  # what was detected and where
        "Anomaly Score": None, "Anomaly Limit": None, "Anomaly Finding": "Not assessed",  # anomaly results (filled later)
        "Nut Discoloration Score": None,
        "Rust Score": None,  # rust score for nuts (filled later)
        "Gear Defect Score": None, "Gear Defect Finding": "Not assessed",  # gear model results (filled later)
        "Gear Defect Classes": [], "Gear Defect Boxes": [],  # gear defect names and locations
        "Defect Type": "", "Reason": "", "Defect Box": None,  # final defect label, explanation, location
    }

def detect(image, confidence):  # find all components in an image
    model = component_model()  # get the YOLO detector
    result = model.predict(source=image, conf=confidence, imgsz=640, verbose=False)[0]  # run detection on first (only) image
    items = []  # list of detected parts
    if result.boxes is not None:  # any detections?
        for box in result.boxes:  # loop over each detection
            coords = [int(v) for v in box.xyxy[0].tolist()]  # box corners as integers [x1,y1,x2,y2]
            items.append(new_item(model.names[int(box.cls[0])], float(box.conf[0]), coords))  # class name, confidence, box
    return items  # return all detected parts


def padded_crop(image, box, margin=0.15):  # crop a part with context, make it square
    """Crop a part with some context and pad it to a square using the border colour.

    Returns the square image and the position of its top-left corner in the full image."""
    x1, y1, x2, y2 = box  # unpack box corners
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)  # extra margin in pixels (15% of width/height)
    left, top = max(0, x1 - mx), max(0, y1 - my)  # expand left/top, but not past the image edge
    right, bottom = min(image.width, x2 + mx), min(image.height, y2 + my)  # expand right/bottom, clamped
    crop = image.crop((left, top, right, bottom))  # cut out the region

    array = np.asarray(crop)  # convert crop to a numpy array
    border = np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]])  # collect top, bottom, left, right edge pixels
    fill = tuple(int(v) for v in np.median(border, axis=0))  # typical background colour = median of the edge pixels

    side = max(crop.size)  # square side = longer dimension
    square = Image.new("RGB", (side, side), fill)  # blank square filled with background colour
    offset = ((side - crop.width) // 2, (side - crop.height) // 2)  # centre position for the crop
    square.paste(crop, offset)  # place crop in the middle of the square
    return square, (left - offset[0], top - offset[1])  # square image + where its top-left sits in the full image

def classify_defect(crop, patch_map, limit):  # decide Rust / Scratch / Broken
    """Name the flagged area Rust, Scratch or Broken and say why.

    This is a rule-based reading of the flagged region (colour, shape, size). It is a
    guide for the inspector, not a trained classifier."""
    side = crop.size[0]  # crop is square, so width = side
    rgb = np.asarray(crop)  # crop as numpy array

    scores = cv2.resize(patch_map.astype(np.float32), (side, side), interpolation=cv2.INTER_CUBIC)  # enlarge the coarse anomaly map to image size
    flagged = (scores >= max(limit * 0.9, scores.max() * 0.75)).astype(np.uint8)  # mask of pixels with high anomaly score
    cleaned = cv2.morphologyEx(flagged, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))  # remove tiny noise specks
    flagged = cleaned if cleaned.any() else flagged  # use cleaned mask unless it removed everything

    ys, xs = np.nonzero(flagged)  # coordinates of all flagged pixels
    box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))  # bounding box around the flagged area
    area = float(flagged.mean())  # fraction of the crop that is flagged

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[flagged.astype(bool)]  # HSV colours of only the flagged pixels
    rust = float(np.mean((hsv[:, 0] >= 3) & (hsv[:, 0] <= 25) & (hsv[:, 1] >= 70) & (hsv[:, 2] >= 40)))  # share of pixels that are reddish-brown (hue, saturation, brightness test)

    contours, _ = cv2.findContours(flagged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # outlines of flagged regions
    (_, _), (w, h), _ = cv2.minAreaRect(max(contours, key=cv2.contourArea))  # tightest rotated rectangle around the biggest region
    elongation = max(w, h) / max(1.0, min(w, h))  # length/width ratio (high = long thin streak)

    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0)  # grayscale + blur to reduce noise
    _, part = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)  # automatic threshold to separate part from background
    border = np.concatenate([part[0], part[-1], part[:, 0], part[:, -1]])  # edge pixels of the thresholded image
    if np.median(border) > 127:  # the background should be the dark side
        part = 255 - part  # background came out white, so invert
    outline, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # outline of the part itself
    solidity = 1.0  # default: perfectly solid shape
    if outline:  # if an outline was found
        biggest = max(outline, key=cv2.contourArea)  # take the largest one (the part)
        hull = cv2.contourArea(cv2.convexHull(biggest))  # area of its convex hull (rubber-band shape)
        solidity = cv2.contourArea(biggest) / hull if hull else 1.0  # part area / hull area; low = chipped or irregular

    if rust >= 0.30:  # 30%+ of flagged area looks like rust
        return "Rust", f"{rust:.0%} of the flagged area is reddish-brown", box  # label, reason, location
    if solidity < 0.95 or area >= 0.20:  # irregular outline or very large flagged area
        why = (f"the part outline is irregular (solidity {solidity:.2f})" if solidity < 0.95  # reason: shape
               else f"a large area ({area:.0%} of the part) differs from normal")  # reason: size
        return "Broken", why, box  # classify as Broken
    if elongation >= 2.5:  # long narrow flagged shape
        return "Scratch", f"the flagged area is a narrow streak (length {elongation:.1f}x its width)", box  # Scratch
    if area < 0.06:  # very small flagged area
        return "Scratch", "a small surface mark differs from normal", box  # small mark = Scratch
    return "Broken", f"a sizeable area ({area:.0%} of the part) differs from normal", box  # fallback: Broken

def screen_anomaly(image, item):  # anomaly screening for Bearing / Bolt / Nut
    name = item["Component"].lower()  # lowercase name for lookups
    label = item["Component"]  # original-case name (currently unused)
    item["Anomaly Finding"] = "Not screened"  # default until proven otherwise

    model = anomaly_model(name)  # get the anomaly model
    if model is None:  # none installed
        item["Reason"] = f"No {name} anomaly model is installed."  # explain
        return  # stop
    limit = anomaly_limit(name)  # calibrated threshold
    if limit is None:  # not calibrated yet
        item["Reason"] = f"The {name} anomaly limit is not calibrated yet (Calibration & Standards)."  # explain
        return  # stop

    try:  # guard against model errors
        crop, (ox, oy) = padded_crop(image, item["Coordinates"])  # square crop + its offset in the full image
        score, patch_map = score_image(crop, *model)  # anomaly score and per-patch heat map
    except Exception as error:  # anything went wrong
        item["Reason"] = f"Screening failed: {error}"  # record the error
        return  # stop

    item["Anomaly Score"] = round(score, 4)  # store score
    item["Anomaly Limit"] = round(limit, 4)  # store limit used

    if score < limit:  # below threshold = looks normal
        item["Anomaly Finding"] = "No anomaly signal"  # mark as clear
        item["Reason"] = ""  # nothing to explain

        return  # done for the normal case

    kind, why, box = classify_defect(crop, patch_map, limit)  # score too high: name the defect type
    item["Anomaly Finding"] = "Potential anomaly"  # flag it
    item["Defect Type"] = kind  # Rust / Scratch / Broken
    item["Defect Box"] = [box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy]  # convert crop coords to full-image coords
    item["Reason"] = f"{kind}: {why}. Score {score:.3f} is above the {limit:.3f} limit."  # human-readable explanation


def screen_gear(image, item):  # gear screening using the gear defect YOLO model
    item["Gear Defect Finding"] = "Screening unavailable"  # default until it succeeds
    try:  # guard against errors
        model = gear_model()  # get gear defect model
        x1, y1, x2, y2 = item["Coordinates"]  # gear box
        x1, x2 = max(0, min(x1, image.width)), max(0, min(x2, image.width))  # clamp x values inside image
        y1, y2 = max(0, min(y1, image.height)), max(0, min(y2, image.height))  # clamp y values inside image
        if x2 - x1 < 10 or y2 - y1 < 10:  # crop too tiny
            raise ValueError("gear crop is too small")  # trigger error handling

        prediction = model.predict(source=image.crop((x1, y1, x2, y2)), conf=0.25,  # run on the gear crop only
                                   imgsz=640, verbose=False)[0]  # image size, quiet output, first result
        boxes = []  # defect boxes found
        if prediction.boxes is not None:  # any defects?
            for box in prediction.boxes:  # loop through each
                dx1, dy1, dx2, dy2 = [int(v) for v in box.xyxy[0].tolist()]  # box relative to crop
                boxes.append({  # store defect info
                    "Class": model.names[int(box.cls[0])],  # defect class name
                    "Confidence": round(float(box.conf[0]), 3),  # confidence
                    "Coordinates": [x1 + dx1, y1 + dy1, x1 + dx2, y1 + dy2],  # convert to full-image coords
                })
    except Exception as error:  # something failed
        item["Reason"] = f"Gear screening failed: {error}"  # record error
        return  # stop

    item["Gear Defect Boxes"] = boxes  # save boxes
    item["Gear Defect Classes"] = sorted({b["Class"] for b in boxes})  # unique, sorted class names

    if not boxes:  # no defects found
        item["Gear Defect Finding"] = "No defect detected by model"  # clear
        item["Reason"] = ""  # nothing to explain
        return  # done

    item["Gear Defect Score"] = max(b["Confidence"] for b in boxes)  # highest confidence among defects
    item["Gear Defect Finding"] = "Potential defect"  # flag it
    types = sorted({config.GEAR_DEFECT_TYPES.get(c.lower(), c.capitalize()) for c in item["Gear Defect Classes"]})  # map class names to friendly labels
    item["Defect Type"] = ", ".join(types)  # combine into one string
    item["Reason"] = (f"The gear model found {', '.join(item['Gear Defect Classes'])} "  # explanation: which classes
                      f"({item['Gear Defect Score']:.0%} confidence).")  # and how confident

def screen_bolt(image, item):
    try:
        crop, _ = padded_crop(image, item["Coordinates"])
        prediction, confidence = classify_bolt(crop)

        item["Bolt Prediction"] = prediction
        item["Bolt Classifier Confidence"] = round(confidence, 4)

        if prediction == "good":
            item["Anomaly Finding"] = "No anomaly signal"
            item["Defect Type"] = ""
            item["Reason"] = ""
        else:
            defect = prediction.replace("-", " ").title()
            item["Anomaly Finding"] = "Potential anomaly"
            item["Defect Type"] = defect
            item["Reason"] = (
                f"{defect} detected by Bolt classifier "
                f"(confidence {confidence:.1%})."
            )

    except Exception as error:
        item["Anomaly Finding"] = "Not assessed"
        item["Reason"] = f"Bolt classifier screening failed: {error}"


def screen_item(image, item):
    name = item["Component"].lower()

    # Run the trained rust classifier only on Nuts.
    if name == "nut":
        try:
            crop, _ = padded_crop(image, item["Coordinates"])
            rust_score = nut_discoloration_score(crop)
            item["Rust Score"] = round(rust_score, 4)
            item["Nut Discoloration Score"] = round(rust_score, 4)

        except Exception as error:
            item["Rust Score"] = None
            item["Reason"] = f"Nut rust screening unavailable: {error}"

    # Preserve existing component-specific defect inspection.
    if name == "gear":
        screen_gear(image, item)
    elif name == "bolt":
        screen_bolt(image, item)
    elif name in config.ANOMALY_MODELS:
        screen_anomaly(image, item)
    else:
        if not item.get("Reason"):
            item["Reason"] = f"{item['Component']} has no defect screening."

    # Apply the rust threshold only to Nuts.
    if name == "nut" and item.get("Rust Score") is not None:
        if item["Rust Score"] >= 0.30:
            item["Defect Type"] = "Rust"
            item["Reason"] = (
                f"Possible Rust: classifier score {item['Rust Score']:.3f} "
                "is at or above the 0.300 screening limit."
            )
            item["Anomaly Finding"] = "Potential anomaly"

    return item

def screen(image, items):  # screen every detected part
    for item in items:  # loop over parts
        screen_item(image, item)  # screen each
    return items  # return them all

def verdict(item):  # summarise a part as defect / clear / unscreened
    """'defect', 'clear' or 'unscreened' for one detected component."""
    finding = item.get("Gear Defect Finding") if item["Component"].lower() == "gear" \
        else item.get("Anomaly Finding")  # gears use the gear finding; others use the anomaly finding
    if finding in (  # any of these means a defect
        "Potential defect",
        "Potential anomaly",
        "Possible discoloration",
    ):
        return "defect"  # defective
    if finding in ("No defect detected by model", "No anomaly signal"):  # these mean passed
        return "clear"  # passed
    return "unscreened"  # anything else = could not be judged

def decide(items):  # overall decision for the whole image
    if not items:  # nothing detected
        return "REVIEW REQUIRED", "No supported component was found in the image."  # ask for human review

    defects = [f"{i['Component']}: {i['Defect Type'] or 'defect'}" for i in items if verdict(i) == "defect"]  # list of defective parts
    if defects:  # any defect at all
        return "REJECT", "Defects found - " + "; ".join(defects) + "."  # reject the image

    open_items = [i for i in items if verdict(i) == "unscreened"]  # parts that couldn't be screened
    if open_items:  # any such parts
        notes = sorted({f"{i['Component']} ({i['Reason'] or 'not screened'})" for i in open_items})  # unique, sorted reasons
        return "REVIEW REQUIRED", "Not fully screened - " + "; ".join(notes)  # human review needed

    return "ACCEPT", "Every detected component passed screening."  # everything passed


def label_box(frame, text, x, y, color):  # draw a filled label with text
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)  # measure text width/height
    top = max(0, y - h - 8)  # label top, kept inside the frame
    cv2.rectangle(frame, (x, top), (x + w + 8, top + h + 8), color, -1)  # filled background rectangle
    cv2.putText(frame, text, (x + 4, top + h + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)  # white text on top

def annotate(image, items):  # draw boxes and labels on a still image
    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)  # PIL (RGB) to OpenCV (BGR)
    for item in items:  # each part
        state = verdict(item)  # defect / clear / unscreened
        color = {"defect": RED, "clear": GREEN}.get(state, GREY)  # pick colour (grey by default)
        x1, y1, x2, y2 = item["Coordinates"]  # box corners
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)  # outline the part

        text = f"{item['Component']} {item['Confidence']:.0%}"  # label: name + confidence
        if state == "defect":  # add defect type if defective
            text += f" | {item['Defect Type'] or 'Defect'}"  # append defect name
        label_box(frame, text, x1, y1, color)  # draw label above the box

    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # back to a PIL RGB image


def calibrate_limit(component, images, confidence=0.25):  # compute an anomaly limit from known-good images
    model = anomaly_model(component)  # get the anomaly model
    if model is None:  # not installed
        raise FileNotFoundError(f"No anomaly model is installed for {component}.")  # fail clearly

    scores = []  # anomaly scores of good samples
    for image in images:  # each uploaded image
        found = [d for d in detect(image, confidence) if d["Component"].lower() == component]  # detections of this component only
        if found:  # at least one found
            best = max(found, key=lambda d: d["Confidence"])  # most confident one
            crop, _ = padded_crop(image, best["Coordinates"])  # crop it
            scores.append(score_image(crop, *model)[0])  # keep its anomaly score

    if not scores:  # nothing detected anywhere
        raise ValueError(f"No {component} was detected in the uploaded images.")  # fail clearly

    values = np.array(scores)  # scores as an array
    limit = max(values.mean() + 3 * values.std(), values.max() * 1.1) if len(values) >= 5 \
        else values.max() * 1.25  # 5+ samples: mean+3*std or max+10%; fewer: max+25%
    return {
        "limit": round(float(limit), 4), "samples": len(values),  # chosen limit and sample count
        "mean": round(float(values.mean()), 4), "max": round(float(values.max()), 4),  # summary stats
        "updated_at": datetime.now().strftime("%d %b %Y, %H:%M"),  # when it was calibrated
    }

class Track:  # remembers the recent history of one tracked part in video

    def __init__(self):  # set up empty history
        self.labels = deque(maxlen=10)  # last 10 class names (for majority vote)
        self.flags = deque(maxlen=6)  # last 6 results (True = defect)
        self.types = deque(maxlen=6)  # last 6 defect types
        self.note = ""  # reason text when not screened
        self.flagged = False  # current flagged state (with hysteresis)
        self.screened = -999  # frame number of last screening (very old = screen immediately)
        self.last_seen = 0  # frame number when last seen

    def label(self):  # stable class name
        return Counter(self.labels).most_common(1)[0][0]  # most frequent recent label

    def add(self, item):  # record a new screening result
        state = verdict(item)  # defect / clear / unscreened
        if state == "unscreened":  # couldn't be judged
            self.note = item["Reason"]  # keep the reason
            return  # don't count it
        self.note = ""  # clear old note
        self.flags.append(state == "defect")  # record True/False
        if state == "defect":  # remember type too
            self.types.append(item["Defect Type"])  # record defect type

    def state(self):  # current display state
        if self.note and not self.flags:  # never screened successfully
            return "review"  # show "Not screened"
        if len(self.flags) < 3:  # too little evidence
            return "checking"  # show "Checking..."
        share = sum(self.flags) / len(self.flags)  # fraction of recent frames flagged
        # needs a clear majority to flag, and a clear majority of normal frames to unflag
        self.flagged = share > 0.34 if self.flagged else share >= 0.6  # hysteresis: easier to stay flagged than to become flagged (prevents flicker)
        return "defect" if self.flagged else "clear"  # final state

    def defect_type(self):  # stable defect name
        return Counter(self.types).most_common(1)[0][0] if self.types else "Defect"  # most common type, or generic

class LiveInspector:  # real-time video inspection

    def __init__(self, confidence, interval=8):  # confidence threshold, frames between screenings
        self.model = YOLO(config.COMPONENT_MODEL)  # own detector instance (tracking keeps state)
        self.confidence = confidence  # detection threshold
        self.interval = interval  # screen each part every N frames
        self.frame = 0  # frame counter
        self.tracks = {}  # track_id -> Track

    def process(self, bgr):  # handle one video frame
        self.frame += 1  # count frames
        result = self.model.track(source=bgr, persist=True, tracker="bytetrack.yaml",  # detect and track with ByteTrack, keep IDs across frames
                                  conf=self.confidence, imgsz=640, verbose=False)[0]  # threshold, size, quiet, first result
        pil = None  # PIL version of frame (created only if needed)
        shown = []  # parts to draw

        for index, box in enumerate(result.boxes if result.boxes is not None else []):  # loop over detections
            coords = [int(v) for v in box.xyxy[0].tolist()]  # box corners
            item = new_item(self.model.names[int(box.cls[0])], float(box.conf[0]), coords)  # blank record
            track_id = int(box.id[0]) if box.id is not None else -(index + 1)  # tracker ID, or temporary negative ID

            track = self.tracks.setdefault(track_id, Track())  # get or create this part's history
            track.labels.append(item["Component"])  # add current label to the vote
            track.last_seen = self.frame  # update last seen
            item["Component"] = track.label()  # use the stable majority label

            if self.frame - track.screened >= self.interval:  # time to screen again?
                pil = pil or Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))  # convert frame once to PIL RGB
                screen_item(pil, item)  # run the defect screening
                track.add(item)  # store result in history
                track.screened = self.frame  # remember when
            shown.append((track_id, item, track))  # queue for drawing

        for track_id, item, track in shown:  # draw all parts
            self.draw(bgr, track_id, item, track)  # draw one

        self.tracks = {k: t for k, t in self.tracks.items() if self.frame - t.last_seen <= 60}  # forget parts unseen for 60+ frames
        return bgr  # annotated frame

    def draw(self, frame, track_id, item, track):  # draw one tracked part
        state = track.state()  # current state
        color = {"defect": RED, "clear": GREEN}.get(state, GREY)  # colour by state
        text = {  # label text by state
            "defect": f"DEFECT: {track.defect_type()}",  # defective
            "clear": "OK",  # fine
            "checking": "Checking...",  # not enough evidence yet
            "review": "Not screened",  # could not screen
        }[state]  # pick the right one

        x1, y1, x2, y2 = item["Coordinates"]  # box corners
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)  # draw the box
        label_box(frame, f"#{track_id} {item['Component']} | {text}", x1, y1, color)  # label with ID, name and status
        if state == "review" and track.note:  # explain why it wasn't screened
            cv2.putText(frame, track.note[:60], (x1, min(frame.shape[0] - 8, y2 + 18)),  # first 60 chars, under the box
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)  # font, size, colour, thickness, smooth