# MachinEye 
### AI-Powered Machine-Part Inspection System
MachinEye is a computer vision-based industrial inspection system that I developed to make mechanical component inspection smarter and more efficient.

It identifies **Bearings, Bolts, Gears and Nuts**, then screens them for defects such as rust, scratches, surface abnormalities and breakage. Instead of relying on a single AI model, I combined object detection, deep-learning-based anomaly detection and specialized defect classification into one application.

The goal is simple: help identify potentially defective machine parts earlier and make quality inspection more consistent.

## Key Features

- **Component Detection:** Identifies Bearings, Bolts, Gears and Nuts using YOLO.
- **Anomaly Detection:** Uses ResNet18 feature extraction and a memory-bank-based approach to identify unusual surface patterns.
- **Gear Defect Detection:** A dedicated YOLO model identifies scratches, breakage and missing material.
- **Nut Rust Detection:** A separate ResNet18 classifier screens nuts for potential rust and discoloration.
- **Automated Inspection:** Generates ACCEPT or REJECT decisions based on inspection findings.
- **Live Inspection:** Supports image uploads and camera-based scanning.
- **Inspection History & Analytics:** Tracks inspection results and provides quality insights.
- **Automated Reports:** Generates downloadable CSV and PDF reports.

##  How It Works

1. An image is uploaded or captured through the camera.
2. YOLO detects and identifies the mechanical components.
3. Component-specific models screen the detected parts for defects and anomalies.
4. The inspection logic evaluates the findings and generates a quality decision.
5. Results, annotated images and inspection records are made available through the dashboard.

##  Tech Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Object Detection | YOLO, Ultralytics |
| Deep Learning | PyTorch, Torchvision |
| CNN Architecture | ResNet18 |
| Computer Vision | OpenCV |
| Anomaly Detection | Feature Extraction, Memory Bank |
| Application | Streamlit |
| Data Processing | NumPy, Pandas |
| Visualization | Altair |
| Reporting | ReportLab, CSV |

##  Project Structure

```text
MachinEye/
├── app.py
├── config.py
├── common.py
├── inspection.py
├── anomaly_detector.py
├── ui.py
├── views/
├── models/
├── training/
├── assets/
├── data/
├── captured_images/
├── requirements.txt
├── .gitignore
└── README.md
```

##  Getting Started

**1. Clone the repository**
```bash
git clone https://github.com/baviskarmugdha210-hub/MachinEye.git
cd MachinEye
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv
venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
streamlit run app.py
```

##  What I Worked On

- Training and integrating custom YOLO models for mechanical component detection.
- Developing ResNet18-based feature extraction for anomaly screening.
- Experimenting with component-specific anomaly detection and threshold calibration.
- Building a separate classification pipeline for nut rust detection.
- Combining multiple model outputs into a practical inspection decision system.
- Developing a complete Streamlit application with inspection history, analytics and automated reporting.
