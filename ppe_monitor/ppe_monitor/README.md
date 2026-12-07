# 🦺 PPE Monitor — Smart Construction Site Safety Monitoring System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-lightgrey?logo=flask)](https://flask.palletsprojects.com)
[![Bootstrap](https://img.shields.io/badge/Bootstrap-5.3-purple?logo=bootstrap)](https://getbootstrap.com)
[![YOLOv11](https://img.shields.io/badge/YOLOv11-Ready-orange)](https://ultralytics.com)

> **Final Year Project** — A production-ready PPE Compliance Analysis and Safety Report Generation module for construction site safety monitoring, designed to integrate seamlessly with a YOLOv11 detection pipeline.

---

## 📌 Project Overview

The **PPE Monitor** module analyses construction site images to determine whether workers are wearing the required Personal Protective Equipment (PPE). It provides:

- 🔍 **AI-powered detection** (YOLOv11 placeholder, easily swappable)
- 📊 **Live compliance dashboard** with Chart.js visualisations
- 🧮 **Safety score algorithm** with deduction-based risk rating
- 📄 **Printable HTML/PDF safety reports**
- 🏗️ **Clean modular architecture** (ready for production integration)

---

## 🗂️ Folder Structure

```
ppe_monitor/
│
├── app.py                   ← Flask application entry point
├── requirements.txt         ← Python dependencies
├── README.md                ← This file
│
├── uploads/                 ← Uploaded site images (auto-created)
├── reports/                 ← Generated HTML reports (auto-created)
│
├── static/
│   ├── css/
│   │   └── main.css         ← Industrial dark theme stylesheet
│   ├── js/
│   │   ├── main.js          ← Shared utilities (loading, toast)
│   │   ├── upload.js        ← Drag-and-drop upload handler
│   │   └── charts.js        ← Chart.js bar & doughnut charts
│   └── images/              ← Static image assets
│
├── templates/
│   ├── layout.html          ← Base layout (navbar, footer, CDN links)
│   ├── index.html           ← Home / upload page
│   ├── dashboard.html       ← Analysis results dashboard
│   └── report.html          ← Printable safety report view
│
└── utils/
    ├── __init__.py
    ├── detector.py          ← PPE detection (placeholder / YOLOv11)
    ├── compliance.py        ← Compliance rate & violation analyser
    ├── report_generator.py  ← Self-contained HTML report builder
    └── score.py             ← Safety score calculator
```

---

## ⚙️ Installation

### Prerequisites

- Python 3.10 or higher
- pip

### Steps

```bash
# 1. Clone or extract the project
cd ppe_monitor

# 2. (Recommended) Create a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## ▶️ Running the Application

```bash
python app.py
```

Then open your browser at **http://localhost:5000**

The app runs in debug mode by default. To disable:

```bash
set FLASK_DEBUG=false   # Windows
export FLASK_DEBUG=false # Linux/macOS
python app.py
```

---

## 📦 Requirements

| Package          | Version   | Purpose                              |
|------------------|-----------|--------------------------------------|
| Flask            | 3.0.3     | Web framework                        |
| Werkzeug         | 3.0.3     | WSGI utilities, file upload handling |
| Jinja2           | 3.1.4     | HTML templating engine               |
| opencv-python    | 4.10.0.84 | Image processing (future YOLO integration) |
| Pillow           | 10.4.0    | Image loading & metadata             |

Frontend dependencies loaded via CDN (no installation required):
- Bootstrap 5.3
- Bootstrap Icons 1.11
- Chart.js 4.4
- Google Fonts — Inter

---

## 🧪 PPE Detection — Placeholder Mode

In the current release, `utils/detector.py` uses a **`DummyBackend`** that returns randomised but deterministic PPE detection results based on the uploaded image filename. This allows the full pipeline (compliance analysis → score → report) to be demonstrated without a trained model.

### Detected Items

| PPE Item    | Score Penalty if Missing |
|-------------|--------------------------|
| Helmet      | −15 points               |
| Safety Vest | −15 points               |
| Gloves      | −10 points               |
| Goggles     | −10 points               |

### Risk Levels

| Score Range | Status        |
|-------------|---------------|
| 90 – 100    | ✅ Excellent  |
| 75 – 89     | 🟢 Good       |
| 50 – 74     | 🟡 Moderate Risk |
| 0 – 49      | 🔴 Critical   |

---

## 🚀 Future Integration with YOLOv11

The detector is built with a **Dependency Injection** pattern so integrating real YOLOv11 inference requires **zero changes** to `app.py`, `compliance.py`, `score.py`, or the templates.

### Step 1 — Install Ultralytics

```bash
pip install ultralytics
```

### Step 2 — Create a YOLOv11 Backend

Create a new file `utils/yolo_backend.py`:

```python
from ultralytics import YOLO
from typing import List, Dict, Any

class YOLOv11Backend:
    def __init__(self, model_path: str = "best.pt"):
        self.model = YOLO(model_path)

    def predict(self, image_path: str) -> List[Dict[str, Any]]:
        results = self.model(image_path)
        detections = []
        for i, result in enumerate(results[0].boxes):
            cls_name = self.model.names[int(result.cls)]
            # Parse your class names and map to PPE booleans
            # e.g. {"id": i+1, "helmet": ..., "vest": ..., "gloves": ..., "goggles": ...}
        return detections
```

### Step 3 — Plug In to app.py

Change **one line** in `app.py` inside `create_app()`:

```python
# Before (placeholder):
app.detector = PPEDetector()

# After (YOLOv11):
from utils.yolo_backend import YOLOv11Backend
app.detector = PPEDetector(backend=YOLOv11Backend("path/to/best.pt"))
```

That's it — the rest of the pipeline adapts automatically. ✅

---

## 🌐 API Endpoint

The app also exposes a JSON API for external integrations:

```
GET /api/analysis/<analysis_id>
```

Returns full analysis payload (compliance rates, score, violations, recommendations) as JSON — no HTML.

---

## 📄 Report Generation

Every analysis produces a self-contained HTML report saved under `reports/`. The report includes:

- Project name, date & time
- Safety score with conic-gradient visual
- Per-item compliance progress bars
- Full worker compliance table (✓ / ✗ per PPE item)
- Recommendations list
- Print-to-PDF via browser (`Ctrl+P`)

---

## 👩‍💻 Authors

| Name       | Role                      |
|------------|---------------------------|
| Praneetha  | Final Year Project — AI & Full Stack |

---

## 🤝 Share This Project (With Trained Models + UI)

Use this checklist when sharing with others so they can run the app without retraining.

### 1) Share a runtime zip (easiest for classmates/faculty)

This repo includes `build_runtime_share.ps1`, which creates a clean zip package while excluding local secrets and raw training datasets.

```powershell
cd ppe_monitor
.\build_runtime_share.ps1
```

The script generates a file like:

```text
../ppe_monitor_runtime_YYYYMMDD_HHMMSS.zip
```

What stays included:
- Flask app code and UI templates/static files
- Trained model files (`.pt`, `.pth`, `.onnx`, etc.)
- Detection/report utilities and run artifacts

What is excluded for safety/size:
- Private key files (`*.pem`, `*.key`)
- Local AWS helper id files (`.aws_*`)
- Virtual environments and cache files
- Raw dataset folders (`train/CHVG-Dataset`, `train/data`)

### 2) Receiver setup steps

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

### 3) If sharing through GitHub (recommended for collaboration)

Model files are tracked via Git LFS using `.gitattributes`.

```powershell
git lfs install
git add .
git commit -m "Prepare share-ready project"
git push
```

---

## 📝 License

This project is developed as part of a Final Year academic project.
All rights reserved © 2025.
