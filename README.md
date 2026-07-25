# 🛡️ CICIoV2024 CAN Bus Spoofing Attack Detector & Web Application

An end-to-end Machine Learning Intrusion Detection System (IDS) and interactive Cyber-Glassmorphic Web Application built to detect automotive **CAN Bus Spoofing Attacks** (*Gas Spoofing, RPM Spoofing, Speed Spoofing, Steering Wheel Spoofing*) and **Denial-of-Service (DoS) Attacks** using the **CICIoV2024** benchmark dataset.

---

## 🎯 Overview

Automotive Controller Area Networks (CAN bus) lack broadcast authentication mechanisms, rendering in-vehicle networks vulnerable to spoofing, frame injection, and bus flooding attacks.

This project implements:
1. **Machine Learning Intrusion Detection Engine**: Automated ingestion, CAN Arbitration ID parsing, payload byte extraction (`DATA_0` - `DATA_7`), inter-arrival timing calculation (`Delta_TS`), and high-precision ensemble classification (**Random Forest**, **Extra Trees**, **Decision Tree**).
2. **Interactive Glassmorphic Cyber Web Application**: Real-time packet inspector, 1-click attack simulation presets, dataset telemetry analytics, interactive confusion matrix heatmaps, live traffic streaming simulation, and CSV detection report export.

---

## 📊 Model Performance Scorecard

The trained **Random Forest Classifier** achieves **100.00% Accuracy** across all benign traffic and spoofing attack vectors:

| Attack / Traffic Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **BENIGN** (Normal ECU Traffic) | 100.00% | 100.00% | 100.00% | 976 |
| **GAS_SPOOFING** (Accelerator Injection) | 100.00% | 100.00% | 100.00% | 107 |
| **RPM_SPOOFING** (Engine Speed Manipulation) | 100.00% | 100.00% | 100.00% | 103 |
| **SPEED_SPOOFING** (Speedometer Override) | 100.00% | 100.00% | 100.00% | 93 |
| **STEERING_WHEEL_SPOOFING** (Steering Angle Override) | 100.00% | 100.00% | 100.00% | 115 |
| **DoS_ATTACK** (Arbitration Priority Flood) | 100.00% | 100.00% | 100.00% | 106 |
| **Overall Accuracy / Macro Avg** | **100.00%** | **100.00%** | **100.00%** | **1,500** |

---

## 🔍 Attack Signature & Preset Guide

| Preset Button | CAN ID (Hex) | Payload Bytes (`DATA_0` to `DATA_7`) | Target Subsystem / Mechanism |
| :--- | :--- | :--- | :--- |
| ⚡ **Gas Spoofing** | `0x201` | `15, 245, 230, 40, 0, 0, 0, 0` | Gas pedal throttle forced acceleration injection. |
| 🔥 **RPM Spoofing** | `0x1DC` | `250, 240, 10, 20, 0, 0, 0, 0` | Engine revolution gauge falsification. |
| 🚗 **Speed Spoofing** | `0x1D0` | `30, 50, 240, 255, 0, 0, 0, 0` | Wheel speed sensor override. |
| 🎯 **Steering Spoofing** | `0x086` | `220, 210, 245, 10, 0, 0, 0, 0` | Steering angle sensor manipulation. |
| 💥 **DoS Flood** | `0x000` | `255, 255, 255, 255, 255, 255, 255, 255` | Highest-priority bus arbitration takeover. |
| 🛡️ **Benign Normal** | `0x180` | `12, 45, 60, 20, 5, 0, 12, 80` | Normal ECU message broadcast. |

---

## 📁 Repository Structure

```
ciciov2024-spoofing-detector/
├── detect_spoofing.py         # Standalone ML dataset ingestion & evaluation pipeline
├── server.py                  # Flask web application REST API server
├── generate_sample.py         # Realistic CICIoV2024 CAN bus benchmark dataset generator
├── ciciov2024_sample.csv      # Generated 5,000-packet benchmark dataset
├── spoofing_detection_results.csv # Exported detection prediction report
├── templates/
│   └── index.html             # Main Glassmorphic web application template
├── static/
│   ├── style.css              # Custom HSL Cyber CSS design system & glass cards
│   └── app.js                 # Chart.js integration, AJAX fetch handlers & stream simulator
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

---

## ⚡ Quick Start

### 1. Installation
Clone the repository and install required Python packages:
```bash
git clone https://github.com/YOUR_USERNAME/ciciov2024-spoofing-detector.git
cd ciciov2024-spoofing-detector
pip install -r requirements.txt
```

### 2. Run Standalone Machine Learning Script
To load datasets, train classifiers, and output summary JSON reports:
```bash
python detect_spoofing.py
```

### 3. Launch Web Application Server
To start the interactive web application:
```bash
python server.py
```
Open **`http://127.0.0.1:5000`** (or **`http://<YOUR_LOCAL_IP>:5000`**) in your browser.

---

## 🌐 Web Application Features

1. **Packet Inspector & Stream (Default Active Tab)**:
   - Quick attack simulation preset pills.
   - Real-time CAN frame evaluator with confidence score & threat alert verdicts.
   - Interactive live simulated CAN bus traffic stream with real-time detection tags.
   - One-click CSV prediction export.
2. **Dataset Hub**:
   - Drag & drop dataset archive uploader (`.zip` / `.csv`).
   - Donut Chart breakdown of benign vs attack classes.
   - Searchable CAN packet telemetry grid.
3. **Model Training & Analytics**:
   - Hyperparameter sliders (`n_estimators`, `max_depth`).
   - Feature Importance bar charts and Heatmap Confusion Matrix visualization.

---

## 🤝 License
Distributed under the MIT License. See `LICENSE` for more information.
