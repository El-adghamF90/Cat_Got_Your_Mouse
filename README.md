# 🐱 Cat Got Your Mouse: Real-Time Hand Gesture HCI System

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-00979D?style=for-the-badge&logo=google&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![PyAutoGUI](https://img.shields.io/badge/PyAutoGUI-Automation-blue?style=for-the-badge)

An end-to-end vision-based Human-Computer Interaction (HCI) system that translates real-time hand gestures into desktop mouse movements, clicks, and scrolling actions using computer vision and machine learning classifiers.

Developed as the capstone project for the **National Telecommunication Institute (NTI) AI Program**.

---

## 📌 Key Features

- **Real-Time Landmark Extraction**: Tracks 21 3D hand keypoints dynamically using Google's **MediaPipe Hands** framework.
- **Machine Learning Classification**: Evaluates hand poses dynamically using trained **Random Forest** and **Multilayer Perceptron (MLP)** models.
- **OS Mouse Automation**: Maps predicted gestures directly to virtual cursor actions (pointer movement, left-click, right-click, scroll) via **PyAutoGUI**.
- **Low-Latency CPU Execution**: Optimized frame processing pipeline capable of real-time execution on CPU without high-end GPU reliance.

---

## 🛠️ System Architecture & Workflow

```text
┌─────────────────┐     ┌──────────────────────────────────┐     ┌─────────────────────────────┐
│   Webcam Feed   │ ──> │  OpenCV Capture & Preprocessing  │ ──> │  MediaPipe 21 Hand Keypoints│
└─────────────────┘     └──────────────────────────────────┘     └─────────────────────────────┘
                                                                                │
                                                                                ▼
┌─────────────────┐     ┌──────────────────────────────────┐     ┌─────────────────────────────┐
│  PyAutoGUI OS   │ <── │  ML Model Inference (RF / MLP)   │ <── │ Normalized Feature Vector   │
│  Virtual Mouse  │     └──────────────────────────────────┘     └─────────────────────────────┘
└─────────────────┘
```

---

## ⚙️ Tech Stack

- **Language:** Python 3.9+
- **Computer Vision:** OpenCV, MediaPipe
- **Machine Learning:** scikit-learn (Random Forest, MLP Classifier)
- **Desktop Automation:** PyAutoGUI
- **Data & Signal Processing:** NumPy, Pandas

---

## 🚀 Getting Started

### 1. Prerequisites & Environment
Clone the repository and navigate to the project directory:
```bash
git clone [https://github.com/El-adghamF90/Cat_Got_Your_Mouse.git](https://github.com/El-adghamF90/Cat_Got_Your_Mouse.git)
cd Cat_Got_Your_Mouse/tom-jerry
```

### 2. Install Dependencies
```bash
pip install opencv-python mediapipe scikit-learn pyautogui numpy pandas
```

### 3. Run the Virtual Mouse System
```bash
python mouse.py
```

---

## 👥 Team & Acknowledgments

- **Mahmoud El-Adgham** — Team Leader & ML System Integration
- **Yousef Mousa** — Teammate
- **Hagar Hany** — Teammate
- **Hager Samy** — Teammate

*Developed under the guidance of instructors at the **National Telecommunication Institute (NTI)**.*
