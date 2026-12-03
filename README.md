# 🚗 Driver Drowsiness & Distraction Detection System V2

A real-time **AI-powered Driver Monitoring System** built with **Python, OpenCV, MediaPipe, Streamlit, and computer vision**.

This project monitors a driver's eyes and detects **drowsiness, blinking, prolonged eye closure, and mobile-phone-based distraction**. When a dangerous condition is detected, the system provides a visual warning and triggers an audio alarm.

---

## 🎯 Project Overview

Driver fatigue and distraction are major causes of road accidents.

This system provides a real-time solution by continuously monitoring the driver through a webcam.

The system combines:

- 👁️ **Eye Aspect Ratio (EAR)** for eye-closure detection
- 👀 **Blink Counter** for real-time blink tracking
- 😴 **Drowsiness Detection** using prolonged eye closure
- 📱 **Mobile Phone Detection** for distraction monitoring
- 🚨 **Audio Alarm System** for dangerous situations
- 📊 **Streamlit Dashboard** for real-time monitoring
- 📈 **Session Statistics & Event Logging**

Everything is implemented in a **single Python file** for simplicity and easy deployment.

---

## ✨ Features

### 👁️ Eye Aspect Ratio (EAR)

The system calculates the Eye Aspect Ratio using facial landmarks.

```text
EAR = ((distance between vertical eye landmarks) /
       (2 × distance between horizontal eye landmarks))
```

When the EAR drops below the configured threshold, the system considers the driver's eyes to be closed.

---

### 👀 Blink Counter

The system tracks eye-state transitions to count individual blinks.

It does not simply count every frame where the eyes are closed.

Instead:

```text
Eyes Open
    ↓
EAR drops below threshold
    ↓
Eyes Closed
    ↓
EAR returns above threshold
    ↓
Blink Count +1
```

The live blink count is displayed on the Streamlit dashboard.

---

### 😴 Drowsiness Detection

The system monitors how long the driver's eyes remain continuously closed.

For example:

```text
EAR < Threshold
       ↓
Start Eye Closure Timer
       ↓
Eyes remain closed
       ↓
Duration > 1.5 seconds
       ↓
🚨 DROWSINESS DETECTED
       ↓
🔊 Audio Alarm
```

The eye-closure duration can be adjusted through the Streamlit interface.

---

### 📱 Mobile Phone / Distraction Detection

The system uses computer vision-based object detection to identify a mobile phone in the camera feed.

When a phone is detected continuously for the configured confirmation period:

```text
📱 Phone Detected
        ↓
Confirmation Timer
        ↓
Phone Still Detected
        ↓
🔴 Driver Distraction Detected
        ↓
🚨 Audio Alarm
```

This helps prevent false alarms caused by a single incorrect detection.

---

### 🚨 Audio Alarm

The alarm system can be triggered by:

- Prolonged eye closure
- Confirmed mobile phone usage
- Multiple dangerous conditions simultaneously

The system prevents the alarm from being unnecessarily started multiple times per video frame.

---

## 🖥️ Streamlit Dashboard

The application provides a real-time dashboard containing:

| Metric | Description |
|---|---|
| 👁️ EAR | Current average Eye Aspect Ratio |
| 👀 Blink Count | Total detected blinks |
| ⏱️ Eye Closure | Current eye-closure duration |
| 📱 Phone Status | Mobile phone detection status |
| 🚗 Driver Status | Current driver alertness state |
| 🚨 Alarm Status | Current alarm state |

### Example Statuses

```text
🟢 ALERT
🟡 EYES CLOSING
🔴 DROWSINESS DETECTED
🟠 PHONE DETECTED
🔴 CRITICAL WARNING
```

---

## 📊 Session Statistics

The application maintains statistics for the current monitoring session, including:

- Total blinks
- Drowsiness events
- Distraction events
- Alarm events
- Maximum eye-closure duration

An event log records important events during the session.

Example:

```text
09:42:10 — Blink detected
09:42:25 — Eyes closing
09:42:27 — Drowsiness detected
09:42:27 — Alarm activated
09:43:15 — Mobile phone detected
09:43:16 — Distraction confirmed
```

---

## 🛠️ Technologies Used

- **Python**
- **Streamlit** — Web-based interactive dashboard
- **OpenCV** — Real-time webcam and image processing
- **MediaPipe** — Facial landmark detection
- **NumPy** — Numerical calculations
- **YOLO / Ultralytics** — Mobile phone/object detection
- **Audio playback library** — Alarm generation

---

## 📁 Project Structure

The project intentionally uses a single Python file:

```text
Driver-Drowsiness-Distraction-Detection/
│
├── app.py
└── README.md
```

All detection logic, Streamlit UI, camera processing, alarm handling, and statistics are contained within `app.py`.

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/driver-drowsiness-distraction-detection.git
```

### 2. Open the project

```bash
cd driver-drowsiness-distraction-detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on macOS/Linux:

```bash
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install streamlit opencv-python mediapipe numpy ultralytics
```

Install the required audio package if your implementation uses one.

---

## ▶️ Run the Application

Start the Streamlit application with:

```bash
streamlit run app.py
```

The application will open in your browser.

Allow **camera access** when requested.

---

## 🎛️ Configuration

The Streamlit sidebar allows you to configure detection parameters.

### EAR Threshold

Controls when the system considers the eyes closed.

Example:

```text
EAR Threshold: 0.21
```

The appropriate value can vary depending on:

- Camera position
- Lighting
- Driver's face
- Camera resolution
- Facial landmark accuracy

### Eye Closure Duration

Controls how long the eyes must remain closed before drowsiness is confirmed.

Example:

```text
1.5 seconds
```

This helps distinguish normal blinking from prolonged eye closure.

### Mobile Phone Detection

Can be enabled or disabled from the sidebar.

### Audio Alarm

Can also be enabled or disabled from the dashboard.

---

## 🧠 How the System Works

```text
             WEBCAM
                │
                ▼
        ┌─────────────────┐
        │ Frame Processing │
        └────────┬────────┘
                 │
       ┌─────────┴─────────┐
       ▼                   ▼
 Facial Landmark       Object Detection
    Detection              │
       │                   ▼
       ▼              Mobile Phone
       │              Detection
       ▼                   │
 Eye Landmark              │
 Extraction                │
       │                   │
       ▼                   │
      EAR                   │
       │                   │
       ├──────────┐        │
       ▼          ▼        ▼
   Blink      Eye Closure  Phone
   Counter      Timer     Detection
       │          │         │
       │          ▼         ▼
       │      Drowsiness  Distraction
       │       Detection  Detection
       │          │         │
       └──────────┴─────────┘
                  │
                  ▼
            ALERT SYSTEM
                  │
          ┌───────┴────────┐
          ▼                ▼
     Streamlit UI      Audio Alarm
```

---

## 🔬 Detection Logic

### Drowsiness

```text
EAR < Threshold
       ↓
Eyes Closed
       ↓
Measure Duration
       ↓
Duration > Configured Limit
       ↓
Drowsiness Detected
```

### Blink

```text
EAR < Threshold
       ↓
Eyes Closed
       ↓
EAR > Threshold
       ↓
Blink Count +1
```

### Distraction

```text
Phone Detected
       ↓
Confirmation Period
       ↓
Phone Still Detected
       ↓
Distraction Confirmed
```

---

## ⚠️ False Positive Prevention

The system uses timing and state-based logic instead of triggering an alert from a single frame.

For example:

- A single low EAR value does not immediately mean drowsiness.
- A blink is counted only after the eyes reopen.
- A single phone-detection frame does not immediately trigger the distraction alarm.
- Alarm activation is controlled to prevent repeated triggering.
- Temporary face-loss does not crash the application.

---

## 📷 Camera Requirements

A standard webcam is sufficient.

Recommended:

- 720p or higher resolution
- Camera positioned approximately at driver eye level
- Reasonable lighting
- Driver's face clearly visible

For best results, avoid:

- Extremely dark environments
- Strong backlighting
- Heavy face obstruction
- Camera positioned too far away

---

## 🍎 macOS Support

The application can be used on macOS with a compatible Python environment.

If the camera does not work, check:

**System Settings → Privacy & Security → Camera**

and make sure the application being used to run Streamlit has camera permission.

---

## 🐛 Troubleshooting

### Camera Not Opening

Check:

```text
✓ Camera is connected
✓ No other application is using the camera
✓ Camera permissions are enabled
✓ OpenCV can access the camera
```

### Face Not Detected

Try:

- Increasing lighting
- Moving closer to the camera
- Keeping the face within the camera frame
- Avoiding extreme head angles

### Too Many False Drowsiness Alerts

Try adjusting:

```text
EAR Threshold
Eye Closure Duration
```

### Phone Detection Not Working

Make sure the required object-detection model is installed and available to the application.

Also ensure the phone is visible and sufficiently large in the camera frame.

---

## 🚀 Future Improvements

Possible future enhancements include:

- 🧠 Head-pose estimation
- 👀 Gaze-direction detection
- 🥱 Yawning detection
- 📱 Improved phone-use detection
- 🚘 Driver posture monitoring
- 🎙️ Voice alerts
- 📹 Incident recording
- 📊 Historical analytics
- 🌐 Remote monitoring dashboard
- 🚗 Vehicle/CAN integration
- 🤖 More advanced AI-based driver behavior analysis

---

## 🔐 Privacy

The system is designed to perform processing locally on the user's computer.

The project does not require:

- Cloud APIs
- API keys
- External driver-monitoring services

Camera data should be handled responsibly and only with the appropriate user's consent.

---

## ⚠️ Disclaimer

This project is intended for **educational, research, and demonstration purposes**.

It should not be considered a certified automotive safety system or relied upon as the sole mechanism for preventing accidents.

Real-world deployment would require extensive testing, validation, hardware integration, safety certification, and compliance with applicable regulations.

---

## 👨‍💻 Author

**Kawaljot Singh**

BCA Student | Python | Data Science | Machine Learning | Computer Vision | AI

---

## ⭐ If You Like This Project

If you find this project useful:

- ⭐ Star the repository
- 🍴 Fork the repository
- 🐛 Report issues
- 💡 Suggest improvements
- 🔧 Contribute to the project

---

## 📌 Project Highlights

```text
🚗 Real-Time Driver Monitoring
👁️ EAR-Based Eye Detection
👀 Blink Counter
😴 Drowsiness Detection
📱 Mobile Phone Detection
🚨 Audio Warning System
📊 Streamlit Dashboard
🐍 Python
💻 Computer Vision
🤖 AI-Based Monitoring
```
