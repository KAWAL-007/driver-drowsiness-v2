"""
Driver Drowsiness & Distraction Detection System
------------------------------------------------
Single-file Streamlit application.

Run with:  streamlit run app.py

Features: EAR-based drowsiness, blink counting (state machine),
YOLO mobile-phone distraction detection, state-controlled audio alarm,
live dashboard, session statistics and event log. Everything runs locally.
"""

# =============================================================================
# IMPORTS
# =============================================================================
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

try:
    import mediapipe as mp
    MEDIAPIPE_IMPORT_ERROR = None
except Exception as exc:  # noqa: BLE001
    mp = None
    MEDIAPIPE_IMPORT_ERROR = str(exc)

# =============================================================================
# CONFIGURATION
# =============================================================================
APP_DIR = Path(__file__).resolve().parent
YOLO_WEIGHTS = APP_DIR / "yolov8n.pt"          # auto-downloaded by ultralytics if absent
FACE_MODEL_PATH = APP_DIR / "face_landmarker.task"  # only used by the MediaPipe Tasks fallback
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
ALARM_WAV_PATH = Path(tempfile.gettempdir()) / "driver_monitor_alarm.wav"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
UI_REFRESH_SECONDS = 0.25      # metric cards refresh rate (video refreshes every frame)
FACE_LOST_GRACE = 0.5          # seconds a face may vanish before timers are reset
PHONE_LOSS_GRACE = 0.4         # seconds a phone may vanish before the timer resets
PHONE_INFERENCE_INTERVAL = 0.15  # run YOLO at most every N seconds
MAX_EVENTS = 60                # event-log memory limit

# MediaPipe Face Mesh landmark indices ordered as p1..p6 for the EAR formula
# p1/p4 = horizontal corners, p2/p3 = upper lid, p6/p5 = lower lid
LEFT_EYE_IDX = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33, 160, 158, 133, 153, 144]

# BGR colours for OpenCV drawing
GREEN, YELLOW, ORANGE, RED, WHITE, BLACK = (
    (0, 200, 0), (0, 220, 255), (0, 140, 255), (0, 0, 230), (255, 255, 255), (0, 0, 0)
)


@dataclass
class Settings:
    ear_threshold: float = 0.21
    closure_duration: float = 1.5
    min_blink_frames: int = 2
    max_blink_duration: float = 0.6
    phone_enabled: bool = True
    phone_confidence: float = 0.35
    phone_confirm: float = 0.8
    alarm_enabled: bool = True
    camera_index: int = 0


@dataclass
class DriverState:
    """All per-session detection state. Lives in st.session_state."""
    # EAR / eyes
    ear: Optional[float] = None
    face_found: bool = False
    face_lost_since: Optional[float] = None
    eye_state: str = "open"            # "open" | "closed"
    low_frames: int = 0
    closed_start: Optional[float] = None
    closure_dur: float = 0.0
    closing_logged: bool = False
    # Counters
    blink_count: int = 0
    drowsy_events: int = 0
    phone_events: int = 0
    distraction_events: int = 0
    alarm_events: int = 0
    max_closure: float = 0.0
    # Drowsiness
    drowsy_active: bool = False
    eyes_closing: bool = False
    # Phone
    phone_boxes: List[Tuple[int, int, int, int, float]] = field(default_factory=list)
    phone_present: bool = False
    phone_last_seen: float = 0.0
    phone_first_seen: Optional[float] = None
    phone_confirmed: bool = False
    last_infer: float = 0.0
    # Alarm
    alarm_active: bool = False
    alarm_reasons: List[str] = field(default_factory=list)
    # Misc
    status_text: str = "🟢 ALERT"
    status_level: str = "ok"
    fps: float = 0.0
    last_frame_time: float = 0.0
    events: Deque[str] = field(default_factory=lambda: deque(maxlen=MAX_EVENTS))


def log_event(state: DriverState, message: str) -> None:
    state.events.append(f"{datetime.now().strftime('%H:%M:%S')} — {message}")


# =============================================================================
# MEDIA PIPE INITIALIZATION
# =============================================================================
class LegacyFaceMeshEngine:
    """MediaPipe Face Mesh (mp.solutions) – works on most mediapipe 0.10.x builds."""

    def __init__(self) -> None:
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def landmarks(self, rgb: np.ndarray) -> Optional[np.ndarray]:
        result = self.mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None
        lm = result.multi_face_landmarks[0].landmark
        return np.array([(p.x, p.y) for p in lm], dtype=np.float32)


class TasksFaceLandmarkerEngine:
    """MediaPipe Tasks FaceLandmarker – used if mp.solutions is unavailable."""

    def __init__(self, model_path: Path) -> None:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def landmarks(self, rgb: np.ndarray) -> Optional[np.ndarray]:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self.landmarker.detect(image)
        if not result.face_landmarks:
            return None
        return np.array([(p.x, p.y) for p in result.face_landmarks[0]], dtype=np.float32)


@st.cache_resource(show_spinner="Loading face landmark model...")
def load_landmark_engine():
    """Returns (engine, backend_name, error_message). Loaded once."""
    if mp is None:
        return None, "", f"MediaPipe could not be imported: {MEDIAPIPE_IMPORT_ERROR}"
    # Preferred: legacy Face Mesh (no model download needed)
    try:
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            return LegacyFaceMeshEngine(), "MediaPipe Face Mesh", None
    except Exception:  # noqa: BLE001
        pass
    # Fallback: Tasks FaceLandmarker (needs face_landmarker.task)
    try:
        if not FACE_MODEL_PATH.exists():
            urllib.request.urlretrieve(FACE_MODEL_URL, str(FACE_MODEL_PATH))
        return TasksFaceLandmarkerEngine(FACE_MODEL_PATH), "MediaPipe FaceLandmarker", None
    except Exception as exc:  # noqa: BLE001
        return None, "", (
            f"Could not initialise a face landmark model ({exc}). If you are offline, "
            f"download {FACE_MODEL_URL} and place it next to app.py as 'face_landmarker.task'."
        )


# =============================================================================
# EAR CALCULATION
# =============================================================================
def calculate_ear(eye: np.ndarray) -> float:
    """EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||) for 6 (x, y) points."""
    p1, p2, p3, p4, p5, p6 = eye
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal < 1e-6:
        return 0.0
    return float(vertical / (2.0 * horizontal))


# =============================================================================
# BLINK DETECTION  (state machine: eyes_open -> eyes_closed -> eyes_open)
# =============================================================================
def detect_blink(state: DriverState, ear: Optional[float], settings: Settings, now: float) -> None:
    """Updates eye state machine, closure duration and blink counter."""
    # ---- face missing: keep state briefly, then reset WITHOUT counting a blink
    if ear is None:
        if state.face_lost_since is None:
            state.face_lost_since = now
        if now - state.face_lost_since > FACE_LOST_GRACE:
            state.eye_state = "open"
            state.low_frames = 0
            state.closed_start = None
            state.closure_dur = 0.0
            state.closing_logged = False
        return
    state.face_lost_since = None

    if ear < settings.ear_threshold:
        # eyes below threshold this frame
        if state.closed_start is None:
            state.closed_start = now
        state.low_frames += 1
        state.closure_dur = now - state.closed_start
        # require a few consecutive low frames to leave "open" (noise rejection)
        if state.eye_state == "open" and state.low_frames >= settings.min_blink_frames:
            state.eye_state = "closed"
        if state.eye_state == "closed":
            state.max_closure = max(state.max_closure, state.closure_dur)
    else:
        # eyes open again: count a blink only for a brief, confirmed closure
        if state.eye_state == "closed" and state.closed_start is not None:
            duration = now - state.closed_start
            state.max_closure = max(state.max_closure, duration)
            if duration <= settings.max_blink_duration:
                state.blink_count += 1
                log_event(state, "Blink detected")
        state.eye_state = "open"
        state.low_frames = 0
        state.closed_start = None
        state.closure_dur = 0.0
        state.closing_logged = False


# =============================================================================
# DROWSINESS DETECTION
# =============================================================================
def detect_drowsiness(state: DriverState, settings: Settings) -> None:
    """Drowsiness = eyes continuously closed for >= closure_duration seconds."""
    closed = state.eye_state == "closed"
    long_closure = closed and state.closure_dur >= settings.closure_duration

    state.eyes_closing = closed and not long_closure and state.closure_dur >= 0.4
    if state.eyes_closing and not state.closing_logged:
        log_event(state, "Eyes closing")
        state.closing_logged = True

    if long_closure and not state.drowsy_active:
        state.drowsy_events += 1
        log_event(state, "Drowsiness detected")
    elif not long_closure and state.drowsy_active:
        log_event(state, "Eyes reopened — drowsiness cleared")
    state.drowsy_active = long_closure


# =============================================================================
# PHONE DETECTION  (local YOLO, COCO class "cell phone")
# =============================================================================
@st.cache_resource(show_spinner="Loading YOLO phone-detection model...")
def load_yolo_model():
    """Returns (model, phone_class_ids, error_message). Loaded once."""
    try:
        from ultralytics import YOLO
    except Exception as exc:  # noqa: BLE001
        return None, [], (
            f"The 'ultralytics' package is not installed ({exc}). "
            "Run: pip install ultralytics"
        )
    try:
        weights = str(YOLO_WEIGHTS) if YOLO_WEIGHTS.exists() else "yolov8n.pt"
        model = YOLO(weights)  # downloads yolov8n.pt (~6 MB) on first run if missing
        names = model.names
        ids = [int(i) for i, n in names.items() if str(n).lower() in ("cell phone", "mobile phone", "phone")]
        if not ids:
            return None, [], "Loaded model has no 'cell phone' class. Use a COCO-trained YOLO model."
        return model, ids, None
    except Exception as exc:  # noqa: BLE001
        return None, [], (
            f"Could not load YOLO weights ({exc}). If you are offline, download "
            f"yolov8n.pt from https://github.com/ultralytics/assets/releases and put it next to app.py."
        )


def detect_phone(frame_bgr: np.ndarray, yolo, phone_ids: List[int],
                 state: DriverState, settings: Settings, now: float) -> None:
    """Runs YOLO periodically and maintains the phone-confirmation timer."""
    if not settings.phone_enabled or yolo is None:
        state.phone_boxes = []
        state.phone_present = False
        state.phone_first_seen = None
        state.phone_confirmed = False
        return

    if now - state.last_infer >= PHONE_INFERENCE_INTERVAL:
        state.last_infer = now
        try:
            results = yolo.predict(frame_bgr, imgsz=416, conf=settings.phone_confidence,
                                   classes=phone_ids, verbose=False)
            boxes = []
            for r in results:
                for b in r.boxes:
                    x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                    boxes.append((x1, y1, x2, y2, float(b.conf[0])))
            state.phone_boxes = boxes
            if boxes:
                state.phone_last_seen = now
        except Exception as exc:  # noqa: BLE001
            state.phone_boxes = []
            log_event(state, f"Phone model error: {exc}")

    present = bool(state.phone_boxes) or (now - state.phone_last_seen) <= PHONE_LOSS_GRACE
    if present and not state.phone_present:
        state.phone_events += 1
        log_event(state, "Mobile phone detected")
    state.phone_present = present

    if present:
        if state.phone_first_seen is None:
            state.phone_first_seen = now
        confirmed = (now - state.phone_first_seen) >= settings.phone_confirm
        if confirmed and not state.phone_confirmed:
            state.distraction_events += 1
            log_event(state, "Distraction confirmed")
        state.phone_confirmed = confirmed
    else:
        state.phone_first_seen = None
        state.phone_confirmed = False


# =============================================================================
# ALARM SYSTEM
# =============================================================================
def _ensure_alarm_wav(path: Path) -> None:
    """Generates a ~1 second siren-like WAV once (no external assets needed)."""
    if path.exists():
        return
    rate = 22050
    segments = []
    for freq in (880, 1320, 880, 1320):
        t = np.linspace(0, 0.25, int(rate * 0.25), endpoint=False)
        tone = np.sin(2 * np.pi * freq * t) * 0.85
        fade = np.minimum(1.0, np.minimum(t, 0.25 - t) / 0.01)  # avoid clicks
        segments.append(tone * fade)
    audio = (np.concatenate(segments) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(audio.tobytes())


class AlarmController:
    """One background thread, one process at a time, controlled by a flag."""

    def __init__(self) -> None:
        _ensure_alarm_wav(ALARM_WAV_PATH)
        self._active = threading.Event()
        self._cmd = self._find_player()
        self.available = sys.platform.startswith("win") or self._cmd is not None
        self.backend = (
            "winsound" if sys.platform.startswith("win") else (self._cmd[0] if self._cmd else "none")
        )
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @staticmethod
    def _find_player() -> Optional[List[str]]:
        wav = str(ALARM_WAV_PATH)
        if sys.platform == "darwin":
            return ["afplay", wav] if shutil.which("afplay") else None
        if sys.platform.startswith("win"):
            return None
        for exe, args in (("paplay", []), ("aplay", ["-q"]),
                          ("ffplay", ["-nodisp", "-autoexit", "-loglevel", "quiet"])):
            if shutil.which(exe):
                return [exe, *args, wav]
        return None

    def set_active(self, active: bool) -> None:
        if active:
            self._active.set()
        else:
            self._active.clear()

    def _run(self) -> None:
        while True:
            if not self._active.is_set():
                time.sleep(0.05)
                continue
            try:
                self._play_once()
            except Exception:  # noqa: BLE001
                time.sleep(1.0)

    def _play_once(self) -> None:
        if sys.platform.startswith("win"):
            import winsound
            winsound.PlaySound(str(ALARM_WAV_PATH), winsound.SND_FILENAME | winsound.SND_ASYNC)
            end = time.time() + 1.0
            while time.time() < end and self._active.is_set():
                time.sleep(0.03)
            if not self._active.is_set():
                winsound.PlaySound(None, winsound.SND_PURGE)
            return
        if self._cmd is None:
            time.sleep(1.0)
            return
        proc = subprocess.Popen(self._cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        while proc.poll() is None:
            if not self._active.is_set():
                proc.terminate()
                break
            time.sleep(0.03)


@st.cache_resource
def get_alarm() -> AlarmController:
    return AlarmController()


def trigger_alarm(state: DriverState, alarm: AlarmController, settings: Settings) -> None:
    """State-controlled alarm: set the flag, never spawn audio per frame."""
    reasons = []
    if state.drowsy_active:
        reasons.append("Prolonged Eye Closure")
    if state.phone_confirmed:
        reasons.append("Mobile Phone Detected")

    should_alarm = bool(reasons)
    if should_alarm and not state.alarm_active:
        state.alarm_events += 1
        log_event(state, "Alarm activated: " + " + ".join(reasons))
    elif not should_alarm and state.alarm_active:
        log_event(state, "Alarm cleared")

    state.alarm_active = should_alarm
    state.alarm_reasons = reasons
    alarm.set_active(should_alarm and settings.alarm_enabled)


# =============================================================================
# STATUS / STATISTICS
# =============================================================================
def update_statistics(state: DriverState) -> None:
    """Derives the single dashboard status (priority: critical > ... > alert)."""
    if state.drowsy_active and state.phone_confirmed:
        state.status_text, state.status_level = "🚨 CRITICAL DRIVER WARNING", "critical"
    elif state.drowsy_active:
        state.status_text, state.status_level = "🔴 DROWSINESS DETECTED", "danger"
    elif state.phone_confirmed:
        state.status_text, state.status_level = "🔴 DRIVER DISTRACTION DETECTED", "danger"
    elif not state.face_found and state.face_lost_since is not None \
            and time.time() - state.face_lost_since > FACE_LOST_GRACE:
        state.status_text, state.status_level = "⚠️ FACE NOT DETECTED", "noface"
    elif state.eyes_closing:
        state.status_text, state.status_level = "🟡 EYES CLOSING", "warn"
    elif state.phone_present:
        state.status_text, state.status_level = "🟠 PHONE DETECTED", "orange"
    else:
        state.status_text, state.status_level = "🟢 ALERT", "ok"


# =============================================================================
# CAMERA PROCESSING
# =============================================================================
def open_camera(index: int) -> Optional[cv2.VideoCapture]:
    """Opens the webcam with a platform-appropriate backend; None on failure."""
    if sys.platform == "darwin":
        backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
    elif sys.platform.startswith("win"):
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(15):  # warm-up: first frames are often empty on macOS
                ok, _frame = cap.read()
                if ok:
                    return cap
                time.sleep(0.05)
        cap.release()
    return None


def _put_text(img, text, org, color=WHITE, scale=0.6, thickness=2):
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = org
    cv2.rectangle(img, (x - 4, y - h - 4), (x + w + 4, y + base + 2), BLACK, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_overlay(frame: np.ndarray, state: DriverState, eye_pts: Optional[List[np.ndarray]]) -> np.ndarray:
    """Draws landmarks, phone boxes and a text HUD on the frame (ASCII text only)."""
    level_colors = {"ok": GREEN, "warn": YELLOW, "orange": ORANGE,
                    "danger": RED, "critical": RED, "noface": YELLOW}
    color = level_colors.get(state.status_level, GREEN)

    # Eye landmarks / polygons
    if eye_pts:
        eye_color = RED if state.eye_state == "closed" else GREEN
        for pts in eye_pts:
            poly = pts.astype(np.int32)
            cv2.polylines(frame, [poly], True, eye_color, 1, cv2.LINE_AA)
            for p in poly:
                cv2.circle(frame, tuple(int(v) for v in p), 2, eye_color, -1)

    # Phone bounding boxes
    for x1, y1, x2, y2, conf in state.phone_boxes:
        box_color = RED if state.phone_confirmed else ORANGE
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)
        _put_text(frame, f"MOBILE PHONE DETECTED {conf:.0%}", (x1, max(20, y1 - 8)), box_color, 0.55)

    # HUD
    ear_txt = f"{state.ear:.2f}" if state.ear is not None else "--"
    status_plain = {"ok": "ALERT", "warn": "EYES CLOSING", "orange": "PHONE DETECTED",
                    "danger": "WARNING", "critical": "CRITICAL WARNING",
                    "noface": "FACE NOT DETECTED"}[state.status_level]
    if state.drowsy_active and not state.phone_confirmed:
        status_plain = "DROWSINESS DETECTED"
    elif state.phone_confirmed and not state.drowsy_active:
        status_plain = "DISTRACTION DETECTED"
    _put_text(frame, f"EAR: {ear_txt}", (10, 25))
    _put_text(frame, f"Blink Count: {state.blink_count}", (10, 55))
    _put_text(frame, f"Status: {status_plain}", (10, 85), color)
    _put_text(frame, f"Phone: {'DETECTED' if state.phone_present else 'Not Detected'}", (10, 115),
              ORANGE if state.phone_present else WHITE)
    _put_text(frame, f"FPS: {state.fps:.0f}", (10, frame.shape[0] - 12), WHITE, 0.5, 1)

    if state.alarm_active:
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), RED, 8)
        label = "CRITICAL WARNING" if state.status_level == "critical" else "ALARM"
        _put_text(frame, label, (frame.shape[1] // 2 - 90, 40), RED, 0.9, 2)
    return frame


def process_frame(frame_bgr: np.ndarray, engine, yolo, phone_ids: List[int],
                  state: DriverState, settings: Settings, alarm: AlarmController) -> np.ndarray:
    """Full per-frame pipeline: landmarks -> EAR -> blink -> drowsiness -> phone -> alarm."""
    now = time.time()
    if state.last_frame_time:
        dt = max(now - state.last_frame_time, 1e-3)
        state.fps = 0.9 * state.fps + 0.1 * (1.0 / dt) if state.fps else 1.0 / dt
    state.last_frame_time = now

    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    landmarks = engine.landmarks(rgb)

    eye_pts = None
    if landmarks is not None:
        px = landmarks[:, :2] * np.array([w, h], dtype=np.float32)
        left = px[LEFT_EYE_IDX]
        right = px[RIGHT_EYE_IDX]
        state.ear = (calculate_ear(left) + calculate_ear(right)) / 2.0
        state.face_found = True
        eye_pts = [left, right]
        detect_blink(state, state.ear, settings, now)
    else:
        state.face_found = False
        detect_blink(state, None, settings, now)
        if state.face_lost_since is not None and now - state.face_lost_since > FACE_LOST_GRACE:
            state.ear = None

    detect_drowsiness(state, settings)
    detect_phone(frame_bgr, yolo, phone_ids, state, settings, now)
    trigger_alarm(state, alarm, settings)
    update_statistics(state)
    return draw_overlay(frame_bgr, state, eye_pts)


# =============================================================================
# STREAMLIT UI
# =============================================================================
STATUS_COLORS = {
    "ok": ("#16a34a", "#052e16"), "warn": ("#eab308", "#422006"),
    "orange": ("#f97316", "#431407"), "danger": ("#dc2626", "#450a0a"),
    "critical": ("#ff0033", "#450a0a"), "noface": ("#eab308", "#422006"),
}


def render_panels(ph: dict, state: DriverState, settings: Settings, running: bool) -> None:
    """Renders metric cards, status banner, statistics and event log."""
    # ---- metric cards
    with ph["metrics"].container():
        c = st.columns(6)
        c[0].metric("EAR", f"{state.ear:.2f}" if state.ear is not None else "--")
        c[1].metric("👁️ BLINKS", state.blink_count)
        c[2].metric("EYE CLOSURE", f"{state.closure_dur:.1f} sec")
        c[3].metric("📱 PHONE", "Detected" if state.phone_present else "Not Detected")
        c[4].metric("STATUS", state.status_text.split(" ", 1)[-1].title() if running else "Idle")
        if state.alarm_active and settings.alarm_enabled:
            alarm_txt = "🔊 ACTIVE"
        elif state.alarm_active:
            alarm_txt = "🔇 Muted"
        else:
            alarm_txt = "Off"
        c[5].metric("ALARM", alarm_txt)

    # ---- status banner + reasons
    border, bg = STATUS_COLORS[state.status_level]
    text = state.status_text if running else "⏸️ DETECTION STOPPED"
    if not running:
        border, bg = "#64748b", "#1e293b"
    with ph["banner"].container():
        st.markdown(
            f"<div style='border:3px solid {border};background:{bg};border-radius:12px;"
            f"padding:14px;text-align:center;font-size:1.25rem;font-weight:700;color:#fff'>"
            f"Driver Status: {text}</div>",
            unsafe_allow_html=True,
        )
        if state.alarm_reasons:
            st.markdown("**Reason:**\n" + "\n".join(f"- {r}" for r in state.alarm_reasons))
        st.caption(f"📱 Phone Status: {'DETECTED' if state.phone_present else 'NOT DETECTED'}"
                   f"  |  👁️ Blink Count: {state.blink_count}")

    # ---- session statistics
    with ph["stats"].container():
        st.subheader("Session Statistics")
        st.markdown(
            f"- **Blinks:** {state.blink_count}\n"
            f"- **Drowsiness Events:** {state.drowsy_events}\n"
            f"- **Phone Detection Events:** {state.phone_events}\n"
            f"- **Distraction Events:** {state.distraction_events}\n"
            f"- **Alarm Events:** {state.alarm_events}\n"
            f"- **Max Eye Closure:** {state.max_closure:.1f} sec"
        )

    # ---- event log
    with ph["log"].container():
        st.subheader("Event Log")
        lines = list(state.events)[-12:][::-1]
        st.code("\n".join(lines) if lines else "No events yet.", language=None)


def build_sidebar() -> Tuple[Settings, bool, bool]:
    st.sidebar.title("⚙️ Detection Settings")
    s = Settings()
    s.ear_threshold = st.sidebar.slider("EAR Threshold", 0.10, 0.40, 0.21, 0.01,
                                        help="Eyes are 'closed' when EAR drops below this value.")
    s.closure_duration = st.sidebar.slider("Eye Closure Duration (sec)", 0.5, 5.0, 1.5, 0.1,
                                           help="Continuous closure longer than this = drowsiness.")
    st.sidebar.markdown("**Blink Detection**")
    s.min_blink_frames = st.sidebar.slider("Min. consecutive closed frames", 1, 5, 2, 1)
    s.max_blink_duration = st.sidebar.slider("Max. blink duration (sec)", 0.1, 1.0, 0.6, 0.05,
                                             help="Closures longer than this are not counted as blinks.")
    st.sidebar.markdown("**Distraction**")
    s.phone_enabled = st.sidebar.checkbox("Enable Mobile Phone Detection", value=True)
    s.phone_confidence = st.sidebar.slider("Phone detection confidence", 0.20, 0.80, 0.35, 0.05)
    s.phone_confirm = st.sidebar.slider("Phone confirmation time (sec)", 0.3, 3.0, 0.8, 0.1)
    st.sidebar.markdown("**Alarm & Camera**")
    s.alarm_enabled = st.sidebar.checkbox("Enable Audio Alarm", value=True)
    s.camera_index = int(st.sidebar.number_input("Camera index", 0, 5, 0, 1))

    col1, col2 = st.sidebar.columns(2)
    start = col1.button("▶️ Start Detection", use_container_width=True, type="primary")
    stop = col2.button("⏹️ Stop Detection", use_container_width=True)
    if st.sidebar.button("🔄 Reload models", use_container_width=True,
                         help="Retry loading models after fixing a download/install problem."):
        load_landmark_engine.clear()
        load_yolo_model.clear()
        st.sidebar.success("Models will be reloaded on next start.")
    return s, start, stop


def release_camera() -> None:
    cap = st.session_state.get("cap")
    if cap is not None:
        cap.release()
    st.session_state.cap = None


def main() -> None:
    st.set_page_config(page_title="Driver Monitoring", page_icon="🚗", layout="wide")

    # ---- session state
    st.session_state.setdefault("running", False)
    st.session_state.setdefault("cap", None)
    st.session_state.setdefault("driver", DriverState())

    st.title("🚗 Driver Drowsiness & Distraction Detection System")
    st.subheader("Real-Time AI-Based Driver Monitoring System")

    settings, start_clicked, stop_clicked = build_sidebar()
    alarm = get_alarm()
    state: DriverState = st.session_state.driver

    if stop_clicked:
        st.session_state.running = False
        release_camera()
        alarm.set_active(False)
        state.alarm_active = False
        state.alarm_reasons = []
        log_event(state, "Detection stopped")
    if start_clicked and not st.session_state.running:
        st.session_state.driver = state = DriverState()  # new session -> fresh statistics
        st.session_state.running = True
        log_event(state, "Detection started")

    running = st.session_state.running

    # ---- layout (placeholders updated live)
    ph = {"metrics": st.empty()}
    left, right = st.columns([3, 1.4])
    with left:
        msg_ph = st.empty()
        video_ph = st.empty()
    with right:
        ph["banner"] = st.empty()
        ph["stats"] = st.empty()
        ph["log"] = st.empty()

    if not alarm.available:
        st.sidebar.warning("No audio player found; alarm will be visual only.")
    else:
        st.sidebar.caption(f"🔊 Audio backend: {alarm.backend}")

    if not running:
        render_panels(ph, state, settings, False)
        video_ph.info("Press **▶️ Start Detection** in the sidebar to begin monitoring.")
        return

    # ---- load models (cached, once)
    engine, backend_name, face_err = load_landmark_engine()
    if engine is None:
        st.session_state.running = False
        render_panels(ph, state, settings, False)
        msg_ph.error(f"❌ Face landmark model unavailable.\n\n{face_err}")
        return

    yolo, phone_ids = None, []
    if settings.phone_enabled:
        yolo, phone_ids, yolo_err = load_yolo_model()
        if yolo is None:
            msg_ph.warning(f"⚠️ Phone detection disabled: {yolo_err}\n\n"
                           "Drowsiness and blink detection continue to work.")

    # ---- camera
    if st.session_state.cap is None or not st.session_state.cap.isOpened():
        st.session_state.cap = open_camera(settings.camera_index)
    cap = st.session_state.cap
    if cap is None:
        st.session_state.running = False
        render_panels(ph, state, settings, False)
        msg_ph.error(
            "❌ Unable to access camera.\n\n"
            "Please check:\n"
            "- Camera permissions (macOS: System Settings → Privacy & Security → Camera → allow your Terminal/IDE)\n"
            "- Camera connection\n"
            "- Another application using the camera"
        )
        return

    # ---- main loop (a widget interaction / Stop click triggers a rerun that ends it)
    last_ui = 0.0
    failures = 0
    try:
        while st.session_state.running:
            ok, frame = cap.read()
            if not ok or frame is None:
                failures += 1
                if failures > 30:
                    st.session_state.running = False
                    release_camera()
                    alarm.set_active(False)
                    msg_ph.error("❌ Lost connection to the camera. Press Start Detection to retry.")
                    break
                time.sleep(0.03)
                continue
            failures = 0

            frame = cv2.flip(frame, 1)  # mirror view
            if frame.shape[1] != FRAME_WIDTH:
                scale = FRAME_WIDTH / frame.shape[1]
                frame = cv2.resize(frame, (FRAME_WIDTH, int(frame.shape[0] * scale)))

            annotated = process_frame(frame, engine, yolo, phone_ids, state, settings, alarm)
            video_ph.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB",
                           use_container_width=True, output_format="JPEG")

            now = time.time()
            if now - last_ui >= UI_REFRESH_SECONDS:
                render_panels(ph, state, settings, True)
                last_ui = now
    finally:
        # If the loop ends for a reason other than a rerun, make sure the UI is final.
        if not st.session_state.running:
            alarm.set_active(False)


if __name__ == "__main__":
    main()
else:
    main()