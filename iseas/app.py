import customtkinter as ctk
import cv2
import face_recognition
import numpy as np
from ultralytics import YOLO
import requests
import threading
import logging
import winsound
import struct
import io
import wave
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from datetime import datetime
import time
from typing import Optional, List, Tuple, Set
from scipy.spatial import distance as dist
import torch

# --- LOGGING SETUP ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- CONFIGURATION ---
SERVER_URL = "http://127.0.0.w1:5000"
PPE_MODEL_PATH = 'best_.pt'
CONFIDENCE = 0.5

# ESP32 CONFIGURATION
ESP32_IP = "10.83.183.90"  # Change this to your ESP32's IP address
ESP32_PORT = 80
ESP32_URL = f"http://{ESP32_IP}:{ESP32_PORT}/gate"

# TIMING CONSTANTS
GRANT_DISPLAY_DURATION_SEC = 4
UNKNOWN_FACE_TIMEOUT_SEC = 3
LIVENESS_TIMEOUT_SEC = 8
SPOOF_DISPLAY_SEC = 3
FACE_SYNC_INTERVAL_MS = 60000
RULES_SYNC_INTERVAL_MS = 2000
API_TIMEOUT_SECONDS = 5
UPDATE_LOOP_DELAY_MS = 10

# LIVENESS DETECTION SETTINGS
EYE_AR_THRESH = 0.25  # Eye aspect ratio threshold for blink (higher = easier to trigger)
EYE_AR_CONSEC_FRAMES = 1  # Consecutive frames for blink detection
REQUIRED_BLINKS = 1  # Number of blinks required for liveness
LIVENESS_RESOLUTION = (640, 480)  # Higher resolution for liveness detection
EAR_DROP_RATIO = 0.70  # If EAR drops to 70% of running average, count as blink
MOTION_THRESHOLD = 15  # Pixel difference threshold for motion detection
MOTION_AREA_THRESHOLD = 500  # Minimum contour area for motion

# AUTO-BRIGHTNESS SETTINGS
TARGET_BRIGHTNESS_MIN = 80
TARGET_BRIGHTNESS_MAX = 170
BRIGHTNESS_CHECK_INTERVAL = 30  # Check every N frames
EXPOSURE_STEP = 5

# AUDIO FEEDBACK SETTINGS
AUDIO_ENABLED = True
FREQ_GRANTED = [800, 1000]  # Ascending pleasant tone
FREQ_DENIED = 400  # Low warning tone
FREQ_BLINK_PROMPT = 600  # Short prompt beep
AUDIO_DURATION_MS = 150

# OPTIMIZATION SETTINGS
PROCESS_EVERY_N_FRAMES = 3
AI_RESOLUTION = (320, 240)
MAX_WORKERS = 2

# CUDA / DEVICE DETECTION
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
logger.info(f"Using device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == 'cuda' else ""))

PPE_NAMES = {
    0: "Person", 1: "Ear", 2: "Ear-muffs", 3: "Face",
    4: "Face-guard", 5: "Face-mask", 6: "Foot", 7: "Tool",
    8: "Glasses", 9: "Gloves", 10: "Helmet", 11: "Hands",
    12: "Head", 13: "Medical-suit", 14: "Shoes",
    15: "Safety-suit", 16: "Safety-vest"
}

# --- THEME COLORS ---
COLORS = {
    "bg_dark": "#0f1117",
    "bg_card": "#1a1d26",
    "bg_secondary": "#22262f",
    "border": "#2a2f3a",
    "text_primary": "#f0f2f5",
    "text_secondary": "#8b919e",
    "text_muted": "#5c6370",
    "accent_blue": "#3b82f6",
    "accent_green": "#10b981",
    "accent_red": "#ef4444",
    "accent_orange": "#f59e0b",
    "accent_purple": "#8b5cf6",
}


def eye_aspect_ratio(eye: np.ndarray) -> float:
    """Calculate the eye aspect ratio (EAR) for blink detection."""
    try:
        # Vertical distances
        A = dist.euclidean(eye[1], eye[5])
        B = dist.euclidean(eye[2], eye[4])
        # Horizontal distance
        C = dist.euclidean(eye[0], eye[3])
        # Prevent division by zero
        if C < 1e-6:
            return 0.3
        # EAR formula
        ear = (A + B) / (2.0 * C)
        return ear
    except Exception:
        return 0.3  # Return neutral value on error


def _generate_tone_wav(frequency: int, duration_ms: int, volume: float = 0.5) -> bytes:
    """Generate a WAV tone in memory that plays through the default audio device."""
    sample_rate = 44100
    n_samples = int(sample_rate * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000, n_samples, endpoint=False)
    # Generate sine wave with fade in/out to avoid clicks
    wave_data = np.sin(2 * np.pi * frequency * t)
    fade_len = min(int(sample_rate * 0.01), n_samples // 4)  # 10ms fade
    if fade_len > 0:
        fade_in = np.linspace(0, 1, fade_len)
        fade_out = np.linspace(1, 0, fade_len)
        wave_data[:fade_len] *= fade_in
        wave_data[-fade_len:] *= fade_out
    # Convert to 16-bit PCM
    audio_data = (wave_data * volume * 32767).astype(np.int16)
    # Write WAV to memory buffer
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_data.tobytes())
    return buf.getvalue()


def play_sound_async(frequency: int, duration: int = AUDIO_DURATION_MS) -> None:
    """Play a tone asynchronously through the default audio device."""
    if not AUDIO_ENABLED:
        return

    def _play():
        try:
            wav_data = _generate_tone_wav(frequency, duration)
            winsound.PlaySound(wav_data, winsound.SND_MEMORY)
        except Exception as e:
            logger.warning(f"Audio playback failed: {e}")

    threading.Thread(target=_play, daemon=True).start()


def play_granted_sound() -> None:
    """Play ascending tones for access granted."""
    if not AUDIO_ENABLED:
        return

    def _play():
        try:
            for freq in FREQ_GRANTED:
                wav_data = _generate_tone_wav(freq, 100, volume=0.4)
                winsound.PlaySound(wav_data, winsound.SND_MEMORY)
        except Exception as e:
            logger.warning(f"Audio playback failed: {e}")

    threading.Thread(target=_play, daemon=True).start()


def play_denied_sound() -> None:
    """Play warning tone for access denied."""
    play_sound_async(FREQ_DENIED, 300)


class SmartGateClient(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()

        # Window setup
        self.title("Smart Gate - Face & PPE Verification")
        self.geometry("1000x700")
        self.minsize(800, 600)
        self.configure(fg_color=COLORS["bg_dark"])
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # --- STATE MACHINE VARIABLES ---
        # States: IDLE, LIVENESS_CHECK, PPE_CHECK, GRANTED, UNKNOWN_FACE, SPOOF_DETECTED
        self.gate_state: str = "IDLE"
        self.active_worker: Optional[str] = None
        self.state_timer: float = 0.0
        self.pending_encoding: Optional[np.ndarray] = None

        # Data State
        self.required_ids: List[int] = []
        self.known_encodings: List[np.ndarray] = []
        self.known_names: List[str] = []
        self.frame_count: int = 0
        self.last_results: List[Tuple[int, Tuple[int, int, int, int]]] = []
        self.last_face_locs: List[Tuple[int, int, int, int]] = []
        self.current_status: str = "waiting"

        # Liveness detection state
        self.blink_counter: int = 0
        self.blink_total: int = 0
        self.ear_below_thresh: bool = False
        self.liveness_prompted: bool = False
        self.baseline_ear: float = 0.3  # Adaptive EAR baseline
        self.ear_samples: List[float] = []  # EAR history for calibration
        self.prev_gray_frame: Optional[np.ndarray] = None  # For motion detection
        self.motion_detected: bool = False

        # Auto-brightness state
        self.current_exposure: float = 0.0
        self.brightness_frame_counter: int = 0

        # Resource management
        self.cap: Optional[cv2.VideoCapture] = None
        self.model: Optional[YOLO] = None
        self.executor: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=MAX_WORKERS)
        self.model_loading: bool = True
        self.server_online: bool = True

        # UI resize debounce
        self._last_resize_time: float = 0.0
        self._cached_video_size: Tuple[int, int] = (640, 480)

        # Audio state (prevent repeated sounds)
        self._last_audio_state: str = ""

        # ESP32 state
        self._esp32_signal_sent: bool = False

        self._build_ui()
        self._initialize_resources()

    def _initialize_resources(self) -> None:
        """Initialize camera and AI model with error handling."""
        # Initialize camera
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                logger.error("Failed to open camera")
                self._set_status("denied", "CAMERA NOT AVAILABLE")
                self.cap = None
            else:
                # Get initial exposure setting
                self.current_exposure = self.cap.get(cv2.CAP_PROP_EXPOSURE)
                logger.info(f"Camera initialized with exposure: {self.current_exposure}")
        except Exception as e:
            logger.error(f"Camera initialization error: {e}")
            self._set_status("denied", "CAMERA ERROR")
            self.cap = None

        # Load model in background
        def load_model() -> None:
            try:
                self.model = YOLO(PPE_MODEL_PATH)
                self.model.to(DEVICE)
                self.model_loading = False
                logger.info(f"YOLO model loaded successfully on {DEVICE}")
            except Exception as e:
                logger.error(f"Failed to load YOLO model: {e}")
                self.model_loading = False
                self.after(0, lambda: self._set_status("denied", "AI MODEL LOAD FAILED"))

        self.executor.submit(load_model)

        self.sync_rules()
        self.sync_faces()
        self.update_loop()

    def _build_ui(self) -> None:
        self.main_container = ctk.CTkFrame(self, fg_color="transparent")
        self.main_container.pack(fill="both", expand=True, padx=20, pady=20)
        self._build_header()

        self.content = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.content.pack(fill="both", expand=True, pady=(15, 0))
        self.content.grid_columnconfigure(0, weight=3)
        self.content.grid_columnconfigure(1, weight=1)
        self.content.grid_rowconfigure(0, weight=1)

        self._build_video_section()
        self._build_sidebar()
        self._build_status_bar()

    def _build_header(self) -> None:
        header = ctk.CTkFrame(self.main_container, fg_color=COLORS["bg_card"], corner_radius=12, height=70)
        header.pack(fill="x")
        header.pack_propagate(False)

        brand_frame = ctk.CTkFrame(header, fg_color="transparent")
        brand_frame.pack(side="left", padx=20, pady=15)
        ctk.CTkLabel(brand_frame, text="🏗️  Smart Gate", font=ctk.CTkFont(size=22, weight="bold"),
                     text_color=COLORS["text_primary"]).pack(side="left")
        ctk.CTkLabel(brand_frame, text="  Liveness Mode", font=ctk.CTkFont(size=14),
                     text_color=COLORS["accent_purple"]).pack(side="left", padx=(10, 0))

        self.server_indicator = ctk.CTkFrame(header, fg_color=COLORS["bg_secondary"], corner_radius=8)
        self.server_indicator.pack(side="right", padx=20, pady=15)
        self.server_status_dot = ctk.CTkLabel(self.server_indicator, text="●", font=ctk.CTkFont(size=10),
                                              text_color=COLORS["accent_green"])
        self.server_status_dot.pack(side="left", padx=(12, 5), pady=8)
        self.server_status_text = ctk.CTkLabel(self.server_indicator, text="Online", font=ctk.CTkFont(size=12),
                                               text_color=COLORS["text_secondary"])
        self.server_status_text.pack(side="left", padx=(0, 12), pady=8)

    def _build_video_section(self) -> None:
        video_container = ctk.CTkFrame(self.content, fg_color=COLORS["bg_card"], corner_radius=12)
        video_container.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        video_header = ctk.CTkFrame(video_container, fg_color=COLORS["bg_secondary"], corner_radius=0)
        video_header.pack(fill="x", padx=3, pady=(3, 0))
        ctk.CTkLabel(video_header, text="📹  Live Camera Feed", font=ctk.CTkFont(size=13, weight="bold"),
                     text_color=COLORS["text_primary"]).pack(side="left", padx=15, pady=10)

        self.video_frame = ctk.CTkLabel(video_container, text="Loading AI Model...", fg_color=COLORS["bg_dark"],
                                        corner_radius=8, text_color=COLORS["text_secondary"])
        self.video_frame.pack(fill="both", expand=True, padx=10, pady=10)

    def _build_sidebar(self) -> None:
        sidebar = ctk.CTkFrame(self.content, fg_color=COLORS["bg_card"], corner_radius=12, width=280)
        sidebar.grid(row=0, column=1, sticky="nsew")
        sidebar.grid_propagate(False)

        # Worker Info
        worker_section = ctk.CTkFrame(sidebar, fg_color="transparent")
        worker_section.pack(fill="x", padx=15, pady=15)
        ctk.CTkLabel(worker_section, text="IDENTIFIED WORKER", font=ctk.CTkFont(size=10, weight="bold"),
                     text_color=COLORS["text_muted"]).pack(anchor="w")
        self.worker_name_label = ctk.CTkLabel(worker_section, text="Scanning...",
                                              font=ctk.CTkFont(size=18, weight="bold"),
                                              text_color=COLORS["text_primary"])
        self.worker_name_label.pack(anchor="w", pady=(5, 0))

        ctk.CTkFrame(sidebar, fg_color=COLORS["border"], height=1).pack(fill="x", padx=15, pady=10)

        # Liveness Status
        liveness_section = ctk.CTkFrame(sidebar, fg_color="transparent")
        liveness_section.pack(fill="x", padx=15)
        ctk.CTkLabel(liveness_section, text="LIVENESS CHECK", font=ctk.CTkFont(size=10, weight="bold"),
                     text_color=COLORS["text_muted"]).pack(anchor="w")
        self.liveness_status_label = ctk.CTkLabel(liveness_section, text="--", font=ctk.CTkFont(size=13),
                                                  text_color=COLORS["text_secondary"])
        self.liveness_status_label.pack(anchor="w", pady=(5, 0))

        ctk.CTkFrame(sidebar, fg_color=COLORS["border"], height=1).pack(fill="x", padx=15, pady=10)

        # PPE Status
        ppe_section = ctk.CTkFrame(sidebar, fg_color="transparent")
        ppe_section.pack(fill="x", padx=15)
        ctk.CTkLabel(ppe_section, text="PPE STATUS", font=ctk.CTkFont(size=10, weight="bold"),
                     text_color=COLORS["text_muted"]).pack(anchor="w")
        self.ppe_status_frame = ctk.CTkFrame(ppe_section, fg_color="transparent")
        self.ppe_status_frame.pack(fill="x", pady=(5, 0))
        self.ppe_status_label = ctk.CTkLabel(self.ppe_status_frame, text="--", font=ctk.CTkFont(size=13),
                                             text_color=COLORS["text_secondary"])
        self.ppe_status_label.pack(anchor="w")

        ctk.CTkFrame(sidebar, fg_color=COLORS["border"], height=1).pack(fill="x", padx=15, pady=10)

        # Requirements
        req_section = ctk.CTkFrame(sidebar, fg_color="transparent")
        req_section.pack(fill="x", padx=15)
        ctk.CTkLabel(req_section, text="REQUIRED EQUIPMENT", font=ctk.CTkFont(size=10, weight="bold"),
                     text_color=COLORS["text_muted"]).pack(anchor="w")
        self.required_ppe_frame = ctk.CTkFrame(req_section, fg_color="transparent")
        self.required_ppe_frame.pack(fill="x", pady=(5, 0))

        # Time
        ctk.CTkFrame(sidebar, fg_color=COLORS["border"], height=1).pack(fill="x", padx=15, pady=10)
        time_section = ctk.CTkFrame(sidebar, fg_color="transparent")
        time_section.pack(fill="x", padx=15)
        self.time_label = ctk.CTkLabel(time_section, text="--:--:--", font=ctk.CTkFont(size=24, weight="bold"),
                                       text_color=COLORS["text_primary"])
        self.time_label.pack(anchor="w")
        self._update_time()

    def _build_status_bar(self) -> None:
        self.status_bar = ctk.CTkFrame(self.main_container, fg_color=COLORS["bg_secondary"], corner_radius=12,
                                       height=60)
        self.status_bar.pack(fill="x", pady=(15, 0))
        self.status_bar.pack_propagate(False)

        self.status_icon = ctk.CTkLabel(self.status_bar, text="🔍", font=ctk.CTkFont(size=24))
        self.status_icon.pack(side="left", padx=20)

        self.status_text = ctk.CTkLabel(self.status_bar, text="PLEASE SCAN FACE",
                                        font=ctk.CTkFont(size=16, weight="bold"), text_color=COLORS["text_primary"])
        self.status_text.pack(side="left", padx=(0, 20))

    def _update_time(self) -> None:
        self.time_label.configure(text=datetime.now().strftime("%H:%M:%S"))
        self.after(1000, self._update_time)

    def _update_required_ppe_display(self) -> None:
        for widget in self.required_ppe_frame.winfo_children():
            widget.destroy()
        if not self.required_ids:
            ctk.CTkLabel(self.required_ppe_frame, text="No requirements", font=ctk.CTkFont(size=12),
                         text_color=COLORS["text_muted"]).pack(anchor="w")
        else:
            for ppe_id in self.required_ids[:5]:
                name = PPE_NAMES.get(ppe_id, f"ID {ppe_id}")
                badge = ctk.CTkFrame(self.required_ppe_frame, fg_color=COLORS["bg_secondary"], corner_radius=6)
                badge.pack(anchor="w", pady=2)
                ctk.CTkLabel(badge, text=f"  {name}  ", font=ctk.CTkFont(size=11),
                             text_color=COLORS["text_secondary"]).pack(padx=8, pady=3)

    def _update_server_status(self, online: bool) -> None:
        """Update server connection status indicator."""
        self.server_online = online
        if online:
            self.server_status_dot.configure(text_color=COLORS["accent_green"])
            self.server_status_text.configure(text="Online")
        else:
            self.server_status_dot.configure(text_color=COLORS["accent_red"])
            self.server_status_text.configure(text="Offline")

    def _play_audio_for_state(self, state: str) -> None:
        """Play audio feedback for state transitions (once per state)."""
        if state == self._last_audio_state:
            return
        self._last_audio_state = state

        if state == "granted":
            play_granted_sound()
        elif state in ["denied", "unknown", "spoof"]:
            play_denied_sound()
        elif state == "liveness":
            play_sound_async(FREQ_BLINK_PROMPT, 100)

    def _set_status(self, status: str, message: str, worker_name: str = "") -> None:
        self.current_status = status

        # Color & Icon Logic
        if status == "granted":
            color, icon, bg = COLORS["accent_green"], "✅", "#0d3320"
        elif status == "warning":
            color, icon, bg = COLORS["accent_orange"], "⚠️", "#3b2e0f"
        elif status == "denied":
            color, icon, bg = COLORS["accent_red"], "⛔", "#3b1515"
        elif status == "unknown":
            color, icon, bg = COLORS["accent_red"], "❓", "#3b1520"
        elif status == "spoof":
            color, icon, bg = COLORS["accent_red"], "🚫", "#3b1515"
        elif status == "liveness":
            color, icon, bg = COLORS["accent_purple"], "👁️", "#2d1f4a"
        elif status == "scanning":
            color, icon, bg = COLORS["text_secondary"], "🔍", COLORS["bg_secondary"]
        else:  # waiting/idle
            color, icon, bg = COLORS["text_muted"], "⏳", COLORS["bg_secondary"]

        self.status_icon.configure(text=icon)
        self.status_text.configure(text=message, text_color=color)
        self.status_bar.configure(fg_color=bg)

        if worker_name:
            self.worker_name_label.configure(text=worker_name, text_color=COLORS["text_primary"])
        elif status == "scanning":
            self.worker_name_label.configure(text="Scanning...", text_color=COLORS["text_secondary"])
        elif status == "unknown":
            self.worker_name_label.configure(text="Unknown Person", text_color=COLORS["accent_red"])
        elif status == "spoof":
            self.worker_name_label.configure(text="Spoof Detected", text_color=COLORS["accent_red"])
        elif status == "liveness":
            self.worker_name_label.configure(text="Verifying...", text_color=COLORS["accent_purple"])
        else:
            self.worker_name_label.configure(text="Waiting...", text_color=COLORS["text_muted"])

    def _send_esp32_signal(self) -> None:
        """Send '1' to ESP32 over WiFi to open the gate."""
        if self._esp32_signal_sent:
            return
        self._esp32_signal_sent = True

        def _send():
            try:
                response = requests.post(ESP32_URL, data="1", timeout=3)
                if response.ok:
                    logger.info(f"ESP32 gate signal sent successfully to {ESP32_IP}")
                else:
                    logger.warning(f"ESP32 responded with status {response.status_code}")
            except requests.ConnectionError:
                logger.warning(f"Cannot reach ESP32 at {ESP32_IP} - check WiFi connection")
            except requests.Timeout:
                logger.warning(f"ESP32 at {ESP32_IP} timed out")
            except Exception as e:
                logger.warning(f"ESP32 signal failed: {e}")

        threading.Thread(target=_send, daemon=True).start()

    def _adjust_brightness(self, frame: np.ndarray) -> None:
        """Analyze frame brightness and adjust camera exposure if needed."""
        self.brightness_frame_counter += 1
        if self.brightness_frame_counter % BRIGHTNESS_CHECK_INTERVAL != 0:
            return

        if self.cap is None:
            return

        # Calculate average brightness
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        avg_brightness = np.mean(gray)

        # Adjust exposure if outside target range
        try:
            if avg_brightness < TARGET_BRIGHTNESS_MIN:
                # Too dark, increase exposure
                new_exposure = self.current_exposure + EXPOSURE_STEP
                self.cap.set(cv2.CAP_PROP_EXPOSURE, new_exposure)
                self.current_exposure = new_exposure
                logger.debug(f"Brightness {avg_brightness:.1f} too low, increasing exposure to {new_exposure}")
            elif avg_brightness > TARGET_BRIGHTNESS_MAX:
                # Too bright, decrease exposure
                new_exposure = self.current_exposure - EXPOSURE_STEP
                self.cap.set(cv2.CAP_PROP_EXPOSURE, new_exposure)
                self.current_exposure = new_exposure
                logger.debug(f"Brightness {avg_brightness:.1f} too high, decreasing exposure to {new_exposure}")
        except Exception as e:
            logger.warning(f"Failed to adjust exposure: {e}")

    def _detect_blink(self, rgb_frame: np.ndarray, face_landmarks: List) -> bool:
        """Detect if a blink occurred using EAR with adaptive threshold + delta detection."""
        if not face_landmarks:
            return False

        try:
            landmarks = face_landmarks[0]

            # Get eye landmarks
            left_eye = np.array(landmarks['left_eye'])
            right_eye = np.array(landmarks['right_eye'])

            # Calculate EAR for both eyes
            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)
            ear = (left_ear + right_ear) / 2.0

            # Calibrate baseline EAR from first few samples (reduced to 5 for speed)
            if len(self.ear_samples) < 5:
                self.ear_samples.append(ear)
                if len(self.ear_samples) == 5:
                    self.baseline_ear = np.mean(self.ear_samples)
                    logger.info(f"EAR baseline calibrated: {self.baseline_ear:.3f}")
                return False

            # Keep a running average of recent open-eye EAR values
            self.ear_samples.append(ear)
            if len(self.ear_samples) > 30:
                self.ear_samples = self.ear_samples[-30:]
            running_avg = np.mean(self.ear_samples[-15:])  # recent average

            # Method 1: Adaptive absolute threshold
            adaptive_thresh = self.baseline_ear * 0.80  # 20% drop from baseline = blink
            threshold = max(adaptive_thresh, EYE_AR_THRESH)  # Use the MORE generous threshold

            # Method 2: Delta-based detection (catches fast blinks)
            ear_drop = ear < (running_avg * EAR_DROP_RATIO)  # 30% drop from running avg

            # Check for blink with either method
            if ear < threshold or ear_drop:
                self.blink_counter += 1
                if ear_drop:
                    logger.debug(f"EAR delta drop: {ear:.3f} vs avg {running_avg:.3f}")
                else:
                    logger.debug(f"EAR below threshold: {ear:.3f} < {threshold:.3f}")
            else:
                if self.blink_counter >= EYE_AR_CONSEC_FRAMES:
                    self.blink_total += 1
                    logger.info(f"Blink detected! EAR: {ear:.3f}, threshold: {threshold:.3f}, Total: {self.blink_total}")
                    play_sound_async(FREQ_BLINK_PROMPT, 50)  # Confirmation beep
                self.blink_counter = 0

            return self.blink_total >= REQUIRED_BLINKS
        except Exception as e:
            logger.warning(f"Blink detection error: {e}")
            return False

    def _detect_motion(self, gray_frame: np.ndarray) -> bool:
        """Detect significant motion as alternative liveness check."""
        if self.prev_gray_frame is None:
            self.prev_gray_frame = gray_frame.copy()
            return False

        try:
            # Calculate frame difference
            frame_diff = cv2.absdiff(self.prev_gray_frame, gray_frame)
            _, thresh = cv2.threshold(frame_diff, MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)

            # Find contours
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Check for significant motion
            for contour in contours:
                if cv2.contourArea(contour) > MOTION_AREA_THRESHOLD:
                    logger.info("Motion detected - liveness confirmed")
                    self.prev_gray_frame = gray_frame.copy()
                    return True

            self.prev_gray_frame = gray_frame.copy()
            return False
        except Exception as e:
            logger.warning(f"Motion detection error: {e}")
            return False

    def _reset_liveness_state(self) -> None:
        """Reset liveness detection state."""
        self.blink_counter = 0
        self.blink_total = 0
        self.ear_below_thresh = False
        self.liveness_prompted = False
        self.pending_encoding = None
        self.baseline_ear = 0.3
        self.ear_samples = []
        self.prev_gray_frame = None
        self.motion_detected = False

    def sync_rules(self) -> None:
        def _fetch() -> None:
            try:
                r = requests.get(f"{SERVER_URL}/api/sync", timeout=API_TIMEOUT_SECONDS)
                if r.ok:
                    self.required_ids = r.json()['required_ppe']
                    self.after(0, self._update_required_ppe_display)
                    self.after(0, lambda: self._update_server_status(True))
            except requests.RequestException as e:
                logger.warning(f"Failed to sync rules: {e}")
                self.after(0, lambda: self._update_server_status(False))

        threading.Thread(target=_fetch, daemon=True).start()
        self.after(RULES_SYNC_INTERVAL_MS, self.sync_rules)

    def sync_faces(self) -> None:
        def _fetch() -> None:
            try:
                r = requests.get(f"{SERVER_URL}/api/sync", timeout=API_TIMEOUT_SECONDS)
                if r.ok:
                    data = r.json()
                    self.known_names = [u['name'] for u in data['faces']]
                    self.known_encodings = [np.array(u['encoding']) for u in data['faces']]
                    self.after(0, lambda: self._update_server_status(True))
            except requests.RequestException as e:
                logger.warning(f"Failed to sync faces: {e}")
                self.after(0, lambda: self._update_server_status(False))

        threading.Thread(target=_fetch, daemon=True).start()
        self.after(FACE_SYNC_INTERVAL_MS, self.sync_faces)

    def _get_debounced_video_size(self) -> Tuple[int, int]:
        """Get video size with debouncing to avoid excessive resizing."""
        current_time = time.time()
        if current_time - self._last_resize_time > 0.1:  # 100ms debounce
            video_width = self.video_frame.winfo_width()
            video_height = self.video_frame.winfo_height()
            if video_width > 100 and video_height > 100:
                self._cached_video_size = (video_width, video_height)
                self._last_resize_time = current_time
        return self._cached_video_size

    def update_loop(self) -> None:
        # Check if camera and model are ready
        if self.cap is None or not self.cap.isOpened():
            self.after(UPDATE_LOOP_DELAY_MS, self.update_loop)
            return

        if self.model_loading:
            self.video_frame.configure(text="Loading AI Model...")
            self.after(UPDATE_LOOP_DELAY_MS, self.update_loop)
            return

        ret, frame = self.cap.read()
        if not ret:
            logger.warning("Failed to read frame from camera")
            self.after(UPDATE_LOOP_DELAY_MS, self.update_loop)
            return

        self.frame_count += 1

        # Auto-brightness adjustment
        self._adjust_brightness(frame)

        # Prepare frame for AI processing
        small_frame = cv2.resize(frame, AI_RESOLUTION)
        scale_x = frame.shape[1] / AI_RESOLUTION[0]
        scale_y = frame.shape[0] / AI_RESOLUTION[1]
        rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Run non-liveness AI states only periodically for performance
        run_ai_this_frame = (self.frame_count % PROCESS_EVERY_N_FRAMES == 0)

        # ==========================================
        # STATE: LIVENESS CHECK (Blink Detection)
        # Runs on EVERY frame to avoid missing blinks
        # ==========================================
        if self.gate_state == "LIVENESS_CHECK":
            remaining = LIVENESS_TIMEOUT_SEC - (time.time() - self.state_timer)
            self._set_status("liveness", f"PLEASE BLINK ({remaining:.0f}s)", self.active_worker)
            self.liveness_status_label.configure(
                text=f"Blinks: {self.blink_total}/{REQUIRED_BLINKS}",
                text_color=COLORS["accent_purple"]
            )

            # Use higher resolution for reliable landmark detection
            liveness_frame = cv2.resize(frame, LIVENESS_RESOLUTION)
            liveness_rgb = cv2.cvtColor(liveness_frame, cv2.COLOR_BGR2RGB)
            liveness_scale_x = frame.shape[1] / LIVENESS_RESOLUTION[0]
            liveness_scale_y = frame.shape[0] / LIVENESS_RESOLUTION[1]

            # Get face landmarks for blink detection at higher resolution
            locs = face_recognition.face_locations(liveness_rgb, model='hog')
            if locs:
                landmarks = face_recognition.face_landmarks(liveness_rgb, locs)

                # Update face location for drawing (scale from liveness resolution)
                self.last_face_locs = [(int(t * liveness_scale_y), int(r * liveness_scale_x),
                                        int(b * liveness_scale_y), int(l * liveness_scale_x))
                                       for (t, r, b, l) in locs]

                # Check for blink using high-res landmarks
                if self._detect_blink(liveness_rgb, landmarks):
                    # Liveness verified!
                    self.gate_state = "PPE_CHECK"
                    self.liveness_status_label.configure(text="Verified ✓", text_color=COLORS["accent_green"])
                    self.last_face_locs = []

            # Timeout - spoof detected
            if time.time() - self.state_timer > LIVENESS_TIMEOUT_SEC:
                self.gate_state = "SPOOF_DETECTED"
                self.state_timer = time.time()
                self._play_audio_for_state("spoof")

        # All other states run periodically for performance
        elif run_ai_this_frame:

            # ==========================================
            # STATE: IDLE / SCANNING FACE
            # ==========================================
            if self.gate_state == "IDLE":
                self._set_status("scanning", "PLEASE SCAN FACE")
                self.ppe_status_label.configure(text="--", text_color=COLORS["text_muted"])
                self.liveness_status_label.configure(text="--", text_color=COLORS["text_muted"])
                self._reset_liveness_state()

                locs = face_recognition.face_locations(rgb)
                encs = face_recognition.face_encodings(rgb, locs)

                self.last_face_locs = [(int(t * scale_y), int(r * scale_x), int(b * scale_y), int(l * scale_x)) for
                                       (t, r, b, l) in locs]
                self.last_results = []

                if encs:
                    if self.known_encodings:
                        for enc in encs:
                            matches = face_recognition.compare_faces(self.known_encodings, enc)
                            if True in matches:
                                self.active_worker = self.known_names[matches.index(True)]
                                self.pending_encoding = enc
                                self.gate_state = "LIVENESS_CHECK"
                                self.state_timer = time.time()
                                self._play_audio_for_state("liveness")
                                break
                        else:
                            self.gate_state = "UNKNOWN_FACE"
                            self.state_timer = time.time()
                            self._play_audio_for_state("unknown")
                    else:
                        self.gate_state = "UNKNOWN_FACE"
                        self.state_timer = time.time()
                        self._play_audio_for_state("unknown")

            # ==========================================
            # STATE: SPOOF DETECTED
            # ==========================================
            elif self.gate_state == "SPOOF_DETECTED":
                self._set_status("spoof", "LIVENESS CHECK FAILED")
                self.liveness_status_label.configure(text="Failed ✗", text_color=COLORS["accent_red"])
                self.ppe_status_label.configure(text="Access Denied", text_color=COLORS["accent_red"])

                # Draw red warning on frame
                cv2.putText(frame, "SPOOF DETECTED", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

                if time.time() - self.state_timer > SPOOF_DISPLAY_SEC:
                    self.gate_state = "IDLE"
                    self._reset_liveness_state()

            # ==========================================
            # STATE: UNKNOWN FACE DETECTED
            # ==========================================
            elif self.gate_state == "UNKNOWN_FACE":
                self._set_status("unknown", "FACE NOT RECOGNIZED")
                self.ppe_status_label.configure(text="Access Denied", text_color=COLORS["accent_red"])
                self.liveness_status_label.configure(text="--", text_color=COLORS["text_muted"])

                for (t, r, b, l) in self.last_face_locs:
                    cv2.rectangle(frame, (l, t), (r, b), (0, 0, 255), 2)
                    cv2.putText(frame, "UNKNOWN", (l, t - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                if time.time() - self.state_timer > UNKNOWN_FACE_TIMEOUT_SEC:
                    self.gate_state = "IDLE"
                    self.last_face_locs = []

            # ==========================================
            # STATE: CHECKING PPE (Worker Verified)
            # ==========================================
            elif self.gate_state == "PPE_CHECK":
                if self.model is None:
                    self.gate_state = "IDLE"
                    self.after(UPDATE_LOOP_DELAY_MS, self.update_loop)
                    return

                results = self.model(small_frame, stream=True, verbose=False, device=DEVICE)
                current_detected: Set[int] = set()
                self.last_results = []

                for r in results:
                    for box in r.boxes:
                        if float(box.conf[0]) > CONFIDENCE:
                            cls = int(box.cls[0])
                            current_detected.add(cls)
                            x1, y1, x2, y2 = box.xyxy[0]
                            self.last_results.append(
                                (cls, (int(x1 * scale_x), int(y1 * scale_y), int(x2 * scale_x), int(y2 * scale_y))))

                missing = [PPE_NAMES.get(id, str(id)) for id in self.required_ids if id not in current_detected]

                if missing:
                    self._set_status("warning", f"PUT ON: {', '.join(missing[:2])}", self.active_worker)
                    self.ppe_status_label.configure(text=f"Missing {len(missing)} items",
                                                    text_color=COLORS["accent_orange"])
                else:
                    self.gate_state = "GRANTED"
                    self.state_timer = time.time()
                    self._play_audio_for_state("granted")
                    self._send_esp32_signal()

            # ==========================================
            # STATE: ACCESS GRANTED (Timer)
            # ==========================================
            elif self.gate_state == "GRANTED":
                self._set_status("granted", "ACCESS GRANTED", self.active_worker)
                self.ppe_status_label.configure(text="All Checks Passed", text_color=COLORS["accent_green"])

                if time.time() - self.state_timer > GRANT_DISPLAY_DURATION_SEC:
                    self.gate_state = "IDLE"
                    self.active_worker = None
                    self.last_results = []
                    self._last_audio_state = ""
                    self._esp32_signal_sent = False

        # --- DRAWING ---
        for cls, (x1, y1, x2, y2) in self.last_results:
            label = PPE_NAMES.get(cls, "")
            color = (16, 185, 129) if self.gate_state == "GRANTED" else (0, 255, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Draw face box based on state
        if self.gate_state == "IDLE":
            for (t, r, b, l) in self.last_face_locs:
                cv2.rectangle(frame, (l, t), (r, b), (255, 255, 255), 2)
        elif self.gate_state == "LIVENESS_CHECK":
            for (t, r, b, l) in self.last_face_locs:
                cv2.rectangle(frame, (l, t), (r, b), (139, 92, 246), 2)  # Purple for liveness
                cv2.putText(frame, "BLINK NOW", (l, t - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (139, 92, 246), 2)

        # Display Image (fixed size to prevent auto-resizing)
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ctk_img = ctk.CTkImage(img, size=(640, 480))
        self.video_frame.configure(image=ctk_img, text="")
        self.video_frame.image = ctk_img

        self.after(UPDATE_LOOP_DELAY_MS, self.update_loop)

    def destroy(self) -> None:
        """Clean up resources before destroying the window."""
        logger.info("Cleaning up resources...")

        if self.cap is not None:
            try:
                self.cap.release()
                logger.info("Camera released")
            except Exception as e:
                logger.error(f"Error releasing camera: {e}")

        try:
            self.executor.shutdown(wait=False)
            logger.info("Thread pool shut down")
        except Exception as e:
            logger.error(f"Error shutting down thread pool: {e}")

        super().destroy()


if __name__ == "__main__":
    app = SmartGateClient()
    app.mainloop()