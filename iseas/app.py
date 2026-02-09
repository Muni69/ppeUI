import customtkinter as ctk
import cv2
import face_recognition
import numpy as np
from ultralytics import YOLO
import requests
import threading
import logging
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from datetime import datetime
import time
from typing import Optional, List, Tuple, Set, Any

# --- LOGGING SETUP ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- CONFIGURATION ---
SERVER_URL = "http://127.0.0.1:5000"
PPE_MODEL_PATH = 'best_.pt'
CONFIDENCE = 0.5

# TIMING CONSTANTS
GRANT_DISPLAY_DURATION_SEC = 4
UNKNOWN_FACE_TIMEOUT_SEC = 3
FACE_SYNC_INTERVAL_MS = 60000
RULES_SYNC_INTERVAL_MS = 2000
API_TIMEOUT_SECONDS = 5
UPDATE_LOOP_DELAY_MS = 10

# OPTIMIZATION SETTINGS
PROCESS_EVERY_N_FRAMES = 3
AI_RESOLUTION = (320, 240)
MAX_WORKERS = 2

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
}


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
        self.gate_state: str = "IDLE"  # Options: IDLE, PPE_CHECK, GRANTED, UNKNOWN_FACE
        self.active_worker: Optional[str] = None
        self.state_timer: float = 0.0

        # Data State
        self.required_ids: List[int] = []
        self.known_encodings: List[np.ndarray] = []
        self.known_names: List[str] = []
        self.frame_count: int = 0
        self.last_results: List[Tuple[int, Tuple[int, int, int, int]]] = []
        self.last_face_locs: List[Tuple[int, int, int, int]] = []
        self.current_status: str = "waiting"

        # Resource management
        self.cap: Optional[cv2.VideoCapture] = None
        self.model: Optional[YOLO] = None
        self.executor: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=MAX_WORKERS)
        self.model_loading: bool = True
        self.server_online: bool = True

        # UI resize debounce
        self._last_resize_time: float = 0.0
        self._cached_video_size: Tuple[int, int] = (640, 480)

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
        except Exception as e:
            logger.error(f"Camera initialization error: {e}")
            self._set_status("denied", "CAMERA ERROR")
            self.cap = None

        # Load model in background
        def load_model() -> None:
            try:
                self.model = YOLO(PPE_MODEL_PATH)
                self.model_loading = False
                logger.info("YOLO model loaded successfully")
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
        ctk.CTkLabel(brand_frame, text="  Sequential Mode", font=ctk.CTkFont(size=14),
                     text_color=COLORS["text_secondary"]).pack(side="left", padx=(10, 0))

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

        # PPE Status
        ppe_section = ctk.CTkFrame(sidebar, fg_color="transparent")
        ppe_section.pack(fill="x", padx=15)
        ctk.CTkLabel(ppe_section, text="PPE STATUS", font=ctk.CTkFont(size=10, weight="bold"),
                     text_color=COLORS["text_muted"]).pack(anchor="w")
        self.ppe_status_frame = ctk.CTkFrame(ppe_section, fg_color="transparent")
        self.ppe_status_frame.pack(fill="x", pady=(10, 0))
        self.ppe_status_label = ctk.CTkLabel(self.ppe_status_frame, text="--", font=ctk.CTkFont(size=13),
                                             text_color=COLORS["text_secondary"])
        self.ppe_status_label.pack(anchor="w")

        ctk.CTkFrame(sidebar, fg_color=COLORS["border"], height=1).pack(fill="x", padx=15, pady=15)

        # Requirements
        req_section = ctk.CTkFrame(sidebar, fg_color="transparent")
        req_section.pack(fill="x", padx=15)
        ctk.CTkLabel(req_section, text="REQUIRED EQUIPMENT", font=ctk.CTkFont(size=10, weight="bold"),
                     text_color=COLORS["text_muted"]).pack(anchor="w")
        self.required_ppe_frame = ctk.CTkFrame(req_section, fg_color="transparent")
        self.required_ppe_frame.pack(fill="x", pady=(10, 0))

        # Time
        ctk.CTkFrame(sidebar, fg_color=COLORS["border"], height=1).pack(fill="x", padx=15, pady=15)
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
            for ppe_id in self.required_ids[:6]:
                name = PPE_NAMES.get(ppe_id, f"ID {ppe_id}")
                badge = ctk.CTkFrame(self.required_ppe_frame, fg_color=COLORS["bg_secondary"], corner_radius=6)
                badge.pack(anchor="w", pady=2)
                ctk.CTkLabel(badge, text=f"  {name}  ", font=ctk.CTkFont(size=11),
                             text_color=COLORS["text_secondary"]).pack(padx=8, pady=4)

    def _update_server_status(self, online: bool) -> None:
        """Update server connection status indicator."""
        self.server_online = online
        if online:
            self.server_status_dot.configure(text_color=COLORS["accent_green"])
            self.server_status_text.configure(text="Online")
        else:
            self.server_status_dot.configure(text_color=COLORS["accent_red"])
            self.server_status_text.configure(text="Offline")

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
        else:
            self.worker_name_label.configure(text="Waiting...", text_color=COLORS["text_muted"])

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

        # Only run AI periodically
        if self.frame_count % PROCESS_EVERY_N_FRAMES == 0:
            small_frame = cv2.resize(frame, AI_RESOLUTION)
            scale_x = frame.shape[1] / AI_RESOLUTION[0]
            scale_y = frame.shape[0] / AI_RESOLUTION[1]

            # ==========================================
            # STATE 1: IDLE / SCANNING FACE
            # ==========================================
            if self.gate_state == "IDLE":
                self._set_status("scanning", "PLEASE SCAN FACE")
                self.ppe_status_label.configure(text="--", text_color=COLORS["text_muted"])

                rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                locs = face_recognition.face_locations(rgb)
                encs = face_recognition.face_encodings(rgb, locs)

                self.last_face_locs = [(int(t * scale_y), int(r * scale_x), int(b * scale_y), int(l * scale_x)) for
                                       (t, r, b, l) in locs]
                self.last_results = []  # Clear PPE boxes

                if encs:
                    if self.known_encodings:
                        face_matched = False
                        for enc in encs:
                            matches = face_recognition.compare_faces(self.known_encodings, enc)
                            if True in matches:
                                self.active_worker = self.known_names[matches.index(True)]
                                self.gate_state = "PPE_CHECK"  # Switch State
                                self.last_face_locs = []  # Stop drawing face box to focus on PPE
                                face_matched = True
                                break

                        # Face detected but not recognized
                        if not face_matched:
                            self.gate_state = "UNKNOWN_FACE"
                            self.state_timer = time.time()
                    else:
                        # No known faces in database
                        self.gate_state = "UNKNOWN_FACE"
                        self.state_timer = time.time()

            # ==========================================
            # STATE 2: UNKNOWN FACE DETECTED
            # ==========================================
            elif self.gate_state == "UNKNOWN_FACE":
                self._set_status("unknown", "FACE NOT RECOGNIZED")
                self.ppe_status_label.configure(text="Access Denied", text_color=COLORS["accent_red"])

                # Draw red box around unknown face
                for (t, r, b, l) in self.last_face_locs:
                    cv2.rectangle(frame, (l, t), (r, b), (0, 0, 255), 2)
                    cv2.putText(frame, "UNKNOWN", (l, t - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                # Auto-reset after timeout
                if time.time() - self.state_timer > UNKNOWN_FACE_TIMEOUT_SEC:
                    self.gate_state = "IDLE"
                    self.last_face_locs = []

            # ==========================================
            # STATE 3: CHECKING PPE (Worker Identified)
            # ==========================================
            elif self.gate_state == "PPE_CHECK":
                if self.model is None:
                    self.gate_state = "IDLE"
                    self.after(UPDATE_LOOP_DELAY_MS, self.update_loop)
                    return

                # Detect PPE
                results = self.model(small_frame, stream=True, verbose=False)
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

                # Check Missing
                missing = [PPE_NAMES.get(id, str(id)) for id in self.required_ids if id not in current_detected]

                if missing:
                    self._set_status("warning", f"PUT ON: {', '.join(missing[:2])}", self.active_worker)
                    self.ppe_status_label.configure(text=f"Missing {len(missing)} items",
                                                    text_color=COLORS["accent_orange"])
                else:
                    self.gate_state = "GRANTED"
                    self.state_timer = time.time()

            # ==========================================
            # STATE 4: ACCESS GRANTED (Timer)
            # ==========================================
            elif self.gate_state == "GRANTED":
                self._set_status("granted", "ACCESS GRANTED", self.active_worker)
                self.ppe_status_label.configure(text="All Checks Passed", text_color=COLORS["accent_green"])

                # Auto-reset after configured duration
                if time.time() - self.state_timer > GRANT_DISPLAY_DURATION_SEC:
                    self.gate_state = "IDLE"
                    self.active_worker = None
                    self.last_results = []

        # --- DRAWING ---
        # Draw PPE Boxes (Only in PPE Check or Granted)
        for cls, (x1, y1, x2, y2) in self.last_results:
            label = PPE_NAMES.get(cls, "")
            color = (16, 185, 129) if self.gate_state == "GRANTED" else (0, 255, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Draw Face Box (Only in IDLE)
        if self.gate_state == "IDLE":
            for (t, r, b, l) in self.last_face_locs:
                cv2.rectangle(frame, (l, t), (r, b), (255, 255, 255), 2)

        # Display Image
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # Dynamic resizing for UI with debouncing
        video_width, video_height = self._get_debounced_video_size()
        ctk_img = ctk.CTkImage(img, size=(video_width, video_height))

        self.video_frame.configure(image=ctk_img, text="")
        self.video_frame.image = ctk_img

        self.after(UPDATE_LOOP_DELAY_MS, self.update_loop)

    def destroy(self) -> None:
        """Clean up resources before destroying the window."""
        logger.info("Cleaning up resources...")

        # Release camera
        if self.cap is not None:
            try:
                self.cap.release()
                logger.info("Camera released")
            except Exception as e:
                logger.error(f"Error releasing camera: {e}")

        # Shutdown thread pool
        try:
            self.executor.shutdown(wait=False)
            logger.info("Thread pool shut down")
        except Exception as e:
            logger.error(f"Error shutting down thread pool: {e}")

        super().destroy()


if __name__ == "__main__":
    app = SmartGateClient()
    app.mainloop()