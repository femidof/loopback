import sys
import time
import threading
import platform
from collections import deque
from typing import List, Tuple, Optional

import cv2
import numpy as np
import pyvirtualcam
from pyvirtualcam import PixelFormat

from PyQt6.QtCore import Qt, QTimer, QSize
from PyQt6.QtWidgets import (
    QApplication, QWidget, QPushButton, QHBoxLayout, QVBoxLayout,
    QLabel, QComboBox, QMessageBox, QSpinBox, QCheckBox
)

# -------------------------------
# Utility: enumerate cameras
# -------------------------------
def list_camera_indices(max_tests: int = 10) -> List[int]:
    """Probe camera indices 0..max_tests-1 and return those that can be opened."""
    available = []
    for i in range(max_tests):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            # Try to read a frame to confirm
            ok, _ = cap.read()
            if ok:
                available.append(i)
            cap.release()
    return available

def get_camera_props(index: int) -> Tuple[int, int, float]:
    """Return (width, height, fps) for a camera index (best-effort)."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {index}")
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return width, height, fps

# -------------------------------
# Capture & Virtual Cam Service
# -------------------------------
class CaptureService(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop_event = threading.Event()

        # Shared state
        self.mode = "live"  # "live" or "preset"
        self.source_index = 0
        self.lock = threading.Lock()

        # Recording & Preset
        self.recording = False
        self.record_buffer = deque()  # type: deque[np.ndarray]
        self.max_preset_frames = 30 * 120  # up to 120 seconds at 30 fps by default
        self.preset_frames: List[np.ndarray] = []
        self.preset_size: Optional[Tuple[int, int]] = None  # (w, h)

        # Virtual cam config
        # Initialize once based on the first selected camera properties.
        w, h, fps = (1280, 720, 30.0)
        try:
            if list_camera_indices():
                w, h, fps = get_camera_props(list_camera_indices()[0])
        except Exception:
            pass
        self.vcam_width = int(w)
        self.vcam_height = int(h)
        self.vcam_fps = int(max(1, min(int(fps or 30), 60)))

        # Live capture handle
        self.cap: Optional[cv2.VideoCapture] = None
        self._open_capture(self.source_index)

    def _open_capture(self, index: int):
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
        # On Windows, CAP_DSHOW can reduce startup time; otherwise default is fine.
        if platform.system() == "Windows":
            self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {index}")

    def set_source(self, index: int):
        with self.lock:
            self.source_index = index
            self._open_capture(index)

    def set_mode(self, mode: str):
        with self.lock:
            self.mode = mode

    def start_recording(self):
        with self.lock:
            self.recording = True
            self.record_buffer.clear()

    def stop_and_finalize_recording(self):
        with self.lock:
            self.recording = False
            # Finalize preset
            self.preset_frames = list(self.record_buffer)
            if self.preset_frames:
                h, w = self.preset_frames[0].shape[:2]
                self.preset_size = (w, h)
            else:
                self.preset_size = None

    def clear_preset(self):
        with self.lock:
            self.preset_frames = []
            self.preset_size = None

    def resize_to_vcam(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if (w, h) != (self.vcam_width, self.vcam_height):
            return cv2.resize(frame, (self.vcam_width, self.vcam_height), interpolation=cv2.INTER_AREA)
        return frame

    def run(self):
        # Virtual camera context
        with pyvirtualcam.Camera(width=self.vcam_width, height=self.vcam_height, fps=self.vcam_fps, fmt=PixelFormat.BGR) as cam:
            print(f"[Loopback] Virtual camera device: {cam.device} ({self.vcam_width}x{self.vcam_height}@{self.vcam_fps})")
            preset_index = 0

            while not self.stop_event.is_set():
                with self.lock:
                    mode = self.mode
                    recording = self.recording

                if mode == "live":
                    # Grab from live camera
                    if not self.cap or not self.cap.isOpened():
                        # Attempt reopen
                        try:
                            self._open_capture(self.source_index)
                        except Exception as e:
                            # Fallback to black frame
                            frame = np.zeros((self.vcam_height, self.vcam_width, 3), dtype=np.uint8)
                            cv2.putText(frame, f"Camera {self.source_index} unavailable", (50, 80),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                            cam.send(frame)
                            cam.sleep_until_next_frame()
                            continue

                    ok, frame = self.cap.read()
                    if not ok or frame is None:
                        # Try a quick reopen & continue
                        try:
                            self._open_capture(self.source_index)
                            ok, frame = self.cap.read()
                        except Exception:
                            ok = False
                    if not ok or frame is None:
                        frame = np.zeros((self.vcam_height, self.vcam_width, 3), dtype=np.uint8)
                        cv2.putText(frame, "No frame from camera", (50, 80),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    else:
                        # Resize to vcam
                        frame = self.resize_to_vcam(frame)

                        # If recording, append (cap to max size)
                        if recording:
                            self.record_buffer.append(frame.copy())
                            if len(self.record_buffer) > self.max_preset_frames:
                                self.record_buffer.popleft()

                        # Overlay LIVE tag
                        cv2.putText(frame, "LIVE", (20, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

                    cam.send(frame)
                    cam.sleep_until_next_frame()

                else:  # preset
                    with self.lock:
                        pframes = self.preset_frames

                    if not pframes:
                        # No preset yet -> show notice
                        frame = np.zeros((self.vcam_height, self.vcam_width, 3), dtype=np.uint8)
                        cv2.putText(frame, "No preset recorded", (50, 80),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                        cam.send(frame)
                        cam.sleep_until_next_frame()
                        continue

                    # Loop preset frames
                    frame = pframes[preset_index % len(pframes)]
                    frame = self.resize_to_vcam(frame)
                    cv2.putText(frame, "PRESET", (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                    cam.send(frame)
                    cam.sleep_until_next_frame()
                    preset_index += 1

        # Cleanup
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass

# -------------------------------
# GUI Overlay Bar
# -------------------------------
class OverlayBar(QWidget):
    def __init__(self, service: CaptureService):
        super().__init__()
        self.service = service

        self.setWindowTitle("Loopback Control")
        self.setFixedHeight(100)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)

        # Widgets
        self.info_label = QLabel("Loopback: initializing...")
        self.source_combo = QComboBox()
        self.refresh_btn = QPushButton("Refresh")
        self.live_btn = QPushButton("Live")
        self.preset_btn = QPushButton("Preset")
        self.record_btn = QPushButton("● Rec")
        self.clear_btn = QPushButton("Clear Preset")

        self.limit_checkbox = QCheckBox("Limit preset seconds")
        self.limit_spin = QSpinBox()
        self.limit_spin.setRange(1, 600)
        self.limit_spin.setValue(120)

        # Layout
        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("Source:"))
        top_row.addWidget(self.source_combo)
        top_row.addWidget(self.refresh_btn)
        top_row.addWidget(self.live_btn)
        top_row.addWidget(self.preset_btn)
        top_row.addWidget(self.record_btn)
        top_row.addWidget(self.clear_btn)
        top_row.addWidget(self.limit_checkbox)
        top_row.addWidget(self.limit_spin)
        top_row.addStretch(1)

        root = QVBoxLayout()
        root.addLayout(top_row)
        root.addWidget(self.info_label)
        self.setLayout(root)

        # Signals
        self.refresh_btn.clicked.connect(self.populate_sources)
        self.source_combo.currentIndexChanged.connect(self.change_source)
        self.live_btn.clicked.connect(lambda: self.set_mode("live"))
        self.preset_btn.clicked.connect(lambda: self.set_mode("preset"))
        self.record_btn.clicked.connect(self.toggle_recording)
        self.clear_btn.clicked.connect(self.clear_preset)

        # Timer to update status
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_status)
        self.timer.start(500)

        # Initialize sources
        self.populate_sources()

    def populate_sources(self):
        inds = list_camera_indices(12)
        current = self.source_combo.currentData() if self.source_combo.count() else None

        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        for i in inds:
            self.source_combo.addItem(f"Camera {i}", i)
        self.source_combo.blockSignals(False)

        if inds:
            # Restore previous selection if possible
            if current in inds:
                idx = inds.index(current)
                self.source_combo.setCurrentIndex(idx)
            else:
                self.source_combo.setCurrentIndex(0)
            self.change_source(self.source_combo.currentIndex())
        else:
            QMessageBox.warning(self, "No Cameras", "No camera devices were detected.")
            self.info_label.setText("No cameras found. Connect a camera and click Refresh.")

    def change_source(self, _):
        data = self.source_combo.currentData()
        if data is None:
            return
        try:
            self.service.set_source(int(data))
            self.info_label.setText(f"Switched to camera {data}")
        except Exception as e:
            QMessageBox.critical(self, "Camera Error", str(e))

    def set_mode(self, mode: str):
        self.service.set_mode(mode)
        self.info_label.setText(f"Mode: {mode.upper()}")

    def toggle_recording(self):
        if not self.service.recording:
            # Set max frames based on limit if checked
            if self.limit_checkbox.isChecked():
                seconds = int(self.limit_spin.value())
                self.service.max_preset_frames = int(self.service.vcam_fps * seconds)
            else:
                self.service.max_preset_frames = int(self.service.vcam_fps * 120)  # default 120s

            self.service.start_recording()
            self.record_btn.setText("■ Stop")
            self.info_label.setText("Recording preset...")
        else:
            self.service.stop_and_finalize_recording()
            self.record_btn.setText("● Rec")
            if self.service.preset_frames:
                self.info_label.setText(f"Preset saved ({len(self.service.preset_frames)} frames). Switch to PRESET to play.")
            else:
                self.info_label.setText("No frames recorded.")

    def clear_preset(self):
        self.service.clear_preset()
        self.info_label.setText("Preset cleared.")

    def update_status(self):
        mode = self.service.mode
        rec = self.service.recording
        nframes = len(self.service.record_buffer) if rec else len(self.service.preset_frames)
        if rec:
            self.info_label.setText(f"Recording... frames: {nframes}")
        else:
            self.info_label.setText(f"Mode: {mode.upper()} | Preset frames: {nframes} | vCam: {self.service.vcam_width}x{self.service.vcam_height}@{self.service.vcam_fps}")

def main():
    app = QApplication(sys.argv)

    # Start capture service
    service = CaptureService()
    service.start()

    # Overlay bar
    bar = OverlayBar(service)
    bar.setFixedWidth(860)
    bar.show()

    # Clean shutdown
    def on_about_to_quit():
        service.stop_event.set()
        service.join(timeout=2.0)

    app.aboutToQuit.connect(on_about_to_quit)
    sys.exit(app.exec())

if __name__ == "__main__":
    main()