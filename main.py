import sys
import time
import threading
import platform
import subprocess
import os
from collections import deque
from typing import List, Tuple, Optional

import cv2
import numpy as np
try:
    import pyvirtualcam
    from pyvirtualcam import PixelFormat
    PYVIRTUALCAM_AVAILABLE = True
except ImportError:
    PYVIRTUALCAM_AVAILABLE = False
    print("[Warning] pyvirtualcam not available, using fallback mode")

from PyQt6.QtCore import Qt, QTimer, QSize
from PyQt6.QtWidgets import (
    QApplication, QWidget, QPushButton, QHBoxLayout, QVBoxLayout,
    QLabel, QComboBox, QMessageBox, QSpinBox, QCheckBox
)

# -------------------------------
# Platform Detection
# -------------------------------
def is_apple_silicon():
    """Check if running on Apple Silicon (M1/M2/M3)"""
    if platform.system() != "Darwin":
        return False
    try:
        result = subprocess.run(['uname', '-m'], capture_output=True, text=True)
        return result.stdout.strip() == "arm64"
    except:
        return False

def check_obs_virtual_camera():
    """Check if OBS Virtual Camera is available"""
    if platform.system() != "Darwin":
        return False
    try:
        # Check for OBS app
        obs_path = "/Applications/OBS.app"
        if not os.path.exists(obs_path):
            return False
        
        # Try to find virtual camera device
        result = subprocess.run(['system_profiler', 'SPCameraDataType'], 
                              capture_output=True, text=True, timeout=10)
        return "OBS Virtual Camera" in result.stdout
    except:
        return False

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
# Fallback Video Output for M1 Macs
# -------------------------------
class FallbackVideoOutput:
    """Fallback video output that saves frames to a temporary file or displays in a window"""
    
    def __init__(self, width: int, height: int, fps: int):
        self.width = width
        self.height = height
        self.fps = fps
        self.device = "Fallback Display"
        self.temp_video_file = "/tmp/loopback_output.mp4"
        self.fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = None
        self.frame_count = 0
        self.window_created = False
        self.display_enabled = True
        
    def __enter__(self):
        print(f"[Fallback] Starting video output: {self.width}x{self.height}@{self.fps}")
        # Try to create window - disable display if it fails
        try:
            cv2.namedWindow("Loopback Output", cv2.WINDOW_AUTOSIZE)
            self.window_created = True
            print(f"[Fallback] Display window created successfully")
        except Exception as e:
            print(f"[Fallback] Failed to create display window: {e}")
            print(f"[Fallback] Continuing with file output only")
            self.display_enabled = False
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.writer:
            self.writer.release()
        if self.window_created:
            try:
                cv2.destroyWindow("Loopback Output")
            except:
                pass
        
    def send(self, frame):
        """Send frame to fallback output"""
        if frame is None or frame.size == 0:
            print(f"[Fallback] Warning: Received invalid frame")
            return
            
        # Ensure frame is in correct format (BGR, uint8, 3 channels)
        try:
            if len(frame.shape) != 3 or frame.shape[2] != 3:
                print(f"[Fallback] Warning: Frame has wrong shape {frame.shape}")
                return
                
            if frame.dtype != np.uint8:
                frame = frame.astype(np.uint8)
                
            # Ensure frame is correct size
            if frame.shape[:2] != (self.height, self.width):
                frame = cv2.resize(frame, (self.width, self.height))
        except Exception as e:
            print(f"[Fallback] Error processing frame: {e}")
            return
        
        # Display in window (with error handling)
        if self.display_enabled and self.window_created:
            try:
                cv2.imshow("Loopback Output", frame)
                cv2.waitKey(1)
            except Exception as e:
                print(f"[Fallback] Display error: {e}")
                print(f"[Fallback] Disabling display, continuing with file output")
                self.display_enabled = False
        
        # Save to temp file (rotating every 1000 frames to avoid huge files)
        try:
            if self.frame_count % 1000 == 0:
                if self.writer:
                    self.writer.release()
                self.writer = cv2.VideoWriter(
                    f"{self.temp_video_file}_{self.frame_count//1000}.mp4",
                    self.fourcc, self.fps, (self.width, self.height)
                )
            
            if self.writer and self.writer.isOpened():
                self.writer.write(frame)
        except Exception as e:
            print(f"[Fallback] File writing error: {e}")
        
        self.frame_count += 1
        
    def sleep_until_next_frame(self):
        """Sleep for the appropriate time to maintain FPS"""
        time.sleep(1.0 / self.fps)

# -------------------------------
# Capture & Virtual Cam Service
# -------------------------------
class CaptureService(threading.Thread):
    def __init__(self, force_fallback=False):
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
        self.preset_index = 0  # New: class member to preserve across restarts

        # Virtual cam config
        # Initialize once based on the first selected camera properties.
        w, h, fps = (1280, 720, 30.0)
        available = []  # Probe available cameras
        try:
            available = list_camera_indices()
            if available:
                self.source_index = available[0]  # Set to first available
                w, h, fps = get_camera_props(self.source_index)
            else:
                self.source_index = -1  # Flag for no camera
        except Exception:
            self.source_index = -1

        self.vcam_width = int(w)
        self.vcam_height = int(h)
        self.vcam_fps = int(max(1, min(int(fps or 30), 60)))

        self.restart_required = False  # New: flag for restarting vcam
        
        # Check platform capabilities
        self.is_m1 = is_apple_silicon()
        self.has_obs = check_obs_virtual_camera()
        
        # Initially try pyvirtualcam if available and not M1, otherwise use fallback
        self.use_fallback = force_fallback or self.is_m1 or not PYVIRTUALCAM_AVAILABLE
        self.pyvirtualcam_failed = False  # Track if pyvirtualcam fails at runtime
        
        if self.use_fallback:
            print(f"[Platform] Using fallback mode (M1: {self.is_m1}, pyvirtualcam: {PYVIRTUALCAM_AVAILABLE})")
        else:
            print(f"[Platform] Will attempt pyvirtualcam mode")
            
        print(f"[Platform] OBS detected: {self.has_obs}")

        # Live capture handle
        self.cap: Optional[cv2.VideoCapture] = None
        if self.source_index >= 0:  # Only attempt if valid index
            try:
                self._open_capture(self.source_index)
            except Exception:
                self.cap = None  # Handle failure gracefully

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
            if self.source_index != index:
                self.source_index = index
                try:
                    new_w, new_h, new_fps = get_camera_props(index)
                    new_fps = max(1, min(int(new_fps or 30), 60))
                    if (int(new_w) != self.vcam_width or int(new_h) != self.vcam_height or new_fps != self.vcam_fps):
                        self.vcam_width = int(new_w)
                        self.vcam_height = int(new_h)
                        self.vcam_fps = new_fps
                        self.restart_required = True
                except Exception:
                    pass
                self._open_capture(index)

    def set_mode(self, mode: str):
        with self.lock:
            if mode == "preset" and self.recording:  # New: auto-stop recording if switching to preset
                self.recording = False
                self.preset_frames = list(self.record_buffer)
            self.mode = mode

    def start_recording(self):
        with self.lock:
            self.recording = True
            self.record_buffer.clear()
            print(f"[Recording] Started recording (buffer cleared)")

    def stop_and_finalize_recording(self):
        with self.lock:
            self.recording = False
            # Finalize preset
            self.preset_frames = list(self.record_buffer)
            print(f"[Recording] Stopped recording (captured {len(self.preset_frames)} frames)")
            
            # Debug: Save first frame of preset for inspection
            if self.preset_frames:
                try:
                    first_frame = self.preset_frames[0]
                    debug_path = "/tmp/loopback_debug_first_frame.jpg"
                    cv2.imwrite(debug_path, first_frame)
                    print(f"[Recording] Debug: First frame saved to {debug_path}")
                    print(f"[Recording] Frame shape: {first_frame.shape}, dtype: {first_frame.dtype}")
                except Exception as e:
                    print(f"[Recording] Debug save failed: {e}")

    def clear_preset(self):
        with self.lock:
            self.preset_frames = []
            self.preset_index = 0 # Reset preset index when clearing

    def resize_to_vcam(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if (w, h) != (self.vcam_width, self.vcam_height):
            return cv2.resize(frame, (self.vcam_width, self.vcam_height), interpolation=cv2.INTER_AREA)
        return frame

    def run(self):
        while not self.stop_event.is_set():
            with self.lock:
                w = self.vcam_width
                h = self.vcam_height
                fps = self.vcam_fps

            try:
                # Choose output method based on platform capabilities
                if self.use_fallback or self.pyvirtualcam_failed:
                    cam = FallbackVideoOutput(width=w, height=h, fps=fps)
                elif PYVIRTUALCAM_AVAILABLE:
                    try:
                        cam = pyvirtualcam.Camera(width=w, height=h, fps=fps, fmt=PixelFormat.BGR)
                    except Exception as e:
                        print(f"[Platform] pyvirtualcam failed: {e}")
                        print(f"[Platform] Switching to fallback mode")
                        self.pyvirtualcam_failed = True
                        cam = FallbackVideoOutput(width=w, height=h, fps=fps)
                else:
                    raise RuntimeError("No virtual camera backend available")
                
                with cam:
                    print(f"[Loopback] Output device: {cam.device} ({w}x{h}@{fps})")

                    while not self.stop_event.is_set():
                        with self.lock:
                            if self.restart_required:
                                self.restart_required = False
                                break  # Exit inner loop to restart with new params

                            mode = self.mode
                            recording = self.recording

                        if mode == "live":
                            # Grab from live camera
                            if self.source_index < 0 or not self.cap or not self.cap.isOpened():
                                # Attempt reopen if we have a valid source
                                if self.source_index >= 0:
                                    try:
                                        self._open_capture(self.source_index)
                                    except Exception as e:
                                        pass
                                
                                # Fallback to black frame
                                frame = np.zeros((h, w, 3), dtype=np.uint8)
                                if self.source_index < 0:
                                    msg = "No camera selected"
                                else:
                                    msg = f"Camera {self.source_index} unavailable"
                                cv2.putText(frame, msg, (50, 80),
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
                                frame = np.zeros((h, w, 3), dtype=np.uint8)
                                if self.source_index < 0:
                                    msg = "No camera selected"
                                else:
                                    msg = f"Camera {self.source_index} unavailable"
                                cv2.putText(frame, msg, (50, 80),
                                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                            else:
                                # Resize to vcam
                                frame = self.resize_to_vcam(frame)
                            
                            # Ensure frame is the right size regardless of source
                            if frame.shape[:2] != (h, w):
                                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)

                            # If recording, append (cap to max size) - moved outside else block
                            if recording:
                                self.record_buffer.append(frame.copy())
                                if len(self.record_buffer) > self.max_preset_frames:
                                    self.record_buffer.popleft()
                                # Debug: Print every 30 frames (about 1 second at 30fps)
                                if len(self.record_buffer) % 30 == 0:
                                    print(f"[Recording] Captured {len(self.record_buffer)} frames")

                            # Overlay LIVE tag (after recording to not record the overlay)
                            if ok and frame is not None:
                                cv2.putText(frame, "LIVE", (20, 40),
                                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

                            cam.send(frame)
                            cam.sleep_until_next_frame()

                        else:  # preset
                            with self.lock:
                                pframes = self.preset_frames[:]  # Create a copy to avoid lock issues

                            if not pframes:
                                # No preset yet -> show notice
                                frame = np.zeros((h, w, 3), dtype=np.uint8)
                                cv2.putText(frame, "No preset recorded", (50, 80),
                                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                                cam.send(frame)
                                cam.sleep_until_next_frame()
                                continue

                            # Loop preset frames
                            try:
                                frame_idx = self.preset_index % len(pframes)
                                frame = pframes[frame_idx].copy()
                                
                                # Debug: print every 30 frames (about once per second)
                                if self.preset_index % 30 == 0:
                                    print(f"[Preset] Playing frame {frame_idx+1}/{len(pframes)} (loop {self.preset_index // len(pframes) + 1})")
                                
                                frame = self.resize_to_vcam(frame)
                                cv2.putText(frame, "PRESET", (20, 40),
                                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                                cam.send(frame)
                                cam.sleep_until_next_frame()
                                self.preset_index += 1
                            except Exception as e:
                                print(f"[Preset] Error playing frame {self.preset_index}: {e}")
                                # Send error frame instead
                                frame = np.zeros((h, w, 3), dtype=np.uint8)
                                cv2.putText(frame, "Preset playback error", (50, 80),
                                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                                cam.send(frame)
                                cam.sleep_until_next_frame()
                                self.preset_index += 1

            except Exception as e:
                print(f"[Loopback] Virtual camera error: {e}")
                time.sleep(1)  # Wait before retrying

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
        
        # Set initial mode styling
        self.set_mode("live")
        
        # Show platform info
        self.show_platform_info()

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
        
        # Update button states
        if mode == "live":
            self.live_btn.setStyleSheet("background-color: #4CAF50; color: white;")
            self.preset_btn.setStyleSheet("")
            self.record_btn.setEnabled(True)
        else:  # preset
            self.live_btn.setStyleSheet("")
            self.preset_btn.setStyleSheet("background-color: #2196F3; color: white;")
            self.record_btn.setEnabled(False)
            # Reset recording button if it was in recording state
            if self.service.recording:
                self.service.stop_and_finalize_recording()
                self.record_btn.setText("● Rec")
        
        self.info_label.setText(f"Mode: {mode.upper()}")

    def toggle_recording(self):
        if self.service.mode != "live":
            QMessageBox.warning(self, "Recording Error", "Can only record in LIVE mode.")
            return

        if not self.service.recording:
            # Set max frames based on limit if checked
            if self.limit_checkbox.isChecked():
                seconds = int(self.limit_spin.value())
                self.service.max_preset_frames = int(self.service.vcam_fps * seconds)
            else:
                self.service.max_preset_frames = int(self.service.vcam_fps * 120)  # default 120s

            self.service.start_recording()
            self.record_btn.setText("■ Stop")
            self.record_btn.setStyleSheet("background-color: #f44336; color: white;")
            self.info_label.setText("Recording preset...")
        else:
            self.service.stop_and_finalize_recording()
            self.record_btn.setText("● Rec")
            self.record_btn.setStyleSheet("")
            if self.service.preset_frames:
                self.info_label.setText(f"Preset saved ({len(self.service.preset_frames)} frames). Switch to PRESET to play.")
            else:
                self.info_label.setText("No frames recorded.")

    def clear_preset(self):
        if self.service.preset_frames:
            reply = QMessageBox.question(self, "Clear Preset", 
                                       f"Are you sure you want to clear the preset with {len(self.service.preset_frames)} frames?",
                                       QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if reply == QMessageBox.StandardButton.Yes:
                self.service.clear_preset()
                self.info_label.setText("Preset cleared.")
        else:
            self.info_label.setText("No preset to clear.")

    def show_platform_info(self):
        """Show platform-specific information to the user"""
        if self.service.use_fallback or self.service.pyvirtualcam_failed:
            msg = QMessageBox(self)
            msg.setIcon(QMessageBox.Icon.Information)
            
            if self.service.is_m1:
                msg.setWindowTitle("M1 Mac Detected")
                msg.setText("M1 Mac detected - Using fallback mode")
                reason = "M1 Mac compatibility"
            elif self.service.pyvirtualcam_failed:
                msg.setWindowTitle("Virtual Camera Failed")
                msg.setText("pyvirtualcam failed - Using fallback mode")
                reason = "pyvirtualcam error"
            else:
                msg.setWindowTitle("Fallback Mode")
                msg.setText("Using fallback mode")
                reason = "No virtual camera available"
            
            info_text = f"Reason: {reason}\n\n"
            info_text += "Output methods:\n"
            info_text += "• Live preview window\n"
            info_text += "• Video files saved to /tmp/\n\n"
            
            if not self.service.has_obs:
                info_text += "For virtual camera support:\n"
                info_text += "1. Install OBS Studio\n"
                info_text += "2. Enable Virtual Camera in OBS\n"
                info_text += "3. Restart this application\n\n"
            else:
                info_text += "OBS detected but pyvirtualcam compatibility issues.\n"
                info_text += "This is common on M1 Macs.\n\n"
            
            info_text += "Fallback mode works perfectly for recording and playback!"
            
            msg.setDetailedText(info_text)
            msg.exec()

    def update_status(self):
        mode = self.service.mode
        rec = self.service.recording
        nframes = len(self.service.record_buffer) if rec else len(self.service.preset_frames)
        
        if self.service.use_fallback or self.service.pyvirtualcam_failed:
            if self.service.pyvirtualcam_failed:
                output_type = "Fallback (pyvirtualcam failed)"
            else:
                output_type = "Fallback (M1 mode)"
        else:
            output_type = "Virtual Camera"
        
        if rec:
            self.info_label.setText(f"Recording... frames: {nframes}")
        else:
            self.info_label.setText(f"Mode: {mode.upper()} | Preset frames: {nframes} | Output: {output_type} ({self.service.vcam_width}x{self.service.vcam_height}@{self.service.vcam_fps})")

def main():
    app = QApplication(sys.argv)
    
    # Check for fallback mode command line argument
    force_fallback = "--fallback" in sys.argv or "--no-virtual-camera" in sys.argv
    if force_fallback:
        print("[Override] Forcing fallback mode via command line argument")

    # Start capture service
    service = CaptureService(force_fallback=force_fallback)
    service.start()

    # Overlay bar
    bar = OverlayBar(service)
    bar.setFixedWidth(860)
    bar.show()

    # Clean shutdown
    def on_about_to_quit():
        service.stop_event.set()
        service.join(timeout=2.0)
        # Clean up OpenCV windows
        cv2.destroyAllWindows()

    app.aboutToQuit.connect(on_about_to_quit)
    sys.exit(app.exec())

if __name__ == "__main__":
    main()