# Loopback

A virtual camera application that captures video from a physical camera and provides live streaming or preset playback functionality.

## Features

- **Live Mode**: Stream real-time video from your camera to a virtual camera device
- **Preset Mode**: Record and playback pre-recorded video sequences
- **Recording**: Capture video sequences with configurable duration limits
- **Virtual Camera Output**: Creates a virtual camera that other applications can use
- **Real-time Controls**: Switch between modes and control recording on-the-fly

## Requirements

- Python 3.12+
- Physical camera/webcam
- Operating system support for virtual cameras

## Dependencies

- `numpy` - Array processing for video frames
- `opencv-python` - Camera capture and video processing
- `pyqt6` - GUI framework for the control interface
- `pyvirtualcam` - Virtual camera creation and management

## Installation

1. Clone this repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   Or if using the project directly:
   ```bash
   pip install numpy opencv-python pyqt6 pyvirtualcam
   ```

## Usage

Run the application:


#   Usecase
This is a loopback camera and you can use it to run playbacks and so on. (No one will use this to cheat anyways)

# Twist
With Apple tricky system, currently testing the use of OBS Virtual Camera since that's fully trusted. A way around this is to write a camera extension using CoreMedia as shared in the WWDC22, but this would ruin my current fun as I would need to change ecosystem or have to find a way around joining Python and Swift.

# Improvement
Coming soon