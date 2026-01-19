# Person Detection in Video

A Python application for detecting people in video files using YOLO (You Only Look Once) object detection model.

## Features

- Detects people in video files
- Draws bounding boxes with class name ("person") and confidence score
- Saves processed video to disk

## Requirements

- Python 3.8+
- See `requirements.txt` for package dependencies

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python src/main.py --input data/crowd.mp4 --output output/detected_crowd.mp4
```

## Project Structure

```
.
├── data/           # Input video files
├── output/         # Output processed videos
├── src/            # Source code
│   ├── __init__.py
│   ├── main.py     # Main entry point
│   └── detector.py # Detection logic
├── requirements.txt
└── README.md
```

## Implementation Details

The implementation follows a modular approach:
- **Video Reading**: Uses OpenCV for video I/O
- **Model Loading**: Loads pretrained YOLOv8 model from Ultralytics
- **Inference**: Processes each frame through the model
- **Drawing**: Draws bounding boxes with labels and confidence scores
- **Video Saving**: Writes processed frames to output video file

