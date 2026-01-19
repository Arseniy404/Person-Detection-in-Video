"""Person detection module using YOLO."""

import cv2
import numpy as np
from typing import List, Tuple
from ultralytics import YOLO


class PersonDetector:
    """Detects people in video frames using YOLO model."""

    def __init__(self, model_path: str = "yolov8n.pt"):
        """
        Initialize the person detector.

        Args:
            model_path: Path to YOLO model weights file.
                       Default uses pretrained YOLOv8n from Ultralytics.
        """
        self.model = None
        self.model_path = model_path
        self._load_model()

    def _load_model(self) -> None:
        """Load the YOLO model from file or download if needed."""
        self.model = YOLO(self.model_path)

    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """
        Detect people in a single frame.

        Args:
            frame: Input frame as numpy array (BGR format).

        Returns:
            List of detections as tuples (x1, y1, x2, y2, confidence).
            Each tuple represents a bounding box and confidence score.
        """
        results = self.model(frame, verbose=False)
        detections = []

        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Check if detected class is "person" (class ID 0 in COCO dataset)
                if int(box.cls) == 0:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0].cpu().numpy())

                    detections.append((
                        int(x1),
                        int(y1),
                        int(x2),
                        int(y2),
                        confidence
                    ))

        return detections


class VideoProcessor:
    """Processes video files for person detection."""

    def __init__(self, detector: PersonDetector):
        """
        Initialize video processor.

        Args:
            detector: PersonDetector instance for detecting people.
        """
        self.detector = detector

    def read_video(self, video_path: str) -> Tuple[cv2.VideoCapture, dict]:
        """
        Open and read video file.

        Args:
            video_path: Path to input video file.

        Returns:
            Tuple of (VideoCapture object, video properties dictionary).
            Properties include: fps, width, height, total_frames.
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Error: Could not open video file {video_path}")

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        properties = {
            "fps": fps,
            "width": width,
            "height": height,
            "total_frames": total_frames
        }

        return cap, properties

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Tuple[int, int, int, int, float]]
    ) -> np.ndarray:
        """
        Draw bounding boxes and labels on frame.

        Args:
            frame: Input frame as numpy array (BGR format).
            detections: List of detections as tuples (x1, y1, x2, y2, confidence).

        Returns:
            Frame with drawn bounding boxes and labels.
        """
        output_frame = frame.copy()

        for x1, y1, x2, y2, confidence in detections:
            # Draw bounding box
            cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Prepare label text
            label = f"person {confidence:.2f}"

            # Calculate text size for background
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )

            # Draw label background
            cv2.rectangle(
                output_frame,
                (x1, y1 - text_height - baseline - 5),
                (x1 + text_width, y1),
                (0, 255, 0),
                -1
            )

            # Draw label text
            cv2.putText(
                output_frame,
                label,
                (x1, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )

        return output_frame

    def save_video(
        self,
        output_path: str,
        properties: dict,
        frames: List[np.ndarray]
    ) -> None:
        """
        Save processed frames to video file.

        Args:
            output_path: Path to output video file.
            properties: Video properties dictionary (fps, width, height).
            frames: List of processed frames as numpy arrays.
        """
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(
            output_path,
            fourcc,
            properties["fps"],
            (properties["width"], properties["height"])
        )

        for frame in frames:
            out.write(frame)

        out.release()

