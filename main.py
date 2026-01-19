"""Main entry point for person detection in video."""

import argparse
import sys
from pathlib import Path
import cv2
from src.detector import PersonDetector, VideoProcessor


def process_video(input_path: str, output_path: str, model_path: str = "yolov8n.pt") -> None:
    """
    Process video file to detect and draw bounding boxes around people.

    Args:
        input_path: Path to input video file.
        output_path: Path to save processed video file.
        model_path: Path to YOLO model weights file.
    """
    # Initialize detector
    print("Loading YOLO model...")
    detector = PersonDetector(model_path=model_path)
    print("Model loaded successfully.")

    # Initialize video processor
    processor = VideoProcessor(detector)

    # Read video
    print(f"Reading video from: {input_path}")
    cap, properties = processor.read_video(input_path)
    print(f"Video properties: {properties['width']}x{properties['height']}, "
          f"{properties['fps']} FPS, {properties['total_frames']} frames")

    # Process frames
    print("Processing frames...")
    processed_frames = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect people in frame
        detections = detector.detect(frame)

        # Draw detections on frame
        processed_frame = processor.draw_detections(frame, detections)

        processed_frames.append(processed_frame)
        frame_count += 1

        # Progress indicator
        if frame_count % 10 == 0:
            print(f"Processed {frame_count}/{properties['total_frames']} frames...")

    cap.release()
    print(f"Finished processing {frame_count} frames.")

    # Save processed video
    print(f"Saving processed video to: {output_path}")
    processor.save_video(output_path, properties, processed_frames)
    print("Video saved successfully.")


def main():
    """Main function to parse arguments and run video processing."""
    parser = argparse.ArgumentParser(
        description="Detect people in video and draw bounding boxes"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input video file"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to output video file"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Path to YOLO model weights file (default: yolov8n.pt)"
    )

    args = parser.parse_args()

    # Validate input file exists
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    # Create output directory if it doesn't exist
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        process_video(str(input_path), str(output_path), args.model)
    except Exception as e:
        print(f"Error processing video: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

