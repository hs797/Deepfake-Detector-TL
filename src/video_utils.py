"""Video utilities for deepfake detection."""
import cv2
import os
from typing import List, Optional
from .image_ops import resize_image


def extract_frames(
    video_path: str,
    output_dir: str,
    frame_interval: int = 1
) -> List[str]:
    """Extract frames from a video file.

    Args:
        video_path: Path to the video file
        output_dir: Directory to save extracted frames
        frame_interval: Extract every N-th frame

    Returns:
        List of paths to extracted frame files
    """
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    frame_paths = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            frame_path = os.path.join(output_dir, f"frame_{frame_idx:05d}.jpg")
            cv2.imwrite(frame_path, frame)
            frame_paths.append(frame_path)

        frame_idx += 1

    cap.release()
    return frame_paths


def get_video_properties(video_path: str) -> dict:
    """Get video properties like frame count, fps, resolution."""
    cap = cv2.VideoCapture(video_path)

    props = {
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "duration": 0.0
    }
    props["duration"] = props["frame_count"] / props["fps"] if props["fps"] > 0 else 0.0

    cap.release()
    return props