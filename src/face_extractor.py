"""Face extraction utilities for deepfake detection."""
import cv2
import os
import numpy as np
from typing import List, Optional, Tuple
import mediapipe as mp


class FaceExtractor:
    """Extract faces from images and videos using MediaPipe."""

    def __init__(self, min_detection_confidence: float = 0.5):
        """Initialize the face extractor.

        Args:
            min_detection_confidence: Minimum confidence for face detection
        """
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_detector = self.mp_face_detection.FaceDetector(
            min_detection_confidence=min_detection_confidence
        )

    def extract_faces_from_image(
        self,
        image_path: str,
        output_dir: str,
        min_confidence: float = 0.5
    ) -> List[str]:
        """Extract faces from a single image.

        Args:
            image_path: Path to input image
            output_dir: Directory to save extracted faces
            min_confidence: Minimum confidence threshold

        Returns:
            List of paths to extracted face images
        """
        os.makedirs(output_dir, exist_ok=True)

        image = cv2.imread(image_path)
        if image is None:
            return []

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        detections = self.face_detector.detect(image_rgb)

        face_paths = []
        if detections.detections:
            for idx, detection in enumerate(detections.detections):
                bboxC = detection.location_data.relative_bounding_box
                ih, iw, _ = image.shape

                x = int(bboxC.xmin * iw)
                y = int(bboxC.ymin * ih)
                w = int(bboxC.width * iw)
                h = int(bboxC.height * ih)

                face_img = image[y:y+h, x:x+w]

                if face_img.size > 0:
                    face_path = os.path.join(
                        output_dir,
                        f"face_{idx:03d}_{os.path.basename(image_path)}"
                    )
                    cv2.imwrite(face_path, face_img)
                    face_paths.append(face_path)

        return face_paths

    def extract_faces_from_video(
        self,
        video_path: str,
        output_dir: str,
        frame_interval: int = 1
    ) -> List[str]:
        """Extract faces from a video by processing frames.

        Args:
            video_path: Path to input video
            output_dir: Directory to save extracted faces
            frame_interval: Process every N-th frame

        Returns:
            List of paths to extracted face images
        """
        os.makedirs(output_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        all_face_paths = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                detections = self.face_detector.detect(image_rgb)

                if detections.detections:
                    ih, iw, _ = frame.shape

                    for idx, detection in enumerate(detections.detections):
                        bboxC = detection.location_data.relative_bounding_box

                        x = int(bboxC.xmin * iw)
                        y = int(bboxC.ymin * ih)
                        w = int(bboxC.width * iw)
                        h = int(bboxC.height * ih)

                        face_img = frame[y:y+h, x:x+w]

                        if face_img.size > 0:
                            face_path = os.path.join(
                                output_dir,
                                f"face_{frame_idx:05d}_{idx:03d}.jpg"
                            )
                            cv2.imwrite(face_path, face_img)
                            all_face_paths.append(face_path)

            frame_idx += 1

        cap.release()
        return all_face_paths

    def __del__(self):
        """Clean up MediaPipe detector."""
        if hasattr(self, 'face_detector'):
            self.face_detector.close()