"""Face detection with the MediaPipe Tasks API."""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

MODEL_PATH = "models/blaze_face_short_range.tflite"


def create_detector(model_path=MODEL_PATH, min_confidence=0.5):
    """Build a FaceDetector from the .tflite model."""
    if not os.path.exists(model_path):                       # TODO 1
        raise FileNotFoundError(f"Model file not found: {model_path}")
    options = vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        min_detection_confidence=min_confidence,
    )
    return vision.FaceDetector.create_from_options(options)


def detect_faces(detector, img_bgr):
    """Return a list of (x, y, w, h, score) tuples, in pixels."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)           # TODO 2
    mp_image = mp.Image(                                     # TODO 3
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(rgb),
    )
    result = detector.detect(mp_image)                       # TODO 4

    faces = []
    for det in result.detections:                            # TODO 5
        bb = det.bounding_box
        score = det.categories[0].score
        faces.append((bb.origin_x, bb.origin_y, bb.width, bb.height, score))
    return faces                                             # empty list = no face



def draw_boxes(img_bgr, faces):
    """Return a copy of the image with a rectangle and score on each face."""
    out = img_bgr.copy()
    for (x, y, w, h, score) in faces:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)          # TODO 6
        cv2.putText(out, f"{score:.2f}", (x, max(y - 8, 15)),cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)               # TODO 7
        print((w*h)/(img.shape[0]*img.shape[1]))
    return out


if __name__ == "__main__":
    img = cv2.imread("outputs/frames/frame_00080.jpg")   # change to your frame
    detector = create_detector()
    faces = detect_faces(detector, img)
    print(f"Found {len(faces)} face(s):", faces)

    annotated = draw_boxes(img, faces)
    os.makedirs("outputs/annotated", exist_ok=True)
    cv2.imwrite("outputs/annotated/test_annotated.jpg", annotated)
    plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    plt.title(f"{len(faces)} face(s) detected")
    plt.axis("off")
    plt.show()
