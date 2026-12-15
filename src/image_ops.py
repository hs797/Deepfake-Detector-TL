"""Image operations for deepfake detection."""
import cv2
import numpy as np
from typing import Tuple, Optional


def load_image(path: str) -> np.ndarray:
    """Load an image from disk."""
    return cv2.imread(path)


def resize_image(image: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """Resize an image by a scale factor."""
    height, width = image.shape[:2]
    new_height, new_width = int(height * scale), int(width * scale)
    return cv2.resize(image, (new_width, new_height))


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an image to grayscale."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize image pixel values to [0, 1] range."""
    return image.astype(np.float32) / 255.0


def apply_blur(image: np.ndarray, kernel_size: Tuple[int, int] = (15, 15)) -> np.ndarray:
    """Apply Gaussian blur to an image."""
    return cv2.GaussianBlur(image, kernel_size, 0)