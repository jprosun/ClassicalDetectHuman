import cv2
import numpy as np


def segment_manual(gray_blur, thresh_value: int = 127):
    """
    Phân đoạn bằng ngưỡng cố định (manual threshold).
    """
    thresh_value = int(np.clip(thresh_value, 0, 255))
    _, th = cv2.threshold(
        gray_blur,
        thresh_value,
        255,
        cv2.THRESH_BINARY
    )
    return th
