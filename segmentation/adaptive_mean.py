import cv2
import numpy as np


def segment_adaptive_mean(gray_blur, block_size: int = 21, C: int = 5):
    """
    Phân đoạn bằng Adaptive Mean Threshold.

    block_size: kích thước vùng lân cận (odd >=3)
    C: hằng số trừ đi trong công thức ngưỡng.
    """
    block_size = max(3, int(block_size))
    if block_size % 2 == 0:
        block_size += 1

    th = cv2.adaptiveThreshold(
        gray_blur,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        block_size,
        C
    )
    return th
