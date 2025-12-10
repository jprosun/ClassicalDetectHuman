import cv2
import numpy as np


def segment_otsu(gray_blur):
    """
    Phân đoạn bằng Otsu threshold.
    Trả về mask nhị phân (0/255), chưa morphology.
    """
    _, th = cv2.threshold(
        gray_blur, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return th
