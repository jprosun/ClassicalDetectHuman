import cv2
import numpy as np


def preprocess_gray(
    bgr_img,
    blur_method: str = "gaussian",
    blur_ksize: int = 5
):
    """
    Chuyển ảnh sang grayscale + lọc nhiễu đơn giản.

    blur_method: "gaussian", "median", "none"
    blur_ksize: kích thước kernel (sẽ tự ép thành số lẻ >=3)
    """
    # Nếu đã là ảnh đơn kênh thì dùng trực tiếp
    if len(bgr_img.shape) == 2 or bgr_img.shape[2] == 1:
        gray = bgr_img
    else:
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

    # ép blur_ksize thành số lẻ >= 3
    blur_ksize = max(3, int(blur_ksize))
    if blur_ksize % 2 == 0:
        blur_ksize += 1

    if blur_method == "gaussian":
        gray_blur = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    elif blur_method == "median":
        gray_blur = cv2.medianBlur(gray, blur_ksize)
    else:
        gray_blur = gray

    return gray_blur
