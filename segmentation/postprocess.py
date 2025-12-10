import cv2
import numpy as np


def auto_invert_by_intensity(mask, gray_ref, enable=True):
    """
    Tự động đảo mask nếu vùng trắng sáng hơn vùng đen
    (thường là background sáng, foreground tối).
    Nếu enable=False thì trả lại mask nguyên bản.
    """
    if not enable:
        return mask

    mask = mask.copy()
    if not np.any(mask == 255) or not np.any(mask == 0):
        # Trường hợp lệch, cứ giữ nguyên
        return mask

    mean_white = float(np.mean(gray_ref[mask == 255]))
    mean_black = float(np.mean(gray_ref[mask == 0]))

    # Nếu vùng trắng sáng hơn vùng đen -> có khả năng đó là nền
    # ta đảo lại để foreground là trắng
    if mean_white > mean_black:
        mask = cv2.bitwise_not(mask)
    return mask


def apply_morphology(mask, kernel_size: int = 3,
                     open_iterations: int = 2,
                     close_iterations: int = 2):
    """
    Dùng morphology opening + closing để làm sạch mask.
    """
    kernel_size = max(1, int(kernel_size))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    mask_proc = mask.copy()

    if open_iterations > 0:
        mask_proc = cv2.morphologyEx(
            mask_proc,
            cv2.MORPH_OPEN,
            kernel,
            iterations=int(open_iterations)
        )

    if close_iterations > 0:
        mask_proc = cv2.morphologyEx(
            mask_proc,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=int(close_iterations)
        )

    return mask_proc
