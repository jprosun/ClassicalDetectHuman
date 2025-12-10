# contour_utils.py
import cv2
import numpy as np


def get_person_like_boxes(
    mask,
    min_area: int = 800,
    max_area: int | None = None,
    aspect_ratio_min: float = 1.2
):
    """
    Tìm contour trên mask và lọc các contour 'giống người' dựa vào:
    - diện tích (area)
    - tỉ lệ khung h/w (người thường cao hơn rộng)

    Trả về:
        boxes: list[(x, y, w, h)]
    """
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = h / (w + 1e-6)
        if aspect_ratio < aspect_ratio_min:
            continue

        boxes.append((x, y, w, h))

    return boxes


def draw_boxes(bgr_img, boxes, color=(0, 255, 0), thickness: int = 2):
    """
    Vẽ rectangle lên ảnh BGR.
    """
    vis = bgr_img.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, thickness)
    return vis


def extract_crops(bgr_img, boxes):
    """
    Cắt các vùng đối tượng (crop) từ ảnh BGR theo danh sách boxes.
    Trả về list các ảnh BGR.
    """
    crops = []
    h_img, w_img = bgr_img.shape[:2]

    for (x, y, w, h) in boxes:
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(w_img, x + w)
        y1 = min(h_img, y + h)
        if x1 > x0 and y1 > y0:
            crop = bgr_img[y0:y1, x0:x1]
            crops.append(crop)

    return crops
