from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from app_modules.app_config import SidebarConfig
from contour_utils import get_person_like_boxes, draw_boxes, extract_crops
from segmentation import (
    preprocess_gray,
    segment_otsu,
    segment_adaptive_mean,
    segment_adaptive_gaussian,
    segment_manual,
    auto_invert_by_intensity,
    apply_morphology,
)


@dataclass
class ProcessingResult:
    rgb_img: np.ndarray
    vis_rgb: np.ndarray
    raw_mask: np.ndarray
    mask_inverted: np.ndarray
    mask_final: np.ndarray
    boxes: List
    count: int
    crops_bgr: List[np.ndarray]


def process_image(bgr_img: np.ndarray, cfg: SidebarConfig) -> ProcessingResult:
    """Run the full people counting pipeline."""
    # Chọn ảnh nguồn cho pipeline
    if cfg.use_grayscale:
        gray_src = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        working_bgr = cv2.cvtColor(gray_src, cv2.COLOR_GRAY2BGR)  # để vẽ bbox/hiển thị
        rgb_img = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2RGB)
    else:
        working_bgr = bgr_img
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

    gray_blur = preprocess_gray(
        working_bgr if cfg.use_grayscale else bgr_img,
        blur_method=cfg.blur_method,
        blur_ksize=cfg.blur_ksize
    )

    raw_mask = _segment(gray_blur, cfg)

    mask_inverted = auto_invert_by_intensity(
        raw_mask,
        gray_blur,
        enable=cfg.auto_invert
    )

    mask_final = apply_morphology(
        mask_inverted,
        kernel_size=cfg.kernel_size,
        open_iterations=cfg.open_iter,
        close_iterations=cfg.close_iter
    )

    boxes = get_person_like_boxes(
        mask_final,
        min_area=cfg.min_area,
        max_area=cfg.max_area,
        aspect_ratio_min=cfg.aspect_ratio_min
    )
    count = len(boxes)

    vis_bgr = draw_boxes(working_bgr, boxes)
    vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)

    crops_bgr = extract_crops(working_bgr, boxes)

    return ProcessingResult(
        rgb_img=rgb_img,
        vis_rgb=vis_rgb,
        raw_mask=raw_mask,
        mask_inverted=mask_inverted,
        mask_final=mask_final,
        boxes=boxes,
        count=count,
        crops_bgr=crops_bgr,
    )


def _segment(gray_blur: np.ndarray, cfg: SidebarConfig) -> np.ndarray:
    """Select segmentation method based on the current config."""
    otsu_mask = segment_otsu(gray_blur)
    primary_mask = _primary_segmentation(gray_blur, cfg.primary_method, cfg)

    # Nếu không chọn kết hợp: dùng primary nếu có, ngược lại dùng Otsu
    if not cfg.combine_with_otsu:
        return primary_mask if primary_mask is not None else otsu_mask

    # Kết hợp với Otsu (chỉ khi có primary)
    if primary_mask is not None:
        return _combine_masks(otsu_mask, primary_mask, cfg.combine_strategy)

    # Trường hợp bật kết hợp nhưng primary là None -> fallback Otsu
    return otsu_mask


def _primary_segmentation(gray_blur: np.ndarray, method: str, cfg: SidebarConfig) -> Optional[np.ndarray]:
    """Run the primary (non-otsu) segmentation. Return None when method is none."""
    if method == "otsu":
        return segment_otsu(gray_blur)
    if method == "adaptive_mean":
        return segment_adaptive_mean(
            gray_blur,
            block_size=cfg.block_size,
            C=cfg.C_value
        )
    if method == "adaptive_gaussian":
        return segment_adaptive_gaussian(
            gray_blur,
            block_size=cfg.block_size,
            C=cfg.C_value
        )
    if method == "manual_threshold":
        return segment_manual(
            gray_blur,
            thresh_value=cfg.manual_thresh
        )
    # method == "none"
    return None


def _combine_masks(mask_a: np.ndarray, mask_b: np.ndarray, mode: str) -> np.ndarray:
    """Combine two binary masks with AND/OR."""
    if mode == "and":
        return cv2.bitwise_and(mask_a, mask_b)
    return cv2.bitwise_or(mask_a, mask_b)

