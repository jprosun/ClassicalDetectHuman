from dataclasses import dataclass
from typing import Optional

import streamlit as st


@dataclass
class SidebarConfig:
    blur_method: str
    blur_ksize: int
    primary_method: str
    combine_with_otsu: bool
    combine_strategy: str
    block_size: int
    C_value: int
    manual_thresh: int
    auto_invert: bool
    kernel_size: int
    open_iter: int
    close_iter: int
    min_area: int
    max_area: Optional[int]
    aspect_ratio_min: float
    show_raw_mask: bool
    show_invert_mask: bool
    show_clean_mask: bool


def build_sidebar_config() -> SidebarConfig:
    """Create sidebar controls and return the selected configuration."""
    st.sidebar.header("1️⃣ Tiền xử lý & Segmentation")

    blur_method = st.sidebar.selectbox(
        "Phương pháp làm mượt",
        ["gaussian", "median", "none"],
        index=0
    )
    blur_ksize = st.sidebar.slider(
        "Kích thước kernel làm mượt",
        min_value=3,
        max_value=21,
        value=5,
        step=2
    )

    st.sidebar.subheader("Phương pháp chính")
    primary_options = {
        "adaptive_mean": "Adaptive - Mean",
        "adaptive_gaussian": "Adaptive - Gaussian",
        "manual_threshold": "Ngưỡng cố định (manual)",
        "none": "None",
    }
    primary_method = st.sidebar.selectbox(
        "Chọn phương pháp",
        list(primary_options.keys()),
        format_func=lambda x: primary_options[x]
    )

    combine_with_otsu = st.sidebar.checkbox("Kết hợp thêm Otsu", value=False)
    combine_strategy = st.sidebar.selectbox(
        "Chiến lược kết hợp",
        ["or", "and"],
        index=0,
        format_func=lambda x: "Hợp (OR)" if x == "or" else "Giao (AND)",
        disabled=not combine_with_otsu,
        help="Chỉ chọn được khi bật kết hợp Otsu"
    )

    block_size = st.sidebar.slider(
        "Block size (odd) cho Adaptive",
        min_value=3,
        max_value=51,
        value=21,
        step=2
    )
    C_value = st.sidebar.slider(
        "C (hằng số) cho Adaptive",
        min_value=-20,
        max_value=20,
        value=5,
        step=1
    )

    manual_thresh = st.sidebar.slider(
        "Ngưỡng cố định (manual threshold)",
        min_value=0,
        max_value=255,
        value=127,
        step=1
    )

    auto_invert = st.sidebar.checkbox(
        "Tự động đảo foreground/background (auto invert)",
        value=True
    )

    st.sidebar.markdown("---")
    st.sidebar.header("2️⃣ Morphology (làm sạch mask)")

    kernel_size = st.sidebar.slider(
        "Kích thước kernel morphology",
        min_value=1,
        max_value=15,
        value=3,
        step=1
    )
    open_iter = st.sidebar.slider(
        "Số lần Opening (bỏ nhiễu nhỏ)",
        min_value=0,
        max_value=5,
        value=2,
        step=1
    )
    close_iter = st.sidebar.slider(
        "Số lần Closing (lấp lỗ / nối vùng)",
        min_value=0,
        max_value=5,
        value=2,
        step=1
    )

    st.sidebar.markdown("---")
    st.sidebar.header("3️⃣ Contour filtering (ước lượng người)")

    min_area = st.sidebar.slider(
        "Min area contour",
        min_value=100,
        max_value=50000,
        value=2900,
        step=100
    )
    max_area_input = st.sidebar.slider(
        "Max area contour (0 = không giới hạn)",
        min_value=0,
        max_value=50000,
        value=16000,
        step=500
    )
    max_area = max_area_input if max_area_input > 0 else None

    aspect_ratio_min = st.sidebar.slider(
        "Min aspect ratio (h/w)",
        min_value=0.5,
        max_value=4.0,
        value=2.5,
        step=0.1
    )

    st.sidebar.markdown("---")
    st.sidebar.header("4️⃣ Hiển thị từng bước")
    show_raw_mask = st.sidebar.checkbox("Hiện mask sau THRESH (raw mask)", value=True)
    show_invert_mask = st.sidebar.checkbox("Hiện mask sau auto invert", value=True)
    show_clean_mask = st.sidebar.checkbox("Hiện mask sau morphology (làm sạch)", value=True)

    return SidebarConfig(
        blur_method=blur_method,
        blur_ksize=blur_ksize,
        primary_method=primary_method,
        combine_with_otsu=combine_with_otsu,
        combine_strategy=combine_strategy,
        block_size=block_size,
        C_value=C_value,
        manual_thresh=manual_thresh,
        auto_invert=auto_invert,
        kernel_size=kernel_size,
        open_iter=open_iter,
        close_iter=close_iter,
        min_area=min_area,
        max_area=max_area,
        aspect_ratio_min=aspect_ratio_min,
        show_raw_mask=show_raw_mask,
        show_invert_mask=show_invert_mask,
        show_clean_mask=show_clean_mask,
    )

