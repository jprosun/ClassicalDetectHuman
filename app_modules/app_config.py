import json
from dataclasses import dataclass, asdict
from typing import Optional, Any, Dict

import streamlit as st


@dataclass
class SidebarConfig:
    blur_method: str
    blur_ksize: int
    use_grayscale: bool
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
    st.sidebar.header("Nạp / Lưu cấu hình")
    loaded_defaults = _render_config_loader()

    st.sidebar.markdown("---")
    st.sidebar.header("1️⃣ Tiền xử lý & Segmentation")

    use_grayscale = st.sidebar.checkbox(
        "Xử lý ảnh grayscale",
        value=bool(_get_default(loaded_defaults, "use_grayscale", False)),
        help="Nếu bật, toàn bộ pipeline xử lý trên ảnh đen trắng",
        key="use_grayscale"
    )

    blur_options = ["gaussian", "median", "none"]
    blur_method = st.sidebar.selectbox(
        "Phương pháp làm mượt",
        blur_options,
        index=_safe_index(blur_options, _get_default(loaded_defaults, "blur_method", "gaussian")),
        key="blur_method"
    )
    blur_ksize = st.sidebar.slider(
        "Kích thước kernel làm mượt",
        min_value=3,
        max_value=21,
        value=int(_get_default(loaded_defaults, "blur_ksize", 5)),
        step=2,
        key="blur_ksize"
    )

    st.sidebar.subheader("Phương pháp chính")
    primary_options = {
        "adaptive_mean": "Adaptive - Mean",
        "adaptive_gaussian": "Adaptive - Gaussian",
        "manual_threshold": "Ngưỡng cố định (manual)",
        "otsu": "Otsu",
        "none": "None",
    }
    primary_keys = list(primary_options.keys())
    primary_method = st.sidebar.selectbox(
        "Chọn phương pháp",
        primary_keys,
        index=_safe_index(primary_keys, _get_default(loaded_defaults, "primary_method", "adaptive_mean")),
        format_func=lambda x: primary_options[x],
        key="primary_method"
    )
    primary_is_otsu = primary_method == "otsu"
    primary_is_manual = primary_method == "manual_threshold"
    primary_is_adaptive = primary_method in {"adaptive_mean", "adaptive_gaussian"}

    combine_with_otsu = st.sidebar.checkbox(
        "Kết hợp thêm Otsu",
        value=bool(_get_default(loaded_defaults, "combine_with_otsu", False)),
        key="combine_with_otsu",
        disabled=primary_is_otsu,
    )
    # Nếu primary là Otsu thì chắc chắn không kết hợp
    combine_with_otsu = False if primary_is_otsu else combine_with_otsu
    combine_strategy = st.sidebar.selectbox(
        "Chiến lược kết hợp",
        ["or", "and"],
        index=_safe_index(["or", "and"], _get_default(loaded_defaults, "combine_strategy", "or")),
        format_func=lambda x: "Hợp (OR)" if x == "or" else "Giao (AND)",
        disabled=(not combine_with_otsu) or primary_is_otsu,
        help="Chỉ chọn được khi bật kết hợp Otsu"
    )

    block_size = st.sidebar.slider(
        "Block size (odd) cho Adaptive",
        min_value=3,
        max_value=51,
        value=int(_get_default(loaded_defaults, "block_size", 21)),
        step=2,
        key="block_size",
        disabled=primary_is_otsu or primary_is_manual,
    )
    C_value = st.sidebar.slider(
        "C (hằng số) cho Adaptive",
        min_value=-20,
        max_value=20,
        value=int(_get_default(loaded_defaults, "C_value", 5)),
        step=1,
        key="C_value",
        disabled=primary_is_otsu or primary_is_manual,
    )

    manual_thresh = st.sidebar.slider(
        "Ngưỡng cố định (manual threshold)",
        min_value=0,
        max_value=255,
        value=int(_get_default(loaded_defaults, "manual_thresh", 127)),
        step=1,
        key="manual_thresh",
        disabled=primary_is_otsu or primary_is_adaptive,
    )

    auto_invert = st.sidebar.checkbox(
        "Tự động đảo foreground/background (auto invert)",
        value=bool(_get_default(loaded_defaults, "auto_invert", True)),
        key="auto_invert"
    )

    st.sidebar.markdown("---")
    st.sidebar.header("2️⃣ Morphology (làm sạch mask)")

    kernel_size = st.sidebar.slider(
        "Kích thước kernel morphology",
        min_value=1,
        max_value=15,
        value=int(_get_default(loaded_defaults, "kernel_size", 3)),
        step=1,
        key="kernel_size"
    )
    open_iter = st.sidebar.slider(
        "Số lần Opening (bỏ nhiễu nhỏ)",
        min_value=0,
        max_value=5,
        value=int(_get_default(loaded_defaults, "open_iter", 2)),
        step=1,
        key="open_iter"
    )
    close_iter = st.sidebar.slider(
        "Số lần Closing (lấp lỗ / nối vùng)",
        min_value=0,
        max_value=5,
        value=int(_get_default(loaded_defaults, "close_iter", 2)),
        step=1,
        key="close_iter"
    )

    st.sidebar.markdown("---")
    st.sidebar.header("3️⃣ Contour filtering (ước lượng người)")

    min_area = st.sidebar.slider(
        "Min area contour",
        min_value=100,
        max_value=50000,
        value=int(_get_default(loaded_defaults, "min_area", 2900)),
        step=100,
        key="min_area"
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
        value=float(_get_default(loaded_defaults, "aspect_ratio_min", 2.5)),
        step=0.1,
        key="aspect_ratio_min"
    )

    st.sidebar.markdown("---")
    st.sidebar.header("4️⃣ Hiển thị từng bước")
    show_raw_mask = st.sidebar.checkbox(
        "Hiện mask sau THRESH (raw mask)",
        value=bool(_get_default(loaded_defaults, "show_raw_mask", True)),
        key="show_raw_mask"
    )
    show_invert_mask = st.sidebar.checkbox(
        "Hiện mask sau auto invert",
        value=bool(_get_default(loaded_defaults, "show_invert_mask", True)),
        key="show_invert_mask"
    )
    show_clean_mask = st.sidebar.checkbox(
        "Hiện mask sau morphology (làm sạch)",
        value=bool(_get_default(loaded_defaults, "show_clean_mask", True)),
        key="show_clean_mask"
    )

    return SidebarConfig(
        blur_method=blur_method,
        blur_ksize=blur_ksize,
        use_grayscale=use_grayscale,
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


# ================= Helper: load/save config JSON ================= #
def config_to_dict(cfg: SidebarConfig) -> Dict[str, Any]:
    return asdict(cfg)


def _render_config_loader() -> Dict[str, Any]:
    """Render load/save controls and return defaults loaded from JSON (if any)."""
    loaded_defaults: Dict[str, Any] = st.session_state.get("config_defaults", {})

    uploaded = st.sidebar.file_uploader("Nạp cấu hình JSON", type="json", key="cfg_upload")
    if uploaded is not None:
        try:
            content = uploaded.read()
            loaded_defaults = _parse_config_json(content)
            st.session_state["config_defaults"] = loaded_defaults
            st.sidebar.success("Đã nạp cấu hình, giao diện sẽ dùng giá trị này.")
        except Exception as exc:  # noqa: BLE001
            st.sidebar.error(f"Lỗi nạp JSON: {exc}")

    return loaded_defaults


def render_config_download(cfg: SidebarConfig):
    """Show download button for current config."""
    json_str = json.dumps(config_to_dict(cfg), indent=2, ensure_ascii=False)
    st.sidebar.download_button(
        "Tải cấu hình JSON",
        data=json_str,
        file_name="json/people_config.json",
        mime="application/json",
        use_container_width=True
    )


def _parse_config_json(raw: bytes) -> Dict[str, Any]:
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("JSON phải là object chứa các tham số.")
    # Chỉ giữ các key hợp lệ
    allowed = {field for field in SidebarConfig.__annotations__.keys()}
    clean = {k: v for k, v in data.items() if k in allowed}
    return clean


def _get_default(store: Dict[str, Any], key: str, fallback: Any):
    return store.get(key, fallback)


def _safe_index(options, value):
    try:
        return options.index(value)
    except ValueError:
        return 0

