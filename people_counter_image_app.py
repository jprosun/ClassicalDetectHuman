# people_counter_image_app.py
import cv2
import numpy as np
import streamlit as st

from app_modules.app_config import build_sidebar_config, render_config_download
from app_modules.display_utils import show_crops, show_masks
from app_modules.people_pipeline import process_image

st.set_page_config(
    page_title="People Counter (Classical CV)",
    layout="wide"
)

st.title("Object counting (people) in surveillance images – Classical CV")
st.write(
    "Chỉ dùng **segmentation + contour detection**, không dùng deep learning."
)

# =========================================================
# SIDEBAR: THAM SỐ
# =========================================================
config = build_sidebar_config()

# =========================================================
# MAIN: INPUT ẢNH
# =========================================================
st.subheader("Upload ảnh giám sát")
uploaded_file = st.file_uploader(
    "Chọn ảnh (jpg, png, bmp, tiff)",
    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"]
)

# Lưu bytes ảnh vào session_state để không bị mất khi thay slider
if uploaded_file is not None:
    st.session_state["uploaded_filename"] = uploaded_file.name
    st.session_state["uploaded_bytes"] = uploaded_file.getvalue()

if "uploaded_bytes" in st.session_state:
    # Decode ảnh từ session_state
    np_arr = np.frombuffer(st.session_state["uploaded_bytes"], np.uint8)
    bgr_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if bgr_img is None:
        st.error("Không đọc được ảnh.")
    else:
        result = process_image(bgr_img, config)

        st.image(result.rgb_img, caption="Ảnh gốc", use_container_width=True)

        st.subheader(f"Kết quả: ước lượng {result.count} người")
        st.image(
            result.vis_rgb,
            caption=f"Ảnh với bounding box (count = {result.count})",
            use_container_width=True
        )

        # =============== HIỂN THỊ CÁC MASK THEO CHECKBOX =============== #
        masks_to_show = []
        captions = []

        if config.show_raw_mask:
            masks_to_show.append(result.raw_mask)
            captions.append("Raw mask (sau THRESH)")

        if config.show_invert_mask:
            masks_to_show.append(result.mask_inverted)
            captions.append("Mask sau auto invert")

        if config.show_clean_mask:
            masks_to_show.append(result.mask_final)
            captions.append("Mask sau morphology (làm sạch)")

        show_masks(masks_to_show, captions)

        # =============== Crop từng đối tượng =============== #
        show_crops(result.crops_bgr)
else:
    st.info("Hãy upload một ảnh để bắt đầu.")

# Nút tải config JSON
render_config_download(config)
