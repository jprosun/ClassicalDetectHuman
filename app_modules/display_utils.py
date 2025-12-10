import cv2
import streamlit as st


def show_masks(masks_to_show, captions):
    """Render segmentation masks in a single row."""
    if not masks_to_show:
        return

    st.write("**Các bước segmentation**")
    cols = st.columns(len(masks_to_show))
    for i, (mask, cap) in enumerate(zip(masks_to_show, captions)):
        cols[i].image(
            mask,
            caption=cap,
            use_container_width=True,
            clamp=True
        )


def show_crops(crops_bgr):
    """Render cropped objects or show an info message if empty."""
    if not crops_bgr:
        st.info("Không tìm thấy contour nào phù hợp với tiêu chí lọc.")
        return

    st.subheader("Các vùng đối tượng được phát hiện (có thể là người)")
    n = len(crops_bgr)
    cols = st.columns(min(4, n))
    for i, crop_bgr in enumerate(crops_bgr):
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        cols[i % len(cols)].image(
            crop_rgb,
            caption=f"Obj {i+1}",
            use_container_width=True
        )

