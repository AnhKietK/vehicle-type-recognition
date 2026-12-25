from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from src.preprocessing import resize_rgb, apply_clahe, gaussian_blur, canny_edges, bgr_to_rgb
from src.tv3_common import CLASSES, prep

VI = ["Xe máy", "Ô tô", "Xe tải", "Xe buýt"]

@st.cache_resource
def load(path):
    from tensorflow import keras
    return keras.models.load_model(path)

st.title("Nhận dạng phương tiện giao thông")
paths = {p.stem: p for p in sorted((Path(__file__).parent / "models").glob("*.keras"))}
name = st.selectbox("Mô hình", list(paths)) if paths else None
if not paths:
    st.warning("CHẾ ĐỘ GIẢ LẬP: chưa có model, kết quả bên dưới KHÔNG phải dự đoán thật.")
file = st.file_uploader("Tải ảnh", type=["jpg", "jpeg", "png"])
if st.checkbox("Dùng camera"):
    file = st.camera_input("Chụp ảnh") or file
if file:
    bgr = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        st.error("Không đọc được ảnh.")
        st.stop()
    image = bgr_to_rgb(bgr)
    st.image(image, caption="Ảnh gốc")
    small = resize_rgb(image)
    panels = [("Resize", small), ("Gaussian Blur", gaussian_blur(small)),
              ("CLAHE", apply_clahe(small)), ("Canny", canny_edges(small))]
    for col, (title, pixels) in zip(st.columns(4), panels):
        col.image(pixels, caption=title)
    if name:
        probs = load(str(paths[name]))(prep(image, name)[None].astype("float32"), training=False).numpy()[0]
    else:
        probs = np.full(4, 0.25)
    if name:
        best = int(probs.argmax())
        st.success(f"{VI[best]} (độ tin cậy {probs[best]:.1%})")
    st.bar_chart(pd.DataFrame({"Xác suất": probs}, index=VI))
