import os
import sys
import tempfile

import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

# Make src/ importable
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from predict import load_model, segment_image, fragmentation_percent, grade_embryo  # noqa: E402

st.set_page_config(page_title="Embryo Fragmentation Grading", layout="centered")

st.title("🧬 Embryo Fragmentation Grading")
st.write(
    "Upload an embryo microscope image to get an automated fragmentation "
    "percentage and grade (GOOD / MODERATE / POOR)."
)

# --- Sidebar: model weights path ---
st.sidebar.header("Model")
weights_path = st.sidebar.text_input("Path to trained weights (.pth)", value="models/unet_multiclass.pth")


@st.cache_resource
def get_model(path):
    return load_model(path)


model = None
if os.path.exists(weights_path):
    try:
        model = get_model(weights_path)
        st.sidebar.success("Model loaded ✅")
    except Exception as e:
        st.sidebar.error(f"Failed to load model: {e}")
else:
    st.sidebar.warning(f"No weights file found at '{weights_path}'. "
                        f"Place your trained best.pth there or update the path above.")

# --- Main: image upload ---
uploaded_file = st.file_uploader("Upload embryo image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Save upload to a temp file so cv2.imread (used inside segment_image) can read it
    suffix = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    st.image(Image.open(uploaded_file), caption="Uploaded image", use_container_width=True)

    if model is None:
        st.error("Can't run prediction — no model loaded. Check the weights path in the sidebar.")
    else:
        with st.spinner("Running segmentation..."):
            img_rgb, pred_mask = segment_image(model, tmp_path)
            percent = fragmentation_percent(pred_mask)
            grade = grade_embryo(percent)

        st.subheader("Result")

        grade_color = {"GOOD": "green", "MODERATE": "orange", "POOR": "red"}[grade]
        st.markdown(
            f"**Fragmentation:** {percent:.2f}%  \n"
            f"**Grade:** :{grade_color}[{grade}]"
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(img_rgb, caption="Original", use_container_width=True)
        with col2:
            fig2, ax2 = plt.subplots()
            ax2.imshow(pred_mask)
            ax2.set_title("Segmentation")
            ax2.axis("off")
            st.pyplot(fig2, use_container_width=True)
        with col3:
            fig3, ax3 = plt.subplots()
            ax3.imshow(pred_mask == 2)
            ax3.set_title("Fragments")
            ax3.axis("off")
            st.pyplot(fig3, use_container_width=True)

    os.remove(tmp_path)
else:
    st.info("Upload a .jpg/.png image above to get started.")