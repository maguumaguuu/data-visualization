import streamlit as st
from PIL import Image
import numpy as np

st.title("Image Processing App")

uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'])
if uploaded_file:
    image = Image.open(uploaded_file)
    
    # Show original image
    st.image(image, caption="Original Image")
    
    # Image processing options
    st.sidebar.subheader("Processing Options")
    brightness = st.sidebar.slider("Brightness", -100, 100, 0)
    contrast = st.sidebar.slider("Contrast", -100, 100, 0)
    image = Image.open(uploaded_file).convert("RGB")
    
    # Apply processing
    processed_image = np.array(image)
    if brightness != 0:
        processed_image = np.clip(processed_image + brightness, 0, 255)
    if contrast != 0:
        factor = (259 * (contrast + 255)) / (255 * (259 - contrast))
        processed_image = np.clip(factor * (processed_image - 128) + 128, 0, 255)
    
    st.image(processed_image.astype(np.uint8), caption="Processed Image")
