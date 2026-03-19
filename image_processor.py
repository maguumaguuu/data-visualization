import gradio as gr
from PIL import Image
import numpy as np

def process_image(img, brightness, contrast):
    if img is None:
        return None
    
    # Convert image to RGB
    image = img.convert("RGB")
    processed_image = np.array(image, dtype=np.float32)
    
    # Apply brightness
    if brightness != 0:
        processed_image = np.clip(processed_image + brightness, 0, 255)
        
    # Apply contrast
    if contrast != 0:
        factor = (259 * (contrast + 255)) / (255 * (259 - contrast))
        processed_image = np.clip(factor * (processed_image - 128) + 128, 0, 255)
        
    return Image.fromarray(processed_image.astype(np.uint8))

with gr.Blocks(title="Image Processing App", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🖼️ Image Processing App")
    
    with gr.Row():
        with gr.Column():
            input_img = gr.Image(type="pil", label="Original Image")
            gr.Markdown("### Processing Options")
            brightness = gr.Slider(minimum=-100, maximum=100, value=0, label="Brightness")
            contrast = gr.Slider(minimum=-100, maximum=100, value=0, label="Contrast")
            
        with gr.Column():
            output_img = gr.Image(type="pil", label="Processed Image")
            
    # When any input changes, update the output
    input_img.change(fn=process_image, inputs=[input_img, brightness, contrast], outputs=output_img)
    brightness.change(fn=process_image, inputs=[input_img, brightness, contrast], outputs=output_img)
    contrast.change(fn=process_image, inputs=[input_img, brightness, contrast], outputs=output_img)

if __name__ == "__main__":
    demo.launch()
