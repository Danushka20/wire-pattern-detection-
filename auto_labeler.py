import cv2
import numpy as np
import gradio as gr
import os
from datetime import datetime

# Ensure dataset directories exist
os.makedirs("dataset/images/train", exist_ok=True)
os.makedirs("dataset/masks/train", exist_ok=True)

def auto_label_wire(image, threshold, min_line_length, max_line_gap):
    """
    Uses OpenCV to detect wires and generate a binary mask.
    This replaces manual labeling in Label Studio.
    """
    if image is None:
        return None, None

    # 1. Convert to Gray
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # 2. Pre-process (Bilateral for noise reduction)
    blur = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # 3. Edge Detection
    v = np.median(blur)
    sigma = 0.33
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    edges = cv2.Canny(blur, lower, upper)
    
    # 4. Line Detection (Hough)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi/180, 
        threshold=int(threshold), 
        minLineLength=int(min_line_length), 
        maxLineGap=int(max_line_gap)
    )
    
    # 5. Create Mask
    mask = np.zeros_like(gray)
    output_image = image.copy()
    
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # Draw on mask (White)
            cv2.line(mask, (x1, y1), (x2, y2), 255, 3) # Width 3 to give AI more signal
            # Draw on preview (Green)
            cv2.line(output_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

    return output_image, mask

def save_to_dataset(image, mask):
    if image is None or mask is None:
        return "No image/mask to save!"
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    img_filename = f"wire_{timestamp}.jpg"
    mask_filename = f"wire_{timestamp}.png"
    
    # Convert RGB to BGR for OpenCV saving
    cv2.imwrite(f"dataset/images/train/{img_filename}", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(f"dataset/masks/train/{mask_filename}", mask)
    
    return f"Saved! Image: {img_filename}, Mask: {mask_filename}"

# Create UI
with gr.Blocks(title="AI Wire Auto-Labeler") as demo:
    gr.Markdown("# 🚀 AI Wire Auto-Labeler (No Manual Labeling)")
    gr.Markdown("Upload a photo, adjust parameters to highlight the wire, and click **Save** to create training data automatically.")
    
    with gr.Row():
        input_img = gr.Image(label="Upload Photo")
        with gr.Column():
            thresh = gr.Slider(10, 200, value=50, label="Detection Sensitivity")
            min_len = gr.Slider(10, 500, value=100, label="Min Wire Length")
            max_gap = gr.Slider(1, 100, value=20, label="Max Gap to Close")
            
    with gr.Row():
        preview_img = gr.Image(label="Detection Preview")
        mask_img = gr.Image(label="Generated Mask", image_mode="L")
        
    save_btn = gr.Button("✅ SAVE AS TRAINING DATA", variant="primary")
    output_text = gr.Textbox(label="Status")
    
    # Logic
    input_img.change(auto_label_wire, [input_img, thresh, min_len, max_gap], [preview_img, mask_img])
    thresh.change(auto_label_wire, [input_img, thresh, min_len, max_gap], [preview_img, mask_img])
    min_len.change(auto_label_wire, [input_img, thresh, min_len, max_gap], [preview_img, mask_img])
    max_gap.change(auto_label_wire, [input_img, thresh, min_len, max_gap], [preview_img, mask_img])
    
    save_btn.click(save_to_dataset, [input_img, mask_img], output_text)

if __name__ == "__main__":
    demo.launch(share=False)
