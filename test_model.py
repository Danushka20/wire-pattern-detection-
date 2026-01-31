import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from model import AttentionUNet
from post_process import post_process_mask
import torchvision.transforms.functional as TF
from PIL import Image
import os

# Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "wire_unet_checkpoint.pth"
IMAGE_SIZE = 512

def test_single_image(image_path, model):
    # 1. Load and Prepare Image
    image_orig = Image.open(image_path).convert("RGB")
    image_input = TF.resize(image_orig, (IMAGE_SIZE, IMAGE_SIZE))
    image_tensor = TF.to_tensor(image_input).unsqueeze(0).to(DEVICE)
    image_tensor = TF.normalize(image_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    # 2. Run Inference
    model.eval()
    with torch.no_grad():
        prediction = torch.sigmoid(model(image_tensor))
        prediction = prediction.squeeze().cpu().numpy()

    # 3. Post-Process (Skeletonization & Noise Removal)
    refined_mask = post_process_mask(prediction, threshold=0.5, min_size=100)

    # 4. Visualization
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original
    ax[0].imshow(image_input)
    ax[0].set_title("Original Image")
    ax[0].axis("off")
    
    # Raw AI prediction
    ax[1].imshow(prediction, cmap="gray")
    ax[1].set_title("AI Raw Heatmap")
    ax[1].axis("off")
    
    # Final Skeletonized result
    ax[2].imshow(refined_mask, cmap="gray")
    ax[2].set_title("Final Wire Detection")
    ax[2].axis("off")
    
    plt.show()

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Checkpoint '{MODEL_PATH}' not found. Please train the model first.")
        return

    # Load Model
    print(f"Loading model on {DEVICE}...")
    model = AttentionUNet(n_channels=3, n_classes=1).to(DEVICE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    
    # Ask for image path
    image_path = input("Enter the path to a test image (e.g., test.jpg): ").strip()
    if os.path.exists(image_path):
        test_single_image(image_path, model)
    else:
        print(f"File '{image_path}' not found.")

if __name__ == "__main__":
    main()
