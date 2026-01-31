import torch
import cv2
import numpy as np
import time
from model import AttentionUNet
from post_process import post_process_mask
import torchvision.transforms.functional as TF
from PIL import Image

# Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "wire_unet_checkpoint.pth"
IMAGE_SIZE = 512

def live_test():
    # 1. Load Model
    print(f"Loading model on {DEVICE}...")
    model = AttentionUNet(n_channels=3, n_classes=1).to(DEVICE)
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
    except Exception as e:
        print(f"Error loading model: {e}. Ensure you have trained the model first.")
        return

    # 2. Start Camera
    cap = cv2.VideoCapture(0) # 0 for default webcam, 1 for external
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Live Camera Started. Press 'q' to exit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Capture start time for FPS
        start_time = time.time()

        # 3. Pre-process Frame
        # Convert BGR (OpenCV) to RGB (PIL/Torch)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        
        # Resize and Normalize
        img_input = TF.resize(pil_img, (IMAGE_SIZE, IMAGE_SIZE))
        img_tensor = TF.to_tensor(img_input).unsqueeze(0).to(DEVICE)
        img_tensor = TF.normalize(img_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        # 4. Inference
        with torch.no_grad():
            prediction = torch.sigmoid(model(img_tensor))
            prediction = prediction.squeeze().cpu().numpy()

        # 5. Post-Process (Refining the wire prediction)
        # We use a lower threshold (0.3) for live video to be more sensitive
        mask = post_process_mask(prediction, threshold=0.3, min_size=50)
        
        # 6. Visualization
        # Resize mask back to frame size for overlay
        mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
        
        # Create a Green overlay for the wire
        overlay = frame.copy()
        overlay[mask_resized > 0] = [0, 255, 0] # Green BGR
        
        # Calculate and display FPS
        fps = 1.0 / (time.time() - start_time)
        cv2.putText(overlay, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(overlay, "WIRE DETECTION ACTIVE", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Show Output
        cv2.imshow("Industrial Wire Detection - Live", overlay)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    live_test()
