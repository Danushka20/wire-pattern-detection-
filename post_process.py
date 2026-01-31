import cv2
import numpy as np
from skimage.morphology import skeletonize

def post_process_mask(mask, threshold=0.5, min_size=100):
    """
    Refines the AI-predicted mask: thresholding, gap filling, 
    skeletonization, and noise removal.
    """
    # 1. Thresholding
    mask_binary = (mask > threshold).astype(np.uint8) * 255

    # 2. Fill small gaps (Morphological Closing)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(mask_binary, cv2.MORPH_CLOSE, kernel)

    # 3. Noise removal (small objects)
    nlabels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)
    clean_mask = np.zeros_like(closed)
    for i in range(1, nlabels):
        if stats[i, cv2.CC_STAT_AREA] >= min_size:
            clean_mask[labels == i] = 255

    # 4. Skeletonization
    # Reduces the wire to 1-pixel width centerline
    skeleton = skeletonize(clean_mask > 0).astype(np.uint8) * 255

    return skeleton

if __name__ == "__main__":
    # Example usage:
    # dummy_mask = np.random.rand(512, 512)
    # result = post_process_mask(dummy_mask)
    pass
