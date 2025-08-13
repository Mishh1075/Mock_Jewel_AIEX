import cv2
from rembg import remove
from utils import show_and_save, enhance_details, preserve_highlights
from PIL import Image
import numpy as np
import os
import time

# Paths
INPUT_PATH = "input/ring.jpg"
OUTPUT_DIR = "output"
PREPROCESSED_PATH = f"{OUTPUT_DIR}/preprocessed.png"
HIGH_RES_PATH = f"{OUTPUT_DIR}/high_res.png"
COLOR_ENHANCED_PATH = f"{OUTPUT_DIR}/color_enhanced.png"

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"[INFO] Starting enhanced preprocessing of {INPUT_PATH}")
start_time = time.time()

# Step 1: Load and resize image at higher resolution
print(f"[INFO] Step 1: Loading and resizing image at high resolution")
image = cv2.imread(INPUT_PATH)
if image is None:
    print(f"[ERROR] Failed to load image from {INPUT_PATH}")
    exit(1)
    
print(f"[INFO] Original image size: {image.shape[1]}x{image.shape[0]}")

# Use higher resolution for better detail preservation
target_size = 1536  # Increased from 1024 to 1536 for even better detail
h, w = image.shape[:2]
scale = target_size / max(h, w)
new_size = (int(w * scale), int(h * scale))
resized = cv2.resize(image, new_size, interpolation=cv2.INTER_CUBIC)
print(f"[INFO] Resized image to: {new_size[0]}x{new_size[1]}")

# Step 2: Remove background with enhanced settings
print(f"[INFO] Step 2: Removing background with enhanced settings (this may take a moment)...")
step2_start = time.time()
input_pil = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))

# Use higher quality model for background removal
bg_removed = remove(input_pil, 
                    alpha_matting=True, 
                    alpha_matting_foreground_threshold=240,
                    alpha_matting_background_threshold=10,
                    alpha_matting_erode_size=10)
bg_removed_cv = cv2.cvtColor(np.array(bg_removed), cv2.COLOR_RGBA2BGRA)
print(f"[INFO] Background removal completed in {time.time() - step2_start:.2f} seconds")

# Step 3: Enhance colors and details
print(f"[INFO] Step 3: Enhancing colors and details")
enhance_start = time.time()

# Create a mask from the alpha channel
alpha_channel = bg_removed_cv[:, :, 3]
_, mask = cv2.threshold(alpha_channel, 0, 255, cv2.THRESH_BINARY)

# Enhance details in the jewelry
enhanced_img = bg_removed_cv.copy()
enhanced_img[:, :, 0:3] = enhance_details(bg_removed_cv[:, :, 0:3], mask)

# Preserve natural highlights
color_enhanced = enhanced_img.copy()
color_enhanced[:, :, 0:3] = preserve_highlights(enhanced_img[:, :, 0:3], mask)
print(f"[INFO] Enhancement completed in {time.time() - enhance_start:.2f} seconds")

# Save outputs
print(f"[INFO] Step 4: Saving processed images")
show_and_save(bg_removed_cv, PREPROCESSED_PATH)
show_and_save(enhanced_img, HIGH_RES_PATH)
show_and_save(color_enhanced, COLOR_ENHANCED_PATH)

# Final summary
total_time = time.time() - start_time
print(f"[INFO] Enhanced preprocessing completed in {total_time:.2f} seconds")
print(f"[INFO] Processed images saved to:")
print(f"  - Standard: {PREPROCESSED_PATH}")
print(f"  - Enhanced: {HIGH_RES_PATH}")
print(f"  - Color Enhanced: {COLOR_ENHANCED_PATH}")
