import cv2
import numpy as np
from PIL import Image
import os

def show_and_save(cv_img, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, cv_img)
    print(f"[INFO] Saved: {save_path}")

def overlay_mask(image, mask, color=(0, 255, 0), alpha=0.5):
    """Overlay segmentation mask on image."""
    overlay = image.copy()
    overlay[mask > 0] = color
    blended = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)
    return blended

def refine_mask_edges(mask, kernel_size=3, iterations=1):
    """Refine mask edges for smoother boundaries."""
    # Create kernel for morphological operations
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    
    # Apply slight opening to remove small noise
    refined = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Apply slight closing to fill small holes
    refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    
    return refined

def apply_edge_refinement(mask, original_img, edge_width=2):
    """Apply advanced edge refinement for jewelry segmentation."""
    # Find contours in the mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    # Create empty mask for refined edges
    refined_mask = mask.copy()
    
    # Draw contours with anti-aliasing effect
    cv2.drawContours(refined_mask, contours, -1, 255, edge_width)
    
    # Apply slight Gaussian blur to smooth edges
    edge_mask = cv2.GaussianBlur(refined_mask, (5, 5), 0) 
    
    return edge_mask

def apply_subpixel_refinement(mask, original_img):
    """Apply sub-pixel accuracy refinement for ultra-precise jewelry edges."""
    # Convert mask to float for sub-pixel operations
    mask_float = mask.astype(np.float32) / 255.0
    
    # Find contours for edge detection
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    # Create distance transform for edge weighting
    dist_transform = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    dist_transform = cv2.normalize(dist_transform, None, 0, 1.0, cv2.NORM_MINMAX)
    
    # Create edge mask
    edge_mask = np.zeros_like(mask_float)
    cv2.drawContours(edge_mask, contours, -1, 1.0, 2)
    
    # Apply bilateral filter for edge-preserving smoothing
    refined_mask = cv2.bilateralFilter(mask_float, 9, 75, 75)
    
    # Apply guided filter using original image as guide for context-aware refinement
    if len(original_img.shape) == 3:  # Color image
        gray_guide = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    else:  # Already grayscale
        gray_guide = original_img.astype(np.float32) / 255.0
    
    refined_mask = cv2.ximgproc.guidedFilter(gray_guide, refined_mask, 3, 0.01)
    
    # Convert back to binary with threshold that preserves fine details
    _, refined_binary = cv2.threshold(refined_mask, 0.2, 255, cv2.THRESH_BINARY)
    
    return refined_binary.astype(np.uint8)

def create_transparent_output(original_img, mask):
    """Create transparent PNG with the segmented jewelry."""
    # Convert BGR to BGRA
    if original_img.shape[2] == 3:  # BGR image
        b, g, r = cv2.split(original_img)
        alpha = np.zeros_like(b)
        alpha[mask > 0] = 255
        bgra = cv2.merge([b, g, r, alpha])
    else:  # BGRA image
        bgra = original_img.copy()
        bgra[:, :, 3] = 0  # Set alpha channel to 0
        bgra[:, :, 3][mask > 0] = 255  # Set alpha to 255 where mask is positive
    
    return bgra

def separate_metal_gemstone(image, mask):
    """Separate metal (gold) from gemstones (diamonds) based on color and reflectivity."""
    # Create HSV version of the image for better color separation
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Apply mask to get only the jewelry pixels
    masked_hsv = hsv.copy()
    masked_hsv[mask == 0] = 0
    
    # Gold typically has hue values in yellow range (20-40)
    # and high saturation with medium-high value
    lower_gold = np.array([15, 100, 100])
    upper_gold = np.array([45, 255, 255])
    
    # Create metal mask (gold parts)
    metal_mask = cv2.inRange(masked_hsv, lower_gold, upper_gold)
    
    # For better gemstone detection, look for bright areas with low saturation
    # Diamonds and other gemstones typically appear as bright highlights
    lower_gemstone = np.array([0, 0, 200])  # Low saturation, high value
    upper_gemstone = np.array([180, 30, 255])
    
    # Create gemstone mask
    gemstone_mask = cv2.inRange(masked_hsv, lower_gemstone, upper_gemstone)
    
    # Refine the remaining parts
    remaining_mask = np.zeros_like(mask)
    remaining_mask[mask > 0] = 255
    remaining_mask[metal_mask > 0] = 0
    remaining_mask[gemstone_mask > 0] = 0
    
    # Add remaining parts to the most likely category based on proximity
    if np.sum(remaining_mask) > 0:
        # Use distance transform to assign remaining pixels to nearest category
        metal_dist = cv2.distanceTransform(255 - metal_mask, cv2.DIST_L2, 3)
        gemstone_dist = cv2.distanceTransform(255 - gemstone_mask, cv2.DIST_L2, 3)
        
        # Assign to closest category
        metal_closer = metal_dist < gemstone_dist
        metal_mask[np.logical_and(remaining_mask > 0, metal_closer)] = 255
        gemstone_mask[np.logical_and(remaining_mask > 0, ~metal_closer)] = 255
    
    # Refine masks
    metal_mask = refine_mask_edges(metal_mask)
    gemstone_mask = refine_mask_edges(gemstone_mask)
    
    return metal_mask, gemstone_mask

def enhance_details(image, mask, detail_factor=1.2):
    """Enhance details in the jewelry while preserving colors."""
    # Create a sharpening kernel
    kernel = np.array([[-1, -1, -1],
                       [-1, 9, -1],
                       [-1, -1, -1]])
    
    # Apply the kernel to the image
    enhanced = cv2.filter2D(image, -1, kernel)
    
    # Only apply enhancement to the jewelry area
    result = image.copy()
    result[mask > 0] = enhanced[mask > 0]
    
    return result

def preserve_highlights(image, mask):
    """Preserve and enhance natural highlights on jewelry surfaces."""
    # Convert to LAB color space for better luminance handling
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE to luminance channel to enhance local contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l)
    
    # Merge channels back
    enhanced_lab = cv2.merge([enhanced_l, a, b])
    enhanced_image = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
    
    # Only apply to the jewelry area
    result = image.copy()
    result[mask > 0] = enhanced_image[mask > 0]
    
    return result
