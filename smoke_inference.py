import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np 
import os
from src.models.SmokeSegmentation.src.model.inference import BC_predictor

os.makedirs("output_data", exist_ok=True)

weights = "src/weights/SmokeSegmentation/smokemodel_pidnet.pth"

print(f"1. Loading Model...")
model = BC_predictor(weights)
print("   Model loaded.")

path = "input_data/fire_input.jpg"
print(f"2. Loading Image: {path}")

cv_image = cv2.imread(path, cv2.IMREAD_COLOR_RGB)
if cv_image is None:
    print("❌ FAILED: Image not found!")
    assert False, "Image file is missing."
    
print("3. Running Inference...")
predictions = model.predictCv2(cv_image)

if predictions is None:
        print("❌ FAILED: Model returned None.")
        assert False
        
print(f"   Output Shape: {predictions.shape}")

# Check what classes were found (e.g., 0=Background, 1=Water)
unique_values = np.unique(predictions)
print(f"✅ RESULT: Segmentation Mask created.")
print(f"   Classes found in image: {unique_values} (0=Background, 1=Smoke)")

# Assert that we got a valid image mask back
assert predictions.size > 0
assert len(predictions.shape) >= 2  # Must be 2D (H, W) or 3D (H, W, C)

output_mask_filename = "output_data/result_mask_smoke.jpg"
cv2.imwrite(output_mask_filename, predictions)

# --- NEW: VISUALIZATION CODE (Corrected for your model) ---
print("4. Generating Overlay...")

# 1. Handle 3-channel output
# Your model returns (H, W, 3), so we take just the first channel to get a 2D map
if len(predictions.shape) == 3:
    mask_2d = predictions[:, :, 0]
else:
    mask_2d = predictions

# 2. Create the colored layer
colored_mask = np.zeros_like(cv_image)

# 3. Paint the detection RED
# We look for pixels > 0 (since your logs showed 255, this covers it)
# [0, 0, 255] is Red in OpenCV (BGR)
colored_mask[mask_2d > 0] = [0, 0, 255]
# 4. Blend the images
# 0.6 = 60% Original Image
# 0.4 = 40% Red Mask
overlay = cv2.addWeighted(cv_image, 0.6, colored_mask, 0.4, 0)

# 5. Save the result
output_filename = "output_data/result_overlay_smoke.jpg"
cv2.imwrite(output_filename, overlay)

print(f"✅ Image saved successfully!")
print(f"   Open this file to see the result: {output_filename}")