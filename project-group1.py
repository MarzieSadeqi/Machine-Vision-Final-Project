#-------------------------------------------------------#
#  Date : 08/07/2025
#  Group #1
#-------------------------------------------------------#


import cv2
import numpy as np
import matplotlib.pyplot as plt

# Image files and their lighting setup
image_files = {
    "1.jpg": "Red Lighting", # in picture one we used Red light in the Background
    "2.jpg": "Green Lighting", # in picture 2 we used Green Light in the background
    "3.jpg": "Blue Lighting"  # in picture 3 we used Blue Light in the background
}

# Helper function for displaying image sets
def show_images(titles, images, cmap_list=None, figsize=(20, 6)):
    plt.figure(figsize=figsize)
    for i in range(len(images)):
        plt.subplot(1, len(images), i + 1)
        cmap = cmap_list[i] if cmap_list else None
        plt.imshow(images[i], cmap=cmap)
        plt.title(titles[i], fontsize=10)
        plt.axis("off")
    plt.tight_layout()
    plt.show()

# Loop over all images
for file, lighting in image_files.items():
    print(f"\n🔍 Processing {file} ({lighting})")

    img = cv2.imread(file)
    if img is None:
        print(f"❌ Could not read {file}")
        continue

    # Resize for uniformity
    img = cv2.resize(img, (512, 384))
    bgr_img = img.copy()
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    # === DISPLAY 1: RGB, BGR, Grayscale, Binary ===
    show_images(
        [
            f"{file} - RGB View ({lighting})",
            f"{file} - BGR View (OpenCV Default)",
            f"{file} - Grayscale View",
            f"{file} - Binary Threshold (Grayscale)"
        ],
        [rgb_img, bgr_img, gray, binary],
        cmap_list=[None, None, "gray", "gray"]
    )

    # === DISPLAY 2: Split Channels ===
    b, g, r = cv2.split(bgr_img)
    show_images(
        [f"{file} - Blue Channel", "Green Channel", "Red Channel"],
        [b, g, r],
        cmap_list=["gray", "gray", "gray"]
    )

    # === DISPLAY 3: Thresholded Channels ===
    _, b_thresh = cv2.threshold(b, 127, 255, cv2.THRESH_BINARY)
    _, g_thresh = cv2.threshold(g, 127, 255, cv2.THRESH_BINARY)
    _, r_thresh = cv2.threshold(r, 127, 255, cv2.THRESH_BINARY)

    show_images(
        ["Blue Threshold", "Green Threshold", "Red Threshold"],
        [b_thresh, g_thresh, r_thresh],
        cmap_list=["gray", "gray", "gray"]
    )

    # === DISPLAY 4: Histograms ===
    plt.figure(figsize=(14, 8))
    plt.suptitle(f"{file} - Histograms ({lighting})", fontsize=14)

    # Grayscale
    plt.subplot(2, 3, 1)
    plt.hist(gray.ravel(), 256, [0, 256], color='black')
    plt.title("Grayscale Histogram")

    # Binary (black/white)
    plt.subplot(2, 3, 2)
    plt.hist(binary.ravel(), 256, [0, 256], color='gray')
    plt.title("Binary Threshold Histogram")

    # Blue Channel
    plt.subplot(2, 3, 4)
    plt.hist(b.ravel(), 256, [0, 256], color='blue')
    plt.title("Blue Channel Histogram")

    # Green Channel
    plt.subplot(2, 3, 5)
    plt.hist(g.ravel(), 256, [0, 256], color='green')
    plt.title("Green Channel Histogram")

    # Red Channel
    plt.subplot(2, 3, 6)
    plt.hist(r.ravel(), 256, [0, 256], color='red')
    plt.title("Red Channel Histogram")

    plt.tight_layout()
    plt.show()

print("\n✅ Done! All images processed and labeled: RGB, BGR, Grayscale, Binary, Channels, Thresholds, and Histograms.")
