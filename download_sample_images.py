"""
Helper script to download sample images for testing the project.
This script downloads sample lung CT and noisy images from publicly available sources.
"""

import os
import requests
import numpy as np
import cv2
from PIL import Image
import io


def create_sample_lung_ct():
    """
    Creates a sample lung CT-like image for testing.
    In practice, you should use a real lung CT image.
    """
    print("Creating sample lung CT image...")

    # Create a synthetic lung CT-like image
    # In a real scenario, you should use an actual lung CT scan
    size = 512
    img = np.zeros((size, size), dtype=np.uint8)

    # Create lung-like structures
    center_y, center_x = size // 2, size // 2

    # Left lung
    cv2.ellipse(img, (center_x - 80, center_y), (120, 150), 0, 0, 360, 150, -1)
    cv2.ellipse(img, (center_x - 80, center_y), (100, 130), 0, 0, 360, 80, -1)

    # Right lung
    cv2.ellipse(img, (center_x + 80, center_y), (120, 150), 0, 0, 360, 150, -1)
    cv2.ellipse(img, (center_x + 80, center_y), (100, 130), 0, 0, 360, 80, -1)

    # Add some texture
    noise = np.random.normal(0, 10, (size, size))
    img = np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)

    # Add some vessels/structures
    for _ in range(20):
        x1, y1 = np.random.randint(0, size, 2)
        x2, y2 = np.random.randint(0, size, 2)
        cv2.line(img, (x1, y1), (x2, y2), np.random.randint(100, 200), 1)

    # Save the image
    output_path = 'images/lung_ct.jpg'
    cv2.imwrite(output_path, img)
    print(f"  Saved sample lung CT image to: {output_path}")

    return True


def create_sample_noisy_image():
    """
    Creates a sample noisy image for testing.
    """
    print("Creating sample noisy image...")

    # Create a test image with geometric shapes
    size = 512
    img = np.ones((size, size), dtype=np.uint8) * 255

    # Add some shapes
    cv2.rectangle(img, (100, 100), (200, 200), 100, -1)
    cv2.circle(img, (350, 150), 80, 150, -1)
    cv2.rectangle(img, (150, 300), (400, 450), 80, -1)

    # Add Gaussian noise
    noise = np.random.normal(0, 25, img.shape)
    noisy_img = np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)

    # Add some salt and pepper noise
    salt_pepper_ratio = 0.02
    num_salt = int(salt_pepper_ratio * img.size * 0.5)
    num_pepper = int(salt_pepper_ratio * img.size * 0.5)

    # Salt noise
    coords = [np.random.randint(0, i - 1, num_salt) for i in img.shape]
    noisy_img[coords[0], coords[1]] = 255

    # Pepper noise
    coords = [np.random.randint(0, i - 1, num_pepper) for i in img.shape]
    noisy_img[coords[0], coords[1]] = 0

    # Save the image
    output_path = 'images/noisy_image.jpg'
    cv2.imwrite(output_path, noisy_img)
    print(f"  Saved sample noisy image to: {output_path}")

    return True


def download_real_samples():
    """
    Attempts to download real sample images from public sources.
    Note: This requires internet connection and may fail if sources are unavailable.
    """
    print("\nAttempting to download real sample images...")
    print("(This requires internet connection)")

    success = False

    # Note: In a real scenario, you would use actual medical image databases
    # For educational purposes, we'll create synthetic samples instead
    print("\nNote: For this educational project, using synthetic samples.")
    print("For real lung CT images, please use your own medical images or")
    print("download from authorized medical image databases like:")
    print("  - The Cancer Imaging Archive (TCIA)")
    print("  - NIH Medical Image Database")
    print("  - Grand Challenge")

    return success


def main():
    """
    Main function to set up sample images.
    """
    print("="*60)
    print("Sample Image Setup for Digital Image Final Project")
    print("="*60)

    # Create images directory if it doesn't exist
    os.makedirs('images', exist_ok=True)
    os.makedirs('output', exist_ok=True)

    # Check if images already exist
    lung_ct_exists = os.path.exists('images/lung_ct.jpg')
    noisy_exists = os.path.exists('images/noisy_image.jpg')

    if lung_ct_exists and noisy_exists:
        print("\nImages already exist in the 'images/' directory:")
        print("  ✓ images/lung_ct.jpg")
        print("  ✓ images/noisy_image.jpg")
        print("\nTo regenerate sample images, delete the existing files first.")
        return

    print("\n" + "-"*60)
    print("Creating sample images...")
    print("-"*60)

    # Create sample images
    if not lung_ct_exists:
        create_sample_lung_ct()
    else:
        print("  Lung CT image already exists, skipping...")

    if not noisy_exists:
        create_sample_noisy_image()
    else:
        print("  Noisy image already exists, skipping...")

    print("\n" + "="*60)
    print("Setup complete!")
    print("="*60)
    print("\nYou can now run:")
    print("  python problem1_lung_ct.py")
    print("  python problem2_denoising_edge_detection.py")
    print("\nIMPORTANT: For the actual assignment, replace the sample")
    print("images with your own lung CT and noisy images!")
    print("="*60)


if __name__ == "__main__":
    main()
