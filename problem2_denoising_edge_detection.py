"""
Problem II: Image Denoising and Edge Detection
This script performs denoising and edge detection on a noisy image.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
import os


def load_noisy_image(image_path):
    """
    Task 1: Load a noisy image.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Image not found at {image_path}")

    print(f"Image loaded: {img.shape[0]} × {img.shape[1]}")

    return img


def denoise_image(noisy_img, method='bilateral'):
    """
    Task 2: Apply a smoothing/denoising technique.

    Available methods:
    - 'gaussian': Gaussian blur (simple smoothing)
    - 'median': Median filter (good for salt-and-pepper noise)
    - 'bilateral': Bilateral filter (preserves edges while smoothing)
    - 'nlm': Non-local means denoising (advanced denoising)
    """
    print(f"\nApplying denoising method: {method}")

    if method == 'gaussian':
        # Gaussian blur
        denoised = cv2.GaussianBlur(noisy_img, (5, 5), 1.5)
        print("  Using Gaussian Blur (kernel=5x5, sigma=1.5)")

    elif method == 'median':
        # Median filter
        denoised = cv2.medianBlur(noisy_img, 5)
        print("  Using Median Filter (kernel=5)")

    elif method == 'bilateral':
        # Bilateral filter - preserves edges while denoising
        denoised = cv2.bilateralFilter(noisy_img, 9, 75, 75)
        print("  Using Bilateral Filter (d=9, sigmaColor=75, sigmaSpace=75)")

    elif method == 'nlm':
        # Non-local means denoising
        denoised = cv2.fastNlMeansDenoising(noisy_img, None, 10, 7, 21)
        print("  Using Non-Local Means Denoising (h=10, templateWindowSize=7, searchWindowSize=21)")

    else:
        raise ValueError(f"Unknown denoising method: {method}")

    return denoised


def detect_edges(img, method='canny'):
    """
    Task 3: Perform edge detection on the denoised image.

    Available methods:
    - 'sobel': Sobel operator (gradient-based)
    - 'scharr': Scharr operator (more accurate gradient)
    - 'laplacian': Laplacian operator (second derivative)
    - 'canny': Canny edge detector (multi-stage algorithm)
    - 'prewitt': Prewitt operator (gradient-based)
    """
    print(f"\nApplying edge detection method: {method}")

    if method == 'sobel':
        # Sobel operator
        sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        edges = np.sqrt(sobelx**2 + sobely**2)
        edges = np.uint8(edges / edges.max() * 255)
        print("  Using Sobel Operator (ksize=3)")

    elif method == 'scharr':
        # Scharr operator (more accurate than Sobel)
        scharrx = cv2.Scharr(img, cv2.CV_64F, 1, 0)
        scharry = cv2.Scharr(img, cv2.CV_64F, 0, 1)
        edges = np.sqrt(scharrx**2 + scharry**2)
        edges = np.uint8(edges / edges.max() * 255)
        print("  Using Scharr Operator")

    elif method == 'laplacian':
        # Laplacian operator
        laplacian = cv2.Laplacian(img, cv2.CV_64F, ksize=3)
        edges = np.uint8(np.absolute(laplacian))
        print("  Using Laplacian Operator (ksize=3)")

    elif method == 'canny':
        # Canny edge detector
        # Auto-threshold using median
        median_val = np.median(img)
        lower = int(max(0, 0.66 * median_val))
        upper = int(min(255, 1.33 * median_val))
        edges = cv2.Canny(img, lower, upper)
        print(f"  Using Canny Edge Detector (lower={lower}, upper={upper})")

    elif method == 'prewitt':
        # Prewitt operator
        kernelx = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=int)
        kernely = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=int)
        prewittx = cv2.filter2D(img, cv2.CV_64F, kernelx)
        prewitty = cv2.filter2D(img, cv2.CV_64F, kernely)
        edges = np.sqrt(prewittx**2 + prewitty**2)
        edges = np.uint8(edges / edges.max() * 255)
        print("  Using Prewitt Operator")

    else:
        raise ValueError(f"Unknown edge detection method: {method}")

    return edges


def display_and_compare(original, denoised, edges, denoise_method, edge_method):
    """
    Task 4: Display and compare the original noisy image, denoised image,
    and edge-detected image.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original noisy image
    axes[0].imshow(original, cmap='gray')
    axes[0].set_title('Original Noisy Image')
    axes[0].axis('off')

    # Denoised image
    axes[1].imshow(denoised, cmap='gray')
    axes[1].set_title(f'Denoised Image\n({denoise_method.capitalize()} Filter)')
    axes[1].axis('off')

    # Edge-detected image
    axes[2].imshow(edges, cmap='gray')
    axes[2].set_title(f'Edge Detection\n({edge_method.capitalize()} Method)')
    axes[2].axis('off')

    plt.tight_layout()
    filename = f'output/problem2_{denoise_method}_{edge_method}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\nComparison saved: {filename}")


def compute_metrics(original, denoised):
    """
    Compute quality metrics to evaluate denoising performance.
    """
    # Peak Signal-to-Noise Ratio (PSNR)
    mse = np.mean((original.astype(float) - denoised.astype(float)) ** 2)
    if mse == 0:
        psnr = float('inf')
    else:
        max_pixel = 255.0
        psnr = 20 * np.log10(max_pixel / np.sqrt(mse))

    print(f"\nDenoising Quality Metrics:")
    print(f"  MSE:  {mse:.4f}")
    print(f"  PSNR: {psnr:.2f} dB")


def main(denoise_method='bilateral', edge_method='canny'):
    """
    Main function to run all tasks for Problem II.

    Args:
        denoise_method: 'gaussian', 'median', 'bilateral', or 'nlm'
        edge_method: 'sobel', 'scharr', 'laplacian', 'canny', or 'prewitt'
    """
    print("="*60)
    print("Problem II: Image Denoising and Edge Detection")
    print("="*60)

    # Create output directory if it doesn't exist
    os.makedirs('output', exist_ok=True)

    # Check for noisy image
    image_path = 'images/noisy_image.jpg'
    if not os.path.exists(image_path):
        print(f"\nWarning: {image_path} not found!")
        print("Please add a noisy image as 'images/noisy_image.jpg'")
        print("\nFor testing purposes, you can use any noisy image from the web.")
        return

    # Task 1: Load the noisy image
    print("\n" + "-"*60)
    print("Task 1: Loading noisy image")
    print("-"*60)
    noisy_img = load_noisy_image(image_path)

    # Task 2: Apply denoising
    print("\n" + "-"*60)
    print("Task 2: Applying denoising")
    print("-"*60)
    denoised_img = denoise_image(noisy_img, method=denoise_method)

    # Compute quality metrics
    compute_metrics(noisy_img, denoised_img)

    # Task 3: Perform edge detection
    print("\n" + "-"*60)
    print("Task 3: Performing edge detection")
    print("-"*60)
    edges = detect_edges(denoised_img, method=edge_method)

    # Task 4: Display and compare
    print("\n" + "-"*60)
    print("Task 4: Displaying and comparing results")
    print("-"*60)
    display_and_compare(noisy_img, denoised_img, edges, denoise_method, edge_method)

    print("\n" + "="*60)
    print("All tasks completed! Results saved in 'output/' directory.")
    print("="*60)


def run_all_methods():
    """
    Run multiple combinations of denoising and edge detection methods for comparison.
    """
    denoise_methods = ['bilateral', 'gaussian', 'median', 'nlm']
    edge_methods = ['canny', 'sobel']

    for denoise in denoise_methods:
        for edge in edge_methods:
            print(f"\n\nRunning: {denoise} + {edge}")
            print("="*60)
            try:
                main(denoise_method=denoise, edge_method=edge)
            except FileNotFoundError:
                print("Image not found. Skipping remaining combinations.")
                return


if __name__ == "__main__":
    # Run with default methods (bilateral + canny)
    main()

    # Uncomment to run all method combinations:
    # run_all_methods()
