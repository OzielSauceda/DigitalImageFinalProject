"""
Problem I: Lung CT Image Processing
This script performs FFT analysis, downsampling, and interpolation on a lung CT image.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy import ndimage
import os


def load_and_display_image(image_path):
    """
    Task 1: Load and display the grey-scale lung CT image and report its size.
    """
    # Load the image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Image not found at {image_path}")

    M, N = img.shape
    print(f"Image size: {M} × {N}")

    # Display the image
    plt.figure(figsize=(8, 6))
    plt.imshow(img, cmap='gray')
    plt.title(f'Original Lung CT Image ({M}×{N})')
    plt.colorbar()
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('output/1_original_image.png', dpi=300, bbox_inches='tight')
    plt.close()

    return img, M, N


def compute_and_display_fft(img):
    """
    Task 2: Compute 2D FFT and display magnitude and phase images,
    both without and with fftshift.
    """
    # Compute 2D FFT
    fft_result = np.fft.fft2(img)

    # Without fftshift
    magnitude = np.abs(fft_result)
    phase = np.angle(fft_result)

    # With fftshift
    fft_shifted = np.fft.fftshift(fft_result)
    magnitude_shifted = np.abs(fft_shifted)
    phase_shifted = np.angle(fft_shifted)

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # (a) Magnitude without fftshift (log scale)
    axes[0, 0].imshow(np.log1p(magnitude), cmap='gray')
    axes[0, 0].set_title('(a) Magnitude (log scale)')
    axes[0, 0].axis('off')

    # (b) Phase without fftshift
    axes[0, 1].imshow(phase, cmap='hsv')
    axes[0, 1].set_title('(b) Phase')
    axes[0, 1].axis('off')

    # (c) Magnitude with fftshift (log scale)
    axes[1, 0].imshow(np.log1p(magnitude_shifted), cmap='gray')
    axes[1, 0].set_title('(c) Magnitude with fftshift (log scale)')
    axes[1, 0].axis('off')

    # (d) Phase with fftshift
    axes[1, 1].imshow(phase_shifted, cmap='hsv')
    axes[1, 1].set_title('(d) Phase with fftshift')
    axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig('output/2_fft_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("\nFFT Analysis complete:")
    print("  (a) Magnitude without fftshift")
    print("  (b) Phase without fftshift")
    print("  (c) Magnitude with fftshift (centered)")
    print("  (d) Phase with fftshift (centered)")

    return fft_result


def downsample_image(img):
    """
    Task 3: Down-sample the image to half-size by discarding odd-numbered samples.
    """
    # Discard odd-numbered rows and columns (keep even indices: 0, 2, 4, ...)
    downsampled = img[::2, ::2]

    M_down, N_down = downsampled.shape
    print(f"\nDownsampled image size: {M_down} × {N_down}")

    # Display the downsampled image
    plt.figure(figsize=(8, 6))
    plt.imshow(downsampled, cmap='gray')
    plt.title(f'Downsampled Image ({M_down}×{N_down})')
    plt.colorbar()
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('output/3_downsampled_image.png', dpi=300, bbox_inches='tight')
    plt.close()

    return downsampled


def frequency_domain_interpolation(downsampled_img, target_shape):
    """
    Task 4: Interpolate the downsampled image back to original size using
    zero-padding in the frequency domain while maintaining conjugate symmetry.
    """
    M_target, N_target = target_shape
    M_down, N_down = downsampled_img.shape

    # Compute FFT of downsampled image
    fft_down = np.fft.fft2(downsampled_img)

    # Shift zero frequency to center for easier zero-padding
    fft_down_shifted = np.fft.fftshift(fft_down)

    # Create zero-padded array with target size
    fft_padded = np.zeros((M_target, N_target), dtype=complex)

    # Calculate where to place the original FFT data to maintain symmetry
    # Place the shifted FFT in the center of the larger array
    m_start = (M_target - M_down) // 2
    m_end = m_start + M_down
    n_start = (N_target - N_down) // 2
    n_end = n_start + N_down

    fft_padded[m_start:m_end, n_start:n_end] = fft_down_shifted

    # Shift back to have zero frequency at corners
    fft_padded = np.fft.ifftshift(fft_padded)

    # Perform inverse FFT
    # Scale by the ratio of sizes to maintain intensity
    interpolated = np.fft.ifft2(fft_padded).real * (M_target * N_target) / (M_down * N_down)

    # Clip values to valid range
    interpolated = np.clip(interpolated, 0, 255)

    print(f"\nFrequency domain interpolation complete")
    print(f"  Interpolated image size: {interpolated.shape[0]} × {interpolated.shape[1]}")

    # Display the result
    plt.figure(figsize=(8, 6))
    plt.imshow(interpolated, cmap='gray')
    plt.title(f'Frequency Domain Interpolation ({M_target}×{N_target})')
    plt.colorbar()
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('output/4_freq_domain_interpolation.png', dpi=300, bbox_inches='tight')
    plt.close()

    return interpolated


def spatial_domain_interpolation(downsampled_img, target_shape):
    """
    Task 5: Perform spatial domain linear interpolation.
    """
    M_target, N_target = target_shape

    # Use OpenCV's resize with linear interpolation
    interpolated = cv2.resize(downsampled_img, (N_target, M_target),
                             interpolation=cv2.INTER_LINEAR)

    print(f"\nSpatial domain interpolation complete")
    print(f"  Interpolated image size: {interpolated.shape[0]} × {interpolated.shape[1]}")

    # Display the result
    plt.figure(figsize=(8, 6))
    plt.imshow(interpolated, cmap='gray')
    plt.title(f'Spatial Domain Interpolation ({M_target}×{N_target})')
    plt.colorbar()
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('output/5_spatial_domain_interpolation.png', dpi=300, bbox_inches='tight')
    plt.close()

    return interpolated


def compute_mse(original, interpolated):
    """
    Task 6: Compute mean squared error between original and interpolated images.
    """
    # Ensure both images are float for accurate computation
    original = original.astype(np.float64)
    interpolated = interpolated.astype(np.float64)

    # Compute MSE according to the given formula
    numerator = np.sum((original - interpolated) ** 2)
    denominator = np.sum(original ** 2)

    error = numerator / denominator

    return error


def compare_results(original, freq_interp, spatial_interp):
    """
    Compare all three images side by side.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(original, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    axes[1].imshow(freq_interp, cmap='gray')
    axes[1].set_title('Frequency Domain Interpolation')
    axes[1].axis('off')

    axes[2].imshow(spatial_interp, cmap='gray')
    axes[2].set_title('Spatial Domain Interpolation')
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig('output/6_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()


def main():
    """
    Main function to run all tasks for Problem I.
    """
    print("="*60)
    print("Problem I: Lung CT Image Processing")
    print("="*60)

    # Create output directory if it doesn't exist
    os.makedirs('output', exist_ok=True)

    # Check for lung CT image
    image_path = 'images/lung_ct.jpg'
    if not os.path.exists(image_path):
        print(f"\nWarning: {image_path} not found!")
        print("Please add a lung CT image as 'images/lung_ct.jpg'")
        print("\nFor testing purposes, you can use any grayscale medical image.")
        return

    # Task 1: Load and display the image
    print("\n" + "-"*60)
    print("Task 1: Loading and displaying the image")
    print("-"*60)
    img, M, N = load_and_display_image(image_path)

    # Task 2: Compute and display FFT
    print("\n" + "-"*60)
    print("Task 2: Computing 2D FFT")
    print("-"*60)
    fft_result = compute_and_display_fft(img)

    # Task 3: Downsample the image
    print("\n" + "-"*60)
    print("Task 3: Downsampling the image")
    print("-"*60)
    downsampled = downsample_image(img)

    # Task 4: Frequency domain interpolation
    print("\n" + "-"*60)
    print("Task 4: Frequency domain interpolation")
    print("-"*60)
    freq_interpolated = frequency_domain_interpolation(downsampled, (M, N))

    # Task 5: Spatial domain interpolation
    print("\n" + "-"*60)
    print("Task 5: Spatial domain interpolation")
    print("-"*60)
    spatial_interpolated = spatial_domain_interpolation(downsampled, (M, N))

    # Task 6: Compute MSE
    print("\n" + "-"*60)
    print("Task 6: Computing Mean Squared Error")
    print("-"*60)
    mse_freq = compute_mse(img, freq_interpolated)
    mse_spatial = compute_mse(img, spatial_interpolated)

    print(f"\nMean Squared Error (Frequency Domain): {mse_freq:.6f}")
    print(f"Mean Squared Error (Spatial Domain):   {mse_spatial:.6f}")

    # Create comparison figure
    compare_results(img, freq_interpolated, spatial_interpolated)

    print("\n" + "="*60)
    print("All tasks completed! Results saved in 'output/' directory.")
    print("="*60)


if __name__ == "__main__":
    main()
