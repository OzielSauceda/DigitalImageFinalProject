# Digital Image Processing Final Project

This repository contains the complete solution for the Digital Image Processing final project, including lung CT image analysis and image denoising with edge detection.

## Project Structure

```
DigitalImageFinalProject/
├── images/                      # Input images directory
│   ├── lung_ct.jpg             # Lung CT image for Problem I
│   └── noisy_image.jpg         # Noisy image for Problem II
├── output/                      # Generated output images
├── problem1_lung_ct.py         # Solution for Problem I
├── problem2_denoising_edge_detection.py  # Solution for Problem II
├── download_sample_images.py   # Helper script to download sample images
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Requirements

- Python 3.8 or higher
- Required packages (see requirements.txt):
  - numpy
  - opencv-python
  - matplotlib
  - scipy
  - Pillow
  - requests

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd DigitalImageFinalProject
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Add your images to the `images/` directory:
   - Place your lung CT image as `images/lung_ct.jpg` (for Problem I)
   - Place your noisy image as `images/noisy_image.jpg` (for Problem II)

   **OR** use the provided download script to get sample images:
   ```bash
   python download_sample_images.py
   ```

## Problem I: Lung CT Image Processing

### Tasks Implemented

1. **Load and Display Image**: Loads the lung CT image and reports its size (M × N)
2. **2D FFT Analysis**: Computes 2D FFT and displays:
   - (a) Magnitude without fftshift (log scale)
   - (b) Phase without fftshift
   - (c) Magnitude with fftshift (log scale)
   - (d) Phase with fftshift
3. **Downsampling**: Downsamples the image to half-size (M/2 × N/2) by discarding odd-numbered samples
4. **Frequency Domain Interpolation**: Interpolates back to original size using zero-padding in frequency domain while maintaining conjugate symmetry
5. **Spatial Domain Interpolation**: Performs linear interpolation in spatial domain
6. **Error Computation**: Calculates Mean Squared Error (MSE) between original and both interpolation methods

### Running Problem I

```bash
python problem1_lung_ct.py
```

### Expected Output Files

- `output/1_original_image.png` - Original lung CT image
- `output/2_fft_analysis.png` - FFT magnitude and phase (with/without fftshift)
- `output/3_downsampled_image.png` - Downsampled image
- `output/4_freq_domain_interpolation.png` - Frequency domain interpolation result
- `output/5_spatial_domain_interpolation.png` - Spatial domain interpolation result
- `output/6_comparison.png` - Side-by-side comparison of all three images

### Key Concepts

**Conjugate Symmetry**: The implementation maintains conjugate symmetry F(u,v) = F*(-u,-v) for real images by:
1. Using fftshift to center the FFT before zero-padding
2. Padding symmetrically around the center
3. Using ifftshift before inverse FFT

This ensures the resulting image is real (no imaginary components).

## Problem II: Image Denoising and Edge Detection

### Tasks Implemented

1. **Load Noisy Image**: Loads a noisy image from the images directory
2. **Denoising**: Applies smoothing/denoising techniques (multiple methods available)
3. **Edge Detection**: Performs edge detection on the denoised image (multiple methods available)
4. **Display and Compare**: Shows original, denoised, and edge-detected images side-by-side

### Running Problem II

Basic usage (uses bilateral filtering + Canny edge detection):
```bash
python problem2_denoising_edge_detection.py
```

### Available Methods

#### Denoising Methods
- **Bilateral Filter** (default): Preserves edges while smoothing
- **Gaussian Blur**: Simple smoothing
- **Median Filter**: Good for salt-and-pepper noise
- **Non-Local Means (NLM)**: Advanced denoising

#### Edge Detection Methods
- **Canny** (default): Multi-stage edge detection algorithm
- **Sobel**: Gradient-based edge detection
- **Scharr**: More accurate gradient computation
- **Laplacian**: Second derivative-based
- **Prewitt**: Gradient-based edge detection

### Customizing Methods

To use different methods, modify the script or edit the `main()` function call:

```python
# Example: Use median filter with Sobel edge detection
main(denoise_method='median', edge_method='sobel')

# Example: Use NLM denoising with Canny edge detection
main(denoise_method='nlm', edge_method='canny')
```

To run all method combinations, uncomment the last line in the script:
```python
run_all_methods()
```

### Expected Output Files

- `output/problem2_bilateral_canny.png` - Results with bilateral + canny
- (Additional files if running multiple method combinations)

## Technical Details

### Problem I - Frequency Domain Interpolation

The frequency domain interpolation maintains image quality by:
1. Computing FFT of the downsampled image
2. Shifting to center zero frequency (fftshift)
3. Zero-padding symmetrically to reach target size
4. Shifting back (ifftshift)
5. Computing inverse FFT and scaling appropriately

This approach preserves frequency content while increasing spatial resolution.

### Problem II - Method Selection

**Recommended combinations:**
- For general noise: Bilateral + Canny
- For salt-and-pepper noise: Median + Canny
- For heavy noise: NLM + Canny
- For fast processing: Gaussian + Sobel

## Results Interpretation

### MSE Values (Problem I)
Lower MSE indicates better interpolation quality. Typically:
- Frequency domain interpolation: Better preserves high-frequency details
- Spatial domain interpolation: Smoother but may lose fine details

### Quality Metrics (Problem II)
- **MSE**: Lower is better
- **PSNR**: Higher is better (typically 20-40 dB for good quality)

## Troubleshooting

### Images Not Found
If you get "Image not found" errors:
1. Ensure your images are in the `images/` directory
2. Check the filenames match exactly:
   - `images/lung_ct.jpg` for Problem I
   - `images/noisy_image.jpg` for Problem II
3. Run `python download_sample_images.py` to get sample images

### Import Errors
If you get import errors:
```bash
pip install --upgrade -r requirements.txt
```

### Display Issues
If matplotlib doesn't display figures:
- The scripts save all outputs to PNG files in the `output/` directory
- You can view these files directly

## Assignment Requirements

This implementation fulfills all requirements:

### Problem I (50 points)
- ✅ Load and display grey-scale lung CT image with size reporting
- ✅ Compute and display 2D FFT magnitude and phase
- ✅ Apply fftshift and display magnitude and phase
- ✅ Use log-scale for magnitude display
- ✅ Downsample to half-size by discarding odd samples
- ✅ Frequency domain interpolation with zero-padding
- ✅ Maintain conjugate symmetry for real images
- ✅ Spatial domain linear interpolation
- ✅ Compute MSE for both interpolation methods

### Problem II (50 points)
- ✅ Load noisy image (JPG format)
- ✅ Apply denoising/smoothing technique
- ✅ Perform edge detection
- ✅ Display and compare original, denoised, and edge-detected images
- ✅ Use standard library functions (OpenCV, NumPy)

## References

- Digital Image Processing concepts
- OpenCV Documentation: https://docs.opencv.org/
- NumPy FFT: https://numpy.org/doc/stable/reference/routines.fft.html
- Image interpolation techniques
- Edge detection algorithms

## License

This project is for educational purposes as part of a Digital Image Processing course.
