# Images Directory

Place your images in this directory:

1. **lung_ct.jpg** - Lung CT image for Problem I
2. **noisy_image.jpg** - Noisy image for Problem II

## Getting Sample Images

If you don't have images yet, you can:

1. Run the sample image generator:
   ```bash
   python download_sample_images.py
   ```

2. Or manually add your own images:
   - Find a lung CT scan image (JPG format) and save it as `lung_ct.jpg`
   - Find or create a noisy image (JPG format) and save it as `noisy_image.jpg`

## Image Requirements

- **Format**: .jpg (JPEG)
- **Color**: Grayscale (the scripts will convert to grayscale if needed)
- **Size**: Any reasonable size (512x512 or larger recommended)

## Sources for Real Images

For educational purposes, you can find medical images from:
- The Cancer Imaging Archive (TCIA)
- NIH Medical Image Database
- Kaggle datasets
- Academic medical image databases

**Note**: Ensure you have proper permissions to use any medical images.
