"""
Convenience script to run all problems in sequence.
"""

import os
import sys


def main():
    """
    Run all problem scripts in sequence.
    """
    print("="*70)
    print("Digital Image Processing Final Project - Running All Problems")
    print("="*70)

    # Check if images exist
    if not os.path.exists('images/lung_ct.jpg') or not os.path.exists('images/noisy_image.jpg'):
        print("\nImages not found! Running sample image generator first...")
        print("-"*70)
        import download_sample_images
        download_sample_images.main()
        print()

    # Run Problem I
    print("\n" + "="*70)
    print("RUNNING PROBLEM I: Lung CT Image Processing")
    print("="*70 + "\n")
    try:
        import problem1_lung_ct
        problem1_lung_ct.main()
    except Exception as e:
        print(f"Error running Problem I: {e}")
        import traceback
        traceback.print_exc()

    # Run Problem II
    print("\n\n" + "="*70)
    print("RUNNING PROBLEM II: Image Denoising and Edge Detection")
    print("="*70 + "\n")
    try:
        import problem2_denoising_edge_detection
        problem2_denoising_edge_detection.main()
    except Exception as e:
        print(f"Error running Problem II: {e}")
        import traceback
        traceback.print_exc()

    # Summary
    print("\n\n" + "="*70)
    print("ALL PROBLEMS COMPLETED")
    print("="*70)
    print("\nGenerated output files:")
    print("-"*70)

    if os.path.exists('output'):
        files = sorted([f for f in os.listdir('output') if f.endswith('.png')])
        for i, filename in enumerate(files, 1):
            file_path = os.path.join('output', filename)
            file_size = os.path.getsize(file_path)
            size_kb = file_size / 1024
            print(f"  {i:2d}. {filename:<40s} ({size_kb:>7.1f} KB)")

    print("-"*70)
    print("\nYou can now view the results in the 'output/' directory.")
    print("="*70)


if __name__ == "__main__":
    main()
