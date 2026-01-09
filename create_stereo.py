#!/usr/bin/env python3
"""
Stereo Image Generator for Oculus Go
Converts an image + depth map into a side-by-side stereo pair
"""

import cv2
import numpy as np
from PIL import Image
import argparse
from pathlib import Path


def load_image(path):
    """Load an image and convert to RGB numpy array."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_depth_map(path):
    """Load depth map as grayscale."""
    depth = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if depth is None:
        raise FileNotFoundError(f"Could not load depth map: {path}")
    return depth


def normalize_depth(depth_map):
    """Normalize depth map to 0-1 range."""
    depth_float = depth_map.astype(np.float32)
    depth_min = depth_float.min()
    depth_max = depth_float.max()
    if depth_max - depth_min > 0:
        return (depth_float - depth_min) / (depth_max - depth_min)
    return depth_float


def create_stereo_pair(image, depth_map, eye_separation=30, depth_strength=1.0):
    """
    Create left and right eye views using depth-based displacement.

    Args:
        image: RGB image as numpy array
        depth_map: Grayscale depth map (white = close, black = far)
        eye_separation: Maximum pixel shift between eyes (adjust for comfort)
        depth_strength: Multiplier for depth effect (0.5-2.0 typical)

    Returns:
        Tuple of (left_eye, right_eye) images
    """
    height, width = image.shape[:2]

    # Ensure depth map matches image size
    if depth_map.shape[:2] != (height, width):
        depth_map = cv2.resize(depth_map, (width, height), interpolation=cv2.INTER_LINEAR)

    # Normalize depth to 0-1 range
    depth_normalized = normalize_depth(depth_map)

    # Calculate displacement maps
    # Objects closer (white/high values) should have more parallax
    displacement = depth_normalized * eye_separation * depth_strength

    # Create coordinate grids
    x_coords = np.arange(width)
    y_coords = np.arange(height)
    x_grid, y_grid = np.meshgrid(x_coords, y_coords)

    # Left eye: shift right (positive x displacement for close objects)
    left_x = x_grid + displacement / 2
    # Right eye: shift left (negative x displacement for close objects)
    right_x = x_grid - displacement / 2

    # Clip coordinates to valid range
    left_x = np.clip(left_x, 0, width - 1).astype(np.float32)
    right_x = np.clip(right_x, 0, width - 1).astype(np.float32)
    y_grid_float = y_grid.astype(np.float32)

    # Remap images
    left_eye = cv2.remap(image, left_x, y_grid_float, cv2.INTER_LINEAR)
    right_eye = cv2.remap(image, right_x, y_grid_float, cv2.INTER_LINEAR)

    return left_eye, right_eye


def create_sbs_image(left_eye, right_eye, target_width=2560, target_height=1440):
    """
    Create side-by-side stereo image for Oculus Go.

    Oculus Go native resolution: 2560x1440 (1280x1440 per eye)
    For 180° photos, each eye gets half the width.
    """
    # Calculate per-eye dimensions
    eye_width = target_width // 2
    eye_height = target_height

    # Resize both eyes to target dimensions
    left_resized = cv2.resize(left_eye, (eye_width, eye_height), interpolation=cv2.INTER_LANCZOS4)
    right_resized = cv2.resize(right_eye, (eye_width, eye_height), interpolation=cv2.INTER_LANCZOS4)

    # Create side-by-side image (left eye on left, right eye on right)
    sbs_image = np.hstack([left_resized, right_resized])

    return sbs_image


def save_for_oculus(image, output_path, quality=95):
    """
    Save image with Oculus Go naming convention.

    Oculus Go recognizes stereo images by filename suffix:
    - _LR.jpg or _lr.jpg for side-by-side (left-right)
    - _TB.jpg or _tb.jpg for top-bottom
    - _180_LR.jpg for 180° stereo
    """
    # Convert RGB to BGR for OpenCV saving
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Ensure output path has correct suffix
    output_path = Path(output_path)
    stem = output_path.stem

    # Remove any existing stereo suffix to avoid duplication
    for suffix in ['_LR', '_lr', '_TB', '_tb', '_180_LR', '_180_lr']:
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]

    # Add proper suffix for 180° stereo
    final_path = output_path.parent / f"{stem}_180_LR.jpg"

    # Save with high quality
    cv2.imwrite(str(final_path), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    print(f"Saved: {final_path}")

    return final_path


def process_single_image(image_path, depth_path, output_dir,
                         eye_separation=30, depth_strength=1.0,
                         target_width=2560, target_height=1440):
    """Process a single image and its depth map."""
    print(f"Processing: {image_path}")

    # Load images
    image = load_image(image_path)
    depth_map = load_depth_map(depth_path)

    # Create stereo pair
    left_eye, right_eye = create_stereo_pair(
        image, depth_map,
        eye_separation=eye_separation,
        depth_strength=depth_strength
    )

    # Create side-by-side image
    sbs_image = create_sbs_image(left_eye, right_eye, target_width, target_height)

    # Save with Oculus naming convention
    output_path = Path(output_dir) / Path(image_path).name
    final_path = save_for_oculus(sbs_image, output_path)

    return final_path


def main():
    parser = argparse.ArgumentParser(description='Create stereo images for Oculus Go')
    parser.add_argument('image', help='Path to source image')
    parser.add_argument('depth', help='Path to depth map')
    parser.add_argument('-o', '--output', default='./output', help='Output directory')
    parser.add_argument('-s', '--separation', type=int, default=30,
                        help='Eye separation in pixels (default: 30)')
    parser.add_argument('-d', '--depth-strength', type=float, default=1.0,
                        help='Depth effect strength (default: 1.0)')
    parser.add_argument('-W', '--width', type=int, default=2560,
                        help='Output width (default: 2560)')
    parser.add_argument('-H', '--height', type=int, default=1440,
                        help='Output height (default: 1440)')

    args = parser.parse_args()

    # Create output directory
    Path(args.output).mkdir(parents=True, exist_ok=True)

    # Process the image
    process_single_image(
        args.image, args.depth, args.output,
        eye_separation=args.separation,
        depth_strength=args.depth_strength,
        target_width=args.width,
        target_height=args.height
    )


if __name__ == '__main__':
    main()