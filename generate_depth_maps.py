#!/usr/bin/env python3
"""
Batch Depth Map Generator using MiDaS
Generates depth maps without needing A1111
"""

import torch
import cv2
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm


def load_midas_model(model_type='DPT_Large'):
    """
    Load MiDaS depth estimation model.
    
    Model types:
    - 'DPT_Large': Best quality, slowest
    - 'DPT_Hybrid': Good balance
    - 'MiDaS_small': Fastest, lower quality
    """
    print(f"Loading MiDaS model: {model_type}")
    
    midas = torch.hub.load('intel-isl/MiDaS', model_type, trust_repo=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    midas.to(device)
    midas.eval()
    
    # Load transforms
    midas_transforms = torch.hub.load('intel-isl/MiDaS', 'transforms', trust_repo=True)
    
    if model_type in ['DPT_Large', 'DPT_Hybrid']:
        transform = midas_transforms.dpt_transform
    else:
        transform = midas_transforms.small_transform
    
    return midas, transform, device


def generate_depth_map(image_path, model, transform, device):
    """Generate depth map for a single image."""
    # Load image
    img = cv2.imread(str(image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Transform
    input_batch = transform(img).to(device)
    
    # Inference
    with torch.no_grad():
        prediction = model(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img.shape[:2],
            mode='bicubic',
            align_corners=False
        ).squeeze()
    
    # Convert to numpy and normalize to 0-255
    depth = prediction.cpu().numpy()
    depth_normalized = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
    depth_uint8 = depth_normalized.astype(np.uint8)
    
    return depth_uint8


def batch_generate_depth(input_dir, output_dir, model_type='DPT_Large'):
    """Generate depth maps for all images in a directory."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all images
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    image_files = [f for f in input_dir.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"No images found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} images")
    
    # Load model
    model, transform, device = load_midas_model(model_type)
    
    # Process images
    for image_path in tqdm(image_files, desc="Generating depth maps"):
        try:
            depth = generate_depth_map(image_path, model, transform, device)
            
            # Save depth map
            output_path = output_dir / f"{image_path.stem}_depth.png"
            cv2.imwrite(str(output_path), depth)
            
        except Exception as e:
            print(f"\nError processing {image_path}: {e}")
    
    print(f"\nDepth maps saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Generate depth maps using MiDaS')
    parser.add_argument('input_dir', help='Directory containing images')
    parser.add_argument('-o', '--output', default='./depth', help='Output directory')
    parser.add_argument('-m', '--model', default='DPT_Large',
                        choices=['DPT_Large', 'DPT_Hybrid', 'MiDaS_small'],
                        help='MiDaS model type (default: DPT_Large)')
    
    args = parser.parse_args()
    
    batch_generate_depth(args.input_dir, args.output, args.model)


if __name__ == '__main__':
    main()
