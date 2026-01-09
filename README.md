# Stereo Image Generator for Oculus Go

Convert AI-generated images into 180° stereoscopic 3D images viewable on Oculus Go (and other VR headsets).

## Features

- Generate depth maps using MiDaS neural network
- Convert image + depth map into side-by-side stereo pairs
- Batch process multiple images with parallel processing
- Output formatted for Oculus Go (2560×1440, proper naming conventions)

## Requirements

- Python 3.8+
- Ubuntu (tested on 22.04/24.04)
- ~4GB disk space for models
- NVIDIA GPU recommended (CPU works but slower)

## Installation

```bash
# Clone or create project directory
mkdir -p ~/stereo_project && cd ~/stereo_project

# Create virtual environment
python3 -m venv stereo_env
source stereo_env/bin/activate

# Install dependencies
pip install -r requirements.txt

# For CUDA support (recommended)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Quick Start

### Single Image

```bash
# Generate depth map (processes all images in directory)
python generate_depth_maps.py input/ -o depth/

# Create stereo pair
python create_stereo.py input/my_image.png depth/my_image_depth.png -o output/
```

### Batch Processing

```bash
# 1. Place images in input/
# 2. Generate all depth maps
python generate_depth_maps.py input/ -o depth/

# 3. Create all stereo pairs
python batch_process.py input/ depth/ -o output/
```

## Usage

### generate_depth_maps.py

```
python generate_depth_maps.py <input_dir> [options]

Arguments:
  input_dir              Directory containing source images (not a single file)

Options:
  -o, --output DIR     Output directory (default: ./depth)
  -m, --model MODEL    MiDaS model: DPT_Large, DPT_Hybrid, MiDaS_small
                       (default: DPT_Large)
```

### create_stereo.py

```
python create_stereo.py <image> <depth_map> [options]

Options:
  -o, --output DIR         Output directory (default: ./output)
  -s, --separation PIXELS  Eye separation, affects 3D intensity (default: 30)
  -d, --depth-strength N   Depth multiplier, 0.5-2.0 typical (default: 1.0)
  -W, --width PIXELS       Output width (default: 2560)
  -H, --height PIXELS      Output height (default: 1440)
```

### batch_process.py

```
python batch_process.py <input_dir> <depth_dir> [options]

Options:
  -o, --output DIR         Output directory (default: ./output)
  -s, --separation PIXELS  Eye separation (default: 30)
  -d, --depth-strength N   Depth multiplier (default: 1.0)
  -w, --workers N          Parallel workers (default: CPU count - 1)
```

## Transfer to Oculus Go

### Via ADB

```bash
adb push output/ /sdcard/Pictures/
```

### Via USB

Copy files to `Pictures/` folder when Oculus Go is mounted.

## Output Format

- **Resolution:** 2560×1440 (1280×1440 per eye)
- **Format:** JPEG, 95% quality
- **Naming:** `*_180_LR.jpg` (auto-recognized by Oculus)

## Tips for Best Results

| Parameter | Subtle 3D | Normal 3D | Strong 3D |
|-----------|-----------|-----------|-----------|
| separation | 15-20 | 25-35 | 40-50 |
| depth-strength | 0.5-0.7 | 0.8-1.2 | 1.5-2.0 |

**Image generation tips:**
- Include foreground and background elements
- Avoid flat compositions
- Clear subjects work better than busy scenes

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Depth inverted | Add `depth_map = 255 - depth_map` after loading |
| CUDA OOM | Use `-m MiDaS_small` or set `CUDA_VISIBLE_DEVICES=` |
| Not 3D in headset | Check filename ends with `_180_LR.jpg` |
| Edge artifacts | Reduce separation or crop output |

## Directory Structure

```
stereo_project/
├── input/          # Source images
├── depth/          # Generated depth maps
├── output/         # Final stereo images
├── create_stereo.py
├── batch_process.py
├── generate_depth_maps.py
├── requirements.txt
└── README.md
```

## License

MIT License - Use freely for personal and commercial projects.