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
  -s, --separation PIXELS  Eye separation (default: 60)
  -d, --depth-strength N   Depth multiplier (default: 1.0)
  -W, --width PIXELS       Output width (default: 2560)
  -H, --height PIXELS      Output height (default: 1440)
  -q, --quality N          JPEG quality 1-100 (default: 95)
  --smooth N               Smooth depth map edges, 0=off (default: 0)
  --adb                    Auto-copy to Oculus via ADB after processing
```

### Understanding the Flags

| Flag | What it does | Increase to... | Decrease to... |
|------|--------------|----------------|----------------|
| `-s, --separation` | Controls how much the left/right eye images differ | Get stronger 3D pop, objects feel more "in your face" | Get subtler 3D, more comfortable for long viewing |
| `-d, --depth-strength` | Multiplies the depth effect | Exaggerate depth differences, dramatic effect | Flatten depth range, more uniform 3D |
| `--smooth` | Blurs depth map edges | Reduce chunky/jagged edges on subjects, softer look | Keep sharp depth boundaries, crisper but may have artifacts |
| `-q, --quality` | JPEG compression level | Get sharper image, larger file size | Smaller file, more compression artifacts |
| `-W, -H` | Output resolution | Higher quality on better headsets | Match lower-res headsets, smaller files |

### Recommended Starting Points

| Scenario | Settings |
|----------|----------|
| **First test** | `-s 60 --smooth 15` |
| **Comfortable viewing** | `-s 45 -d 0.8 --smooth 15` |
| **Dramatic 3D** | `-s 80 -d 1.3 --smooth 10` |
| **Sharp edges, risk artifacts** | `-s 60 --smooth 0` |
| **Quest 2/3 (higher res)** | `-s 60 -W 3840 -H 2160 --smooth 15` |

### batch_process.py

```
python batch_process.py <input_dir> <depth_dir> [options]

Options:
  -o, --output DIR         Output directory (default: ./output)
  -s, --separation PIXELS  Eye separation (default: 60)
  -d, --depth-strength N   Depth multiplier (default: 1.0)
  --smooth N               Smooth depth map edges, 0=off (default: 0)
  -w, --workers N          Parallel workers (default: CPU count - 1)
  --adb                    Auto-copy all outputs to Oculus via ADB
```

## Transfer to Oculus Go

### Automatic (via --adb flag)

```bash
# Single image - auto-copies after processing
python create_stereo.py input/image.png depth/image_depth.png -o output/ --adb

# Batch - auto-copies all outputs after processing
python batch_process.py input/ depth/ -o output/ --adb
```

### Manual via ADB

```bash
adb push output/ /sdcard/Download/
```

### Via USB

Copy files to `Download/` folder when Oculus Go is mounted.

## Output Format

- **Resolution:** 2560×1440 (1280×1440 per eye)
- **Format:** JPEG, 95% quality
- **Naming:** `*_180_LR.jpg` (auto-recognized by Oculus)

## Tips for Best Results

| Parameter | Subtle 3D | Normal 3D | Strong 3D |
|-----------|-----------|-----------|-----------|
| separation | 30-45 | 50-70 | 75-100 |
| depth-strength | 0.6-0.8 | 0.9-1.2 | 1.3-1.8 |
| smooth | 20-25 | 10-15 | 0-10 |

**Image generation tips:**
- Include foreground and background elements
- Avoid flat compositions
- Clear subjects work better than busy scenes
- Generate source images at 1280x720 or higher
- Scenes with depth layers (foreground/middle/background) work best

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Eye strain / feels wrong | Eyes were swapped in old script. Use updated create_stereo.py |
| Flat, no 3D effect | Increase `-s` separation (try 60-80) |
| Too intense / uncomfortable | Decrease `-s` separation (try 40-50) |
| Chunky/jagged edges on subject | Use `--smooth 15` or higher |
| CUDA OOM | Use `-m MiDaS_small` or set `CUDA_VISIBLE_DEVICES=` |
| Not 3D in headset | Check filename ends with `_180_LR.jpg`, select "3D 180" mode |
| ADB not finding device | Enable Developer Mode on headset, check `adb devices` |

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