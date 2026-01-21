# SuGaR Pipeline Wrapper

**Production wrapper for SuGaR mesh extraction from Gaussian Splatting.**

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

This project provides a production-ready CLI and Python API wrapper around the [SuGaR research code](https://github.com/Anttwo/SuGaR), making it easy to go from source images to textured mesh exports.

**Pipeline**: Source Images → COLMAP → 3DGS Training → SuGaR Optimization → Mesh Export

## Features

- 🚀 **One-command pipeline**: From images to FBX in a single call
- 📸 **Automatic COLMAP**: Structure-from-motion handled internally
- 🎨 **Multiple export formats**: FBX, GLB, OBJ with textures
- ⚡ **GPU optimized**: Full CUDA acceleration
- 📊 **Quality metrics**: Automatic mesh quality reporting

## Installation (Windows)

### Prerequisites

1. **CUDA Toolkit 11.8** (must match PyTorch)
   - Download: https://developer.nvidia.com/cuda-11-8-0-download-archive
   - Select: Windows → x86_64 → 11 → exe (local)
   - Install to default location

2. **Visual Studio Build Tools 2022**
   - Download: https://visualstudio.microsoft.com/visual-cpp-build-tools/
   - Install with **"Desktop development with C++"** workload

3. **COLMAP** (for SfM processing)
   - Download: https://github.com/colmap/colmap/releases
   - Add to PATH

### Setup

```powershell
# Clone with submodules
git clone --recursive https://github.com/jordonbennett/Gaussian_sugar.git
cd Gaussian_sugar

# Create virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install PyTorch with CUDA 11.8
pip install torch==2.1.0+cu118 torchvision==0.16.0+cu118 -f https://download.pytorch.org/whl/cu118

# Install base requirements
pip install -r requirements.txt  # or: pip install -e .

# Check prerequisites
.\scripts\check_prerequisites.ps1

# Build CUDA extensions (simple-knn, diff-gaussian-rasterization)
.\scripts\build_cuda_extensions.ps1
```

### Verify Installation

```powershell
python -c "import simple_knn; print('simple_knn OK')"
python -c "import diff_gaussian_rasterization; print('diff_gaussian_rasterization OK')"
```

## Quick Start

```bash
# Full pipeline from images
sugar-pipeline run \
    --images ./my_scan/ \
    --output ./output/ \
    --format fbx

# With existing COLMAP data
sugar-pipeline run \
    --colmap ./colmap_output/ \
    --output ./output/ \
    --quality high
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `run` | Full pipeline (images → mesh) |
| `colmap` | Run COLMAP only |
| `train` | Train 3DGS + SuGaR |
| `extract` | Extract mesh from trained model |
| `export` | Export mesh to format |
| `status` | Check GPU/dependency status |

## Quality Presets

| Preset | Training Iters | Mesh Resolution | Time (est.) |
|--------|---------------|-----------------|-------------|
| `draft` | 3000 | 256k tris | ~5 min |
| `medium` | 7000 | 500k tris | ~15 min |
| `high` | 15000 | 1M tris | ~30 min |
| `ultra` | 30000 | 2M tris | ~60 min |

## Requirements

- Python 3.10
- CUDA Toolkit 11.8
- PyTorch 2.1.0+cu118
- NVIDIA GPU with 8GB+ VRAM
- Visual Studio Build Tools 2022 (Windows)
- COLMAP

## Python API

```python
from sugar_wrapper import SuGaRPipeline, PipelineConfig

config = PipelineConfig(
    images_path="./my_scan",
    output_path="./output",
    quality="high"
)

pipeline = SuGaRPipeline(config)
result = pipeline.run()

print(f"Mesh saved to: {result.mesh_path}")
print(f"Vertices: {result.vertex_count:,}")
```

## Troubleshooting

### CUDA extension build fails
- Ensure CUDA 11.8 is installed (not 12.x)
- Ensure VS Build Tools has C++ workload
- Check `CUDA_HOME` environment variable points to CUDA 11.8

### Import errors after build
- Rebuild with: `pip install --force-reinstall .` in the submodule directories
- Check PyTorch CUDA version matches: `python -c "import torch; print(torch.version.cuda)"`

### Out of memory
- Use `--quality draft` or `medium`
- Reduce image resolution
- Close other GPU applications

## License

MIT License - see [LICENSE](LICENSE) for details.

## Credits

- [SuGaR](https://github.com/Anttwo/SuGaR) by Antoine Guédon et al. (CVPR 2024)
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)

## Related Projects

- [Splat Texture Baker](https://github.com/jordonbennett/Gaussian_texture) - Texture baking from splats
- [2DGS Mesh Pipeline](https://github.com/jordonbennett/Gaussian_2DGS) - Highest quality geometry
