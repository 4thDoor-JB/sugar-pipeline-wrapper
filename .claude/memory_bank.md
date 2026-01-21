# SuGaR Pipeline Wrapper - Agent Memory Bank

> **Purpose**: Central knowledge base for AI agents working on this project.
> **Last Updated**: 2025-01-20

---

## 1. PROJECT OVERVIEW

### Project Identity
- **Name**: SuGaR Pipeline Wrapper
- **Version**: 0.1.0
- **License**: MIT
- **Author**: Jordon Bennett

### Goal
Convert source images into production-ready textured 3D meshes using an automated pipeline that orchestrates COLMAP, 3D Gaussian Splatting, and SuGaR mesh extraction.

### Tech Stack
| Component | Technology | Version |
|-----------|-----------|---------|
| Language | Python | 3.10+ |
| Deep Learning | PyTorch | 2.5.1+cu118 (recommended) |
| GPU Compute | CUDA Toolkit | 11.8 |
| SfM | COLMAP | Latest |
| 3D Reconstruction | 3D Gaussian Splatting | Submodule |
| Mesh Extraction | SuGaR | Submodule |
| Mesh Processing | trimesh | 3.9+ |
| CLI Framework | Click | 8.0+ |

### Key Dependencies
```
torch>=2.0 (with CUDA 11.8)
numpy, scipy, pillow
trimesh (mesh I/O and processing)
click (CLI)
pyyaml (config files)
opencv-python (image processing)
```

---

## 2. ARCHITECTURE

### Pipeline Stages

```
                    STAGE 1              STAGE 2              STAGE 3              STAGE 4
                 +-----------+       +-------------+       +-----------+       +-------------+
  Source    ---> |  COLMAP   | --->  |    3DGS     | --->  |   SuGaR   | --->  |    Mesh     |
  Images         | (SfM)     |       |  Training   |       | Optimize  |       |   Export    |
                 +-----------+       +-------------+       +-----------+       +-------------+
                       |                   |                    |                    |
                       v                   v                    v                    v
                 sparse/0/           point_cloud/          sugar_model/         mesh.glb
                 cameras.txt         iteration_*/          *.ply                mesh.fbx
                 images.txt          point_cloud.ply                            mesh.obj
```

### Data Flow Diagram (ASCII)

```
INPUT                    PROCESSING                           OUTPUT
=====                    ==========                           ======

./images/           +------------------+
  *.jpg  ---------> |    COLMAP        |
  *.png             | feature_extractor|
                    | exhaustive_match |
                    | mapper           |
                    +--------+---------+
                             |
                             v
                    +------------------+
./colmap/           |  sparse/0/       |
  database.db       |    cameras.bin   |
                    |    images.bin    |
                    |    points3D.bin  |
                    +--------+---------+
                             |
                             v
                    +------------------+
                    |  3DGS Training   |
                    |  train.py        |
                    |  7000-30000 iter |
                    +--------+---------+
                             |
                             v
./training/         +------------------+
  gaussian_splatting|  point_cloud/    |
                    |    *.ply         |
                    +--------+---------+
                             |
                             v
                    +------------------+
                    |  SuGaR Pipeline  |
                    | train_full_pipe  |
                    | coarse + refine  |
                    +--------+---------+
                             |
                             v
./training/         +------------------+
  sugar/            |  SuGaR Model     |
                    |    *.ply mesh    |
                    |    textures/     |
                    +--------+---------+
                             |
                             v
                    +------------------+
                    |  Mesh Export     |        ./output/mesh/
                    |  decimation      | -----> mesh.glb
                    |  format convert  |        mesh.fbx
                    +------------------+        mesh.obj
```

### Key Files and Their Purposes

```
C:\Users\jordo\dev\Gaussian_sugar\
|
+-- src/sugar_wrapper/
|   +-- __init__.py              # Package exports (SuGaRPipeline, PipelineConfig)
|   +-- cli.py                   # Click CLI: run, colmap, status commands
|   +-- pipeline/
|       +-- __init__.py          # Pipeline module exports
|       +-- config.py            # PipelineConfig, QualityPreset, ExportFormat
|       +-- result.py            # StageResult, PipelineResult containers
|       +-- runner.py            # SuGaRPipeline - main orchestrator
|       +-- colmap_runner.py     # COLMAPRunner - SfM stage
|       +-- trainer.py           # GaussianTrainer - 3DGS/SuGaR training
|       +-- mesh_extractor.py    # MeshExtractor - export stage
|
+-- submodules/SuGaR/            # SuGaR research code (submodule)
|   +-- train.py                 # SuGaR training entry
|   +-- train_full_pipeline.py   # Combined 3DGS+SuGaR training
|   +-- extract_mesh.py          # Mesh extraction
|   +-- gaussian_splatting/      # 3DGS code
|       +-- train.py             # 3DGS training
|       +-- submodules/
|           +-- simple-knn/      # CUDA extension (needs build)
|           +-- diff-gaussian-rasterization/  # CUDA extension (needs build)
|
+-- scripts/
|   +-- build_cuda_extensions.ps1   # Build CUDA extensions (Windows)
|   +-- check_prerequisites.ps1     # Verify CUDA/VS setup
|   +-- setup_cuda_build.ps1        # Environment setup
|
+-- pyproject.toml               # Package metadata, dependencies
+-- README.md                    # User documentation
```

### Class Hierarchy

```
SuGaRPipeline (runner.py)
    |-- PipelineConfig (config.py)
    |-- PipelineResult (result.py)
    |-- COLMAPRunner (colmap_runner.py)
    |-- GaussianTrainer (trainer.py)
    +-- MeshExtractor (mesh_extractor.py)
```

---

## 3. CURRENT STATE

### MVP Status: ~70% Complete

#### Completed Features
- [x] Project structure and packaging
- [x] CLI with Click (run, colmap, status commands)
- [x] PipelineConfig with quality presets
- [x] COLMAP integration (feature extraction, matching, mapping)
- [x] 3DGS training wrapper
- [x] SuGaR training wrapper (full pipeline mode)
- [x] Basic mesh extraction with trimesh
- [x] GLB/OBJ/PLY export
- [x] Result tracking and JSON output
- [x] CUDA extension build scripts (Windows)
- [x] README with installation instructions

#### Blockers Fixed
1. **ModuleNotFoundError: simple_knn** - Created build_cuda_extensions.ps1
2. **ModuleNotFoundError: diff_gaussian_rasterization** - Same script
3. **CUDA path issues** - Scripts set CUDA_HOME/CUDA_PATH properly
4. **VS Build Tools detection** - check_prerequisites.ps1 validates

#### Remaining Work
- [ ] **FBX Export**: Requires Blender or proprietary SDK
- [ ] **Texture Baking**: UV unwrapping and texture atlas generation
- [ ] **Quality Metrics**: PSNR/SSIM/LPIPS computation
- [ ] **Train Command**: Separate CLI command for training only
- [ ] **Extract Command**: Separate CLI command for extraction only
- [ ] **Export Command**: Format conversion standalone
- [ ] **Progress Callbacks**: Real-time progress reporting
- [ ] **Error Recovery**: Resume from failed stages
- [ ] **Unit Tests**: pytest coverage
- [ ] **Linux Support**: Build scripts for Ubuntu

---

## 4. AGENT ROLES

### pipeline-architect
**Responsibility**: System design, data flow, API design
**Focus Areas**:
- Pipeline orchestration in runner.py
- Config schema in config.py
- Result containers in result.py
- Error handling patterns
- Stage dependencies

**Key Patterns**:
```python
# Stage result pattern
result = StageResult(name="stage", success=True, duration=..., output_path=...)
self.result.add_stage(result)
if not result.success:
    return None
```

---

### colmap-specialist
**Responsibility**: COLMAP integration and SfM quality
**Focus Areas**:
- colmap_runner.py
- Feature extraction settings
- Matcher configuration (exhaustive vs sequential)
- Sparse reconstruction quality
- Camera model selection

**Key Commands**:
```bash
colmap feature_extractor --database_path ... --image_path ...
colmap exhaustive_matcher --database_path ...
colmap mapper --database_path ... --image_path ... --output_path ...
colmap model_converter --input_path ... --output_path ... --output_type TXT
```

---

### training-specialist
**Responsibility**: 3DGS and SuGaR training optimization
**Focus Areas**:
- trainer.py
- Iteration counts per quality preset
- Regularization types (dn_consistency, sdf, density)
- Memory optimization
- Training convergence

**Quality Presets**:
| Preset | 3DGS Iters | SuGaR Iters | Mesh Resolution |
|--------|-----------|-------------|-----------------|
| draft  | 3,000     | 2,000       | 256k faces      |
| medium | 7,000     | 5,000       | 500k faces      |
| high   | 15,000    | 10,000      | 1M faces        |
| ultra  | 30,000    | 20,000      | 2M faces        |

---

### mesh-specialist
**Responsibility**: Mesh extraction, decimation, and geometry
**Focus Areas**:
- mesh_extractor.py
- Quadric decimation (trimesh)
- Mesh repair and cleaning
- Normal computation
- Vertex welding

**Key Operations**:
```python
mesh = trimesh.load(path)
decimated = mesh.simplify_quadric_decimation(target_faces)
mesh.export("output.glb")
```

---

### texture-specialist
**Responsibility**: UV mapping, texture baking, material export
**Focus Areas**:
- Texture atlas generation
- UV unwrapping strategies
- Texture resolution handling
- Material format compatibility
- Embedded vs external textures

**Texture Resolution by Preset**:
| Preset | Resolution |
|--------|-----------|
| draft  | 1024x1024 |
| medium | 2048x2048 |
| high   | 4096x4096 |
| ultra  | 4096x4096 |

---

### test-runner
**Responsibility**: Testing, validation, CI/CD
**Focus Areas**:
- pytest test suite
- Integration tests (full pipeline)
- Unit tests (individual components)
- Fixture data management
- Coverage reporting

**Test Structure**:
```
tests/
  test_config.py
  test_colmap_runner.py
  test_trainer.py
  test_mesh_extractor.py
  test_pipeline_integration.py
  fixtures/
    sample_images/
    sample_colmap/
```

---

### build-specialist
**Responsibility**: CUDA extensions, packaging, distribution
**Focus Areas**:
- build_cuda_extensions.ps1
- simple-knn build
- diff-gaussian-rasterization build
- CUDA/PyTorch version matching
- Cross-platform builds

**Build Commands (Windows)**:
```powershell
$env:CUDA_HOME = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
cd submodules\SuGaR\gaussian_splatting\submodules\simple-knn
pip install .
cd ..\diff-gaussian-rasterization
pip install .
```

**Verify Build**:
```python
import simple_knn
import diff_gaussian_rasterization
```

---

### docs-writer
**Responsibility**: Documentation, examples, API reference
**Focus Areas**:
- README.md
- API documentation
- CLI help text
- Troubleshooting guides
- Example code

---

## 5. KEY DECISIONS

### Why GLB over FBX for MVP

| Factor | GLB | FBX |
|--------|-----|-----|
| Open Standard | Yes (Khronos) | No (Autodesk proprietary) |
| Library Support | trimesh native | Requires Blender/SDK |
| Web Compatibility | Yes (three.js, etc.) | No |
| Embedded Textures | Yes | Yes |
| Animation Support | Yes | Yes |
| File Size | Compact (binary) | Larger |

**Decision**: GLB is the default MVP format because:
1. trimesh exports GLB natively without external dependencies
2. FBX requires Blender subprocess or proprietary FBX SDK
3. GLB works in web viewers, game engines (Unity, Unreal), Blender
4. Can convert GLB -> FBX with Blender as post-process

**FBX Fallback Strategy**:
```python
# In mesh_extractor.py
def _export_fbx(self, mesh, output_path):
    # 1. Export as GLB first
    glb_path = output_path.with_suffix('.glb')
    mesh.export(str(glb_path))

    # 2. Try Blender conversion
    blender = shutil.which("blender")
    if blender:
        # Run Blender in background to convert
        subprocess.run([blender, "--background", "--python-expr", conversion_script])
```

---

### Texture Baking Approach

**Current State**: SuGaR outputs meshes with vertex colors or per-face textures.

**Target Approach**:
1. **UV Unwrapping**: Use trimesh or xatlas for automatic UV generation
2. **Texture Atlas**: Bake vertex colors / rendered views to UV atlas
3. **Resolution**: Match quality preset (1024 to 4096)

**Implementation Options**:
| Method | Pros | Cons |
|--------|------|------|
| Vertex Colors | Simple, built-in | Low detail, large files |
| xatlas UV | Fast, automatic | External dependency |
| Blender Bake | High quality | Slow, subprocess |
| nvdiffrast | GPU accelerated | Complex setup |

**Recommended**: xatlas for UV unwrapping + simple projection baking.

---

### Quality Presets

**Design Rationale**:
- **draft**: Quick preview, testing pipeline, low VRAM
- **medium**: Good balance for most scans (default)
- **high**: Production quality, longer wait acceptable
- **ultra**: Maximum quality, research/archival use

**VRAM Requirements**:
| Preset | Est. VRAM | Recommended GPU |
|--------|----------|-----------------|
| draft  | 4 GB     | GTX 1070        |
| medium | 6 GB     | RTX 2060        |
| high   | 8 GB     | RTX 3070        |
| ultra  | 12 GB    | RTX 3090/4090   |

---

## 6. COMMON ISSUES AND SOLUTIONS

### ModuleNotFoundError: No module named 'simple_knn'

**Cause**: CUDA extension not built.

**Solution**:
```powershell
# Windows
.\scripts\build_cuda_extensions.ps1

# Or manually:
cd submodules\SuGaR\gaussian_splatting\submodules\simple-knn
pip install .
```

**Verification**:
```python
import simple_knn
print("OK")
```

---

### ModuleNotFoundError: No module named 'diff_gaussian_rasterization'

**Cause**: CUDA extension not built.

**Solution**: Same as simple_knn above, but for diff-gaussian-rasterization directory.

---

### CUDA Extension Build Fails: "CUDA_HOME not set"

**Cause**: Environment variable not configured.

**Solution**:
```powershell
$env:CUDA_HOME = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
$env:CUDA_PATH = $env:CUDA_HOME
$env:PATH = "$env:CUDA_HOME\bin;$env:PATH"
```

**Persistent Fix**: Add to system environment variables.

---

### Build Error: "cl.exe not found"

**Cause**: Visual Studio Build Tools not installed or not in PATH.

**Solution**:
1. Install Visual Studio Build Tools 2022
2. Select "Desktop development with C++" workload
3. Run build from "x64 Native Tools Command Prompt"

**Or use vcvars**:
```powershell
& "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
```

---

### CUDA Version Mismatch

**Symptom**: `RuntimeError: CUDA error: no kernel image is available for execution`

**Cause**: CUDA Toolkit version doesn't match PyTorch CUDA version.

**Solution**:
```python
# Check PyTorch CUDA version
import torch
print(torch.version.cuda)  # Should be 11.8
```

If mismatch, reinstall PyTorch:
```bash
pip install torch==2.1.0+cu118 -f https://download.pytorch.org/whl/cu118
```

---

### Path Handling on Windows

**Issue**: Forward slashes vs backslashes, spaces in paths.

**Solution**: Always use pathlib.Path:
```python
from pathlib import Path

# Good
output = Path("C:/Users/jordo/dev/output")
output = config.output_path / "mesh"  # Uses correct separator

# Bad
output = "C:\\Users\\jordo\\dev\\output"  # Escape issues
```

---

### Out of Memory (OOM) During Training

**Symptoms**: CUDA out of memory, process killed.

**Solutions**:
1. Use lower quality preset: `--quality draft`
2. Reduce image resolution before pipeline
3. Set PyTorch memory fraction:
   ```python
   torch.cuda.set_per_process_memory_fraction(0.8)
   ```
4. Enable gradient checkpointing (if supported)

---

### COLMAP Fails with "No good initial pair"

**Cause**: Not enough feature matches between images.

**Solutions**:
1. Ensure 70%+ overlap between consecutive images
2. Use more images (minimum 20-30)
3. Avoid motion blur, ensure good lighting
4. Try sequential matcher for ordered images:
   ```python
   cmd = [colmap, "sequential_matcher", "--database_path", ...]
   ```

---

## 7. ENVIRONMENT SETUP CHECKLIST

```
[ ] Python 3.10 installed
[ ] CUDA Toolkit 11.8 installed (NOT 12.x)
[ ] Visual Studio Build Tools 2022 with C++
[ ] COLMAP installed and in PATH
[ ] PyTorch 2.1.0+cu118 installed
[ ] CUDA extensions built (simple-knn, diff-gaussian-rasterization)
[ ] Verify with: sugar-pipeline status
```

---

## 8. QUICK REFERENCE

### CLI Commands
```bash
sugar-pipeline run -i ./images -o ./output -q high
sugar-pipeline colmap -i ./images -o ./colmap
sugar-pipeline status
```

### Python API
```python
from sugar_wrapper import SuGaRPipeline, PipelineConfig, QualityPreset

config = PipelineConfig(
    images_path="./images",
    output_path="./output",
    quality=QualityPreset.HIGH,
)
result = SuGaRPipeline(config).run()
```

### Key Paths
```
Project Root:    C:\Users\jordo\dev\Gaussian_sugar
Source Code:     C:\Users\jordo\dev\Gaussian_sugar\src\sugar_wrapper
SuGaR Submodule: C:\Users\jordo\dev\Gaussian_sugar\submodules\SuGaR
Build Scripts:   C:\Users\jordo\dev\Gaussian_sugar\scripts
```

---

## 9. RELATED DOCUMENTATION

- [SuGaR Paper](https://anttwo.github.io/sugar/) - CVPR 2024
- [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
- [COLMAP Documentation](https://colmap.github.io/tutorial.html)
- [trimesh Documentation](https://trimsh.org/)

---

*This memory bank is the single source of truth for agents working on this project.*
