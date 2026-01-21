# CUDA Build Issue - PyTorch Version Mismatch

**Date**: 2026-01-20
**Status**: ACTIVE BLOCKER
**Assigned**: build-agent (primary chat)

## Problem

PyTorch 2.10.0+cu128 (pre-release) has a known MSVC 2022 compatibility bug that prevents building CUDA extensions.

**Error**: Compilation fails when building `simple_knn` and `diff_gaussian_rasterization`

## Root Cause

- PyTorch 2.10.0+cu128 is a pre-release version
- MSVC 2022 has changed ABI/headers that conflict
- CUDA 12.8 is too new for the 3DGS extension code

## Solution Options

| Option | PyTorch Version | CUDA | Recommendation |
|--------|----------------|------|----------------|
| 1 | 2.5.1+cu118 | 11.8 | ✅ **RECOMMENDED** |
| 2 | 2.4.1+cu121 | 12.1 | Also stable |
| 3 | Compiler workaround | 12.8 | Risky |
| 4 | Skip for now | - | Document as prerequisite |

## Recommended Fix

```powershell
pip install torch==2.5.1+cu118 torchvision==0.20.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
```

**Why Option 1:**
- SuGaR and 3DGS were developed with CUDA 11.8
- Build scripts target CUDA 11.8
- Most stable combination
- Avoids MSVC 2022 compatibility issues

## After PyTorch Downgrade

1. Rebuild CUDA extensions:
   ```powershell
   .\scripts\build_cuda_extensions.ps1
   ```

2. Verify:
   ```python
   import simple_knn
   import diff_gaussian_rasterization
   print("CUDA extensions OK")
   ```

3. Run end-to-end test:
   ```bash
   sugar-pipeline run --images ./big_photoset_subset --output ./test_output --quality draft
   ```

## Swarm Coordination

- **Primary chat**: Handling the PyTorch downgrade and rebuild
- **Complement chat**: Completed validation, waiting for CUDA build
- **Sync point**: Both converge after successful CUDA extension build
