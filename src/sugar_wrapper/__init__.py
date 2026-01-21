"""SuGaR Pipeline Wrapper - Production mesh extraction from Gaussian Splatting."""

import os
import sys

# Configure CUDA DLL loading on Windows (must be done before any torch imports)
if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    cuda_paths = [
        os.environ.get("CUDA_HOME"),
        os.environ.get("CUDA_PATH"),
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8",
    ]
    for cuda_path in cuda_paths:
        if cuda_path and os.path.isdir(cuda_path):
            cuda_bin = os.path.join(cuda_path, "bin")
            if os.path.isdir(cuda_bin):
                os.add_dll_directory(cuda_bin)
                break

from .pipeline.config import PipelineConfig
from .pipeline.runner import SuGaRPipeline
from .pipeline.result import PipelineResult

__version__ = "0.1.0"
__all__ = ["SuGaRPipeline", "PipelineConfig", "PipelineResult"]
