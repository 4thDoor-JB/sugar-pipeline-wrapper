"""COLMAP runner for structure-from-motion."""

import subprocess
import shutil
from pathlib import Path
from typing import Optional
from datetime import datetime, timedelta
import logging

from .result import StageResult

logger = logging.getLogger(__name__)


class COLMAPRunner:
    """Run COLMAP structure-from-motion pipeline.
    
    This handles:
    1. Feature extraction
    2. Feature matching
    3. Sparse reconstruction
    4. (Optional) Dense reconstruction
    """
    
    def __init__(
        self,
        images_path: Path,
        output_path: Path,
        gpu_id: int = 0,
        use_gpu: bool = True
    ):
        self.images_path = Path(images_path)
        self.output_path = Path(output_path)
        self.gpu_id = gpu_id
        self.use_gpu = use_gpu
        
        # Check COLMAP installation
        self.colmap_path = self._find_colmap()

        # Get COLMAP lib directory for DLL loading
        self.colmap_lib = self.colmap_path.parent.parent / "lib"
        self._colmap_env = self._setup_colmap_env()
        
    def _find_colmap(self) -> Path:
        """Find COLMAP executable.

        Search order:
        1. Local project path (relative to project root)
        2. System PATH
        3. Common system installation locations
        """
        # Get project root (assumes this file is at src/sugar_wrapper/pipeline/)
        project_root = Path(__file__).resolve().parent.parent.parent.parent

        # Local project path (highest priority)
        local_colmap = project_root / "colmap" / "COLMAP-3.9.1-windows-cuda" / "bin" / "colmap.exe"
        if local_colmap.exists():
            logger.info(f"Found COLMAP at local project path: {local_colmap}")
            return local_colmap

        # Check system PATH
        colmap = shutil.which("colmap")
        if colmap:
            return Path(colmap)

        # Check common system installation locations
        common_paths = [
            # Linux paths
            Path("/usr/local/bin/colmap"),
            Path("/usr/bin/colmap"),
            # Windows paths
            Path("C:/Program Files/COLMAP/colmap.exe"),
            Path("C:/COLMAP/colmap.exe"),
            # Additional local project paths (alternative versions)
            project_root / "colmap" / "bin" / "colmap.exe",
            project_root / "colmap" / "colmap.exe",
        ]

        for p in common_paths:
            if p.exists():
                logger.info(f"Found COLMAP at: {p}")
                return p

        raise RuntimeError(
            "COLMAP not found. Install with:\n"
            "  Ubuntu: sudo apt-get install colmap\n"
            "  macOS: brew install colmap\n"
            "  Windows: Download from https://colmap.github.io/\n"
            f"  Or place COLMAP at: {local_colmap}"
        )

    def _setup_colmap_env(self) -> dict:
        """Set up environment for COLMAP execution (adds lib dir to PATH on Windows)."""
        import os
        env = os.environ.copy()
        if self.colmap_lib.exists():
            # Add COLMAP lib directory to PATH for DLL loading
            lib_path = str(self.colmap_lib)
            plugins_path = str(self.colmap_lib / "plugins")
            current_path = env.get("PATH", "")
            env["PATH"] = f"{lib_path};{plugins_path};{current_path}"
            env["QT_PLUGIN_PATH"] = plugins_path
            logger.debug(f"Added COLMAP lib to PATH: {lib_path}")
        return env
    
    def run(self, quality: str = "medium") -> StageResult:
        """Run full COLMAP pipeline.
        
        Args:
            quality: Quality preset (low/medium/high)
            
        Returns:
            StageResult with sparse reconstruction path
        """
        start_time = datetime.now()
        
        try:
            # Create output directories
            database_path = self.output_path / "database.db"
            sparse_path = self.output_path / "sparse"
            sparse_path.mkdir(parents=True, exist_ok=True)
            
            # Feature extraction
            logger.info("Running feature extraction...")
            self._run_feature_extractor(database_path, quality)
            
            # Feature matching
            logger.info("Running feature matching...")
            self._run_matcher(database_path, quality)
            
            # Sparse reconstruction
            logger.info("Running sparse reconstruction...")
            self._run_mapper(database_path, sparse_path)
            
            # Convert to text format (for 3DGS compatibility)
            logger.info("Converting to text format...")
            self._convert_to_text(sparse_path)
            
            duration = datetime.now() - start_time
            
            return StageResult(
                name="colmap",
                success=True,
                duration=duration,
                output_path=self.output_path,
                metrics={
                    "num_images": len(list(self.images_path.glob("*.[jJ][pP][gG]"))) + 
                                  len(list(self.images_path.glob("*.[pP][nN][gG]"))),
                    "sparse_models": len(list(sparse_path.glob("*")))
                }
            )
            
        except Exception as e:
            duration = datetime.now() - start_time
            logger.error(f"COLMAP failed: {e}")
            return StageResult(
                name="colmap",
                success=False,
                duration=duration,
                error=str(e)
            )
    
    def _run_feature_extractor(self, database_path: Path, quality: str) -> None:
        """Extract features from images."""
        cmd = [
            str(self.colmap_path), "feature_extractor",
            "--database_path", str(database_path),
            "--image_path", str(self.images_path),
        ]
        
        if self.use_gpu:
            cmd.extend(["--SiftExtraction.use_gpu", "1"])
            cmd.extend(["--SiftExtraction.gpu_index", str(self.gpu_id)])
        
        # Quality settings
        if quality == "high":
            cmd.extend(["--SiftExtraction.max_num_features", "16384"])
        elif quality == "low":
            cmd.extend(["--SiftExtraction.max_num_features", "4096"])
        
        subprocess.run(cmd, check=True, capture_output=True, env=self._colmap_env)

    def _run_matcher(self, database_path: Path, quality: str) -> None:
        """Match features between images."""
        cmd = [
            str(self.colmap_path), "exhaustive_matcher",
            "--database_path", str(database_path),
        ]
        
        if self.use_gpu:
            cmd.extend(["--SiftMatching.use_gpu", "1"])
            cmd.extend(["--SiftMatching.gpu_index", str(self.gpu_id)])

        subprocess.run(cmd, check=True, capture_output=True, env=self._colmap_env)

    def _run_mapper(self, database_path: Path, sparse_path: Path) -> None:
        """Run sparse reconstruction."""
        cmd = [
            str(self.colmap_path), "mapper",
            "--database_path", str(database_path),
            "--image_path", str(self.images_path),
            "--output_path", str(sparse_path),
        ]

        subprocess.run(cmd, check=True, capture_output=True, env=self._colmap_env)
    
    def _convert_to_text(self, sparse_path: Path) -> None:
        """Convert binary COLMAP output to text format."""
        # Find the model (usually in sparse/0/)
        model_path = sparse_path / "0"
        if not model_path.exists():
            # Try to find any model
            models = list(sparse_path.glob("*"))
            if models:
                model_path = models[0]
            else:
                raise RuntimeError("No sparse model found")
        
        # Convert to text
        cmd = [
            str(self.colmap_path), "model_converter",
            "--input_path", str(model_path),
            "--output_path", str(model_path),
            "--output_type", "TXT"
        ]

        subprocess.run(cmd, check=True, capture_output=True, env=self._colmap_env)
