"""Gaussian Splatting and SuGaR trainer."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime
import logging

from .config import PipelineConfig
from .result import StageResult

logger = logging.getLogger(__name__)


class GaussianTrainer:
    """Train 3D Gaussian Splatting and SuGaR models.
    
    This wraps the SuGaR repository's training scripts.
    """
    
    def __init__(self, config: PipelineConfig, colmap_path: Path):
        self.config = config
        self.colmap_path = colmap_path
        self.output_path = config.output_path / "training"
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        # Find SuGaR installation
        self.sugar_path = self._find_sugar()
    
    def _find_sugar(self) -> Path:
        """Find SuGaR repository path."""
        # Check if installed as submodule
        possible_paths = [
            Path(__file__).parent.parent.parent.parent / "submodules" / "SuGaR",
            Path.home() / "SuGaR",
            Path("/opt/SuGaR"),
        ]

        for p in possible_paths:
            if (p / "train.py").exists() or (p / "train_full_pipeline.py").exists():
                return p

        raise RuntimeError(
            "SuGaR repository not found. Clone it with:\n"
            "  git clone https://github.com/Anttwo/SuGaR.git"
        )

    def _get_subprocess_env(self) -> dict:
        """Get environment variables with SuGaR added to PYTHONPATH."""
        env = os.environ.copy()
        sugar_path_str = str(self.sugar_path)
        gs_path_str = str(self.sugar_path / "gaussian_splatting")

        # Add SuGaR and gaussian_splatting to PYTHONPATH
        paths_to_add = [sugar_path_str, gs_path_str]
        pythonpath = os.pathsep.join(paths_to_add)

        if "PYTHONPATH" in env:
            env["PYTHONPATH"] = pythonpath + os.pathsep + env["PYTHONPATH"]
        else:
            env["PYTHONPATH"] = pythonpath

        return env
    
    def train_gaussian_splatting(self) -> StageResult:
        """Train vanilla 3D Gaussian Splatting."""
        start_time = datetime.now()
        
        try:
            gs_output = self.output_path / "gaussian_splatting"
            
            # Find 3DGS training script
            gs_train = self.sugar_path / "gaussian_splatting" / "train.py"
            if not gs_train.exists():
                gs_train = self.sugar_path / "submodules" / "gaussian-splatting" / "train.py"
            
            cmd = [
                sys.executable, str(gs_train),
                "-s", str(self.colmap_path),
                "-m", str(gs_output),
                "--iterations", str(self.config.get_gs_iterations()),
            ]

            logger.info(f"Training 3DGS for {self.config.get_gs_iterations()} iterations...")
            result = subprocess.run(
                cmd,
                check=True,
                env=self._get_subprocess_env(),
                cwd=str(self.sugar_path),
                capture_output=True,
                text=True
            )
            if result.stdout:
                logger.debug(result.stdout)
            if result.stderr:
                logger.debug(result.stderr)
            
            duration = datetime.now() - start_time
            
            return StageResult(
                name="gaussian_splatting",
                success=True,
                duration=duration,
                output_path=gs_output,
                metrics={
                    "iterations": self.config.get_gs_iterations()
                }
            )
            
        except subprocess.CalledProcessError as e:
            duration = datetime.now() - start_time
            error_msg = f"3DGS training failed: {e}"
            if e.stdout:
                error_msg += f"\nStdout: {e.stdout}"
            if e.stderr:
                error_msg += f"\nStderr: {e.stderr}"
            logger.error(error_msg)
            return StageResult(
                name="gaussian_splatting",
                success=False,
                duration=duration,
                error=error_msg
            )
        except Exception as e:
            duration = datetime.now() - start_time
            logger.error(f"3DGS training failed: {e}")
            return StageResult(
                name="gaussian_splatting",
                success=False,
                duration=duration,
                error=str(e)
            )

    def train_sugar(self, gs_model_path: Path) -> StageResult:
        """Train SuGaR on top of 3DGS model."""
        start_time = datetime.now()
        
        try:
            sugar_output = self.output_path / "sugar"
            
            # Use SuGaR's training script
            sugar_train = self.sugar_path / "train.py"
            
            cmd = [
                sys.executable, str(sugar_train),
                "-s", str(self.colmap_path),
                "-c", str(gs_model_path),
                "-o", str(sugar_output),
                "-r", self.config.regularization_type,
                "--iterations", str(self.config.get_sugar_iterations()),
            ]

            logger.info(f"Training SuGaR for {self.config.get_sugar_iterations()} iterations...")
            result = subprocess.run(
                cmd,
                check=True,
                env=self._get_subprocess_env(),
                cwd=str(self.sugar_path),
                capture_output=True,
                text=True
            )
            if result.stdout:
                logger.debug(result.stdout)
            if result.stderr:
                logger.debug(result.stderr)
            
            duration = datetime.now() - start_time
            
            return StageResult(
                name="sugar",
                success=True,
                duration=duration,
                output_path=sugar_output,
                metrics={
                    "iterations": self.config.get_sugar_iterations(),
                    "regularization": self.config.regularization_type
                }
            )
            
        except subprocess.CalledProcessError as e:
            duration = datetime.now() - start_time
            error_msg = f"SuGaR training failed: {e}"
            if e.stdout:
                error_msg += f"\nStdout: {e.stdout}"
            if e.stderr:
                error_msg += f"\nStderr: {e.stderr}"
            logger.error(error_msg)
            return StageResult(
                name="sugar",
                success=False,
                duration=duration,
                error=error_msg
            )
        except Exception as e:
            duration = datetime.now() - start_time
            logger.error(f"SuGaR training failed: {e}")
            return StageResult(
                name="sugar",
                success=False,
                duration=duration,
                error=str(e)
            )

    def train_full_pipeline(self) -> StageResult:
        """Run SuGaR's full training pipeline (3DGS + SuGaR in one)."""
        start_time = datetime.now()

        try:
            # Output is created in ./output/ relative to scene path
            # We'll look for it there after training
            output = self.colmap_path / "output"

            # Use full pipeline script
            full_pipeline = self.sugar_path / "train_full_pipeline.py"

            cmd = [
                sys.executable, str(full_pipeline),
                "-s", str(self.colmap_path),
                "-r", self.config.regularization_type,
                "--export_obj", "True",
            ]

            # Use refinement_time for quality control instead of gs_iterations
            if self.config.quality.value == "draft":
                cmd.extend(["--refinement_time", "short"])
                cmd.extend(["--low_poly", "True"])
            elif self.config.quality.value == "ultra":
                cmd.extend(["--refinement_time", "long"])
                cmd.extend(["--high_poly", "True"])

            logger.info("Running full SuGaR pipeline...")
            result = subprocess.run(
                cmd,
                check=True,
                env=self._get_subprocess_env(),
                cwd=str(self.sugar_path),
                capture_output=True,
                text=True
            )
            if result.stdout:
                logger.debug(result.stdout)
            if result.stderr:
                logger.debug(result.stderr)
            
            duration = datetime.now() - start_time
            
            return StageResult(
                name="full_pipeline",
                success=True,
                duration=duration,
                output_path=output,
                metrics={
                    "gs_iterations": self.config.get_gs_iterations(),
                    "regularization": self.config.regularization_type
                }
            )
            
        except subprocess.CalledProcessError as e:
            duration = datetime.now() - start_time
            error_msg = f"Full pipeline failed: {e}"
            if e.stdout:
                error_msg += f"\nStdout: {e.stdout}"
            if e.stderr:
                error_msg += f"\nStderr: {e.stderr}"
            logger.error(error_msg)
            return StageResult(
                name="full_pipeline",
                success=False,
                duration=duration,
                error=error_msg
            )
        except Exception as e:
            duration = datetime.now() - start_time
            logger.error(f"Full pipeline failed: {e}")
            return StageResult(
                name="full_pipeline",
                success=False,
                duration=duration,
                error=str(e)
            )
