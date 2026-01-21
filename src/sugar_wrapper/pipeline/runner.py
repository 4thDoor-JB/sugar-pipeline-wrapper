"""Main pipeline runner."""

from pathlib import Path
from typing import Optional
from datetime import datetime
import logging

from .config import PipelineConfig
from .result import PipelineResult, StageResult
from .colmap_runner import COLMAPRunner
from .trainer import GaussianTrainer
from .mesh_extractor import MeshExtractor

logger = logging.getLogger(__name__)


class SuGaRPipeline:
    """Main SuGaR pipeline orchestrator.
    
    Runs the full pipeline from images to mesh:
    1. COLMAP (structure-from-motion)
    2. 3D Gaussian Splatting training
    3. SuGaR optimization
    4. Mesh extraction and export
    
    Example:
        >>> config = PipelineConfig(
        ...     images_path="./my_scan",
        ...     output_path="./output",
        ...     quality=QualityPreset.HIGH
        ... )
        >>> pipeline = SuGaRPipeline(config)
        >>> result = pipeline.run()
        >>> print(result.mesh_path)
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.result = PipelineResult(success=True)
        
        # Create output directory
        config.output_path.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self._setup_logging()
    
    def _setup_logging(self) -> None:
        """Configure logging."""
        log_file = self.config.output_path / "pipeline.log"
        
        logging.basicConfig(
            level=logging.INFO if self.config.verbose else logging.WARNING,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
    
    def run(self) -> PipelineResult:
        """Run the full pipeline.
        
        Returns:
            PipelineResult with mesh path and metrics
        """
        start_time = datetime.now()
        
        logger.info("=" * 50)
        logger.info("Starting SuGaR Pipeline")
        logger.info(f"Quality: {self.config.quality.value}")
        logger.info(f"Output: {self.config.output_path}")
        logger.info("=" * 50)
        
        try:
            # Stage 1: COLMAP (if needed)
            colmap_path = self._run_colmap()
            if not colmap_path:
                return self.result

            # Stage 2: Training (3DGS + SuGaR)
            sugar_model_path = self._run_training(colmap_path)
            if not sugar_model_path:
                return self.result

            # Find GS checkpoint for texture extraction
            gs_checkpoint_path = self._find_gs_checkpoint(sugar_model_path)

            # Stage 3: Mesh extraction (with texture)
            mesh_path = self._run_extraction(
                sugar_model_path,
                colmap_path=colmap_path,
                gs_checkpoint_path=gs_checkpoint_path
            )
            if not mesh_path:
                return self.result

            # Success!
            self.result.mesh_path = mesh_path
            self.result.success = True
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            self.result.success = False
        
        finally:
            self.result.total_duration = datetime.now() - start_time
            logger.info(self.result.get_summary())
            
            # Save result to JSON
            self._save_result()
        
        return self.result
    
    def _run_colmap(self) -> Optional[Path]:
        """Run COLMAP stage."""
        # If COLMAP data already provided, skip
        if self.config.colmap_path:
            logger.info("Using existing COLMAP data")
            return self.config.colmap_path
        
        # Run COLMAP
        logger.info("Running COLMAP...")
        runner = COLMAPRunner(
            images_path=self.config.images_path,
            output_path=self.config.output_path / "colmap",
            gpu_id=self.config.gpu_id
        )
        
        result = runner.run(quality=self.config.quality.value)
        self.result.add_stage(result)
        
        if not result.success:
            return None
        
        return result.output_path
    
    def _run_training(self, colmap_path: Path) -> Optional[Path]:
        """Run training stage."""
        logger.info("Running training...")
        trainer = GaussianTrainer(self.config, colmap_path)

        # Use full pipeline (more efficient)
        result = trainer.train_full_pipeline()
        self.result.add_stage(result)

        if not result.success:
            return None

        return result.output_path

    def _find_gs_checkpoint(self, sugar_model_path: Path) -> Optional[Path]:
        """Find the Gaussian Splatting checkpoint directory.

        The GS checkpoint is typically created during training and is needed
        for texture extraction from refined SuGaR models.

        Args:
            sugar_model_path: Path to the SuGaR model output directory.

        Returns:
            Path to the GS checkpoint directory, or None if not found.
        """
        # Common locations for GS checkpoints
        search_paths = [
            sugar_model_path / "gaussian_splatting",
            sugar_model_path.parent / "gaussian_splatting",
            self.config.output_path / "training" / "gaussian_splatting",
            self.config.output_path / "gaussian_splatting",
        ]

        for path in search_paths:
            if path.exists() and (path / "point_cloud").exists():
                logger.debug(f"Found GS checkpoint at: {path}")
                return path

        # Search for point_cloud directories that indicate a GS checkpoint
        for pattern in ["**/point_cloud", "**/iteration_*"]:
            matches = list(sugar_model_path.rglob(pattern.replace("**/", "")))
            if matches:
                # Return the parent directory containing point_cloud
                return matches[0].parent if matches[0].name == "point_cloud" else matches[0].parent.parent

        logger.debug("GS checkpoint not found")
        return None

    def _run_extraction(self, sugar_model_path: Path,
                        colmap_path: Optional[Path] = None,
                        gs_checkpoint_path: Optional[Path] = None) -> Optional[Path]:
        """Run mesh extraction stage.

        Args:
            sugar_model_path: Path to the SuGaR model output directory.
            colmap_path: Optional path to COLMAP data (for texture extraction).
            gs_checkpoint_path: Optional path to GS checkpoint (for texture extraction).

        Returns:
            Path to the exported mesh file, or None if extraction failed.
        """
        logger.info("Extracting mesh...")
        extractor = MeshExtractor(
            self.config,
            sugar_model_path,
            colmap_path=colmap_path,
            gs_checkpoint_path=gs_checkpoint_path
        )

        result = extractor.extract()
        self.result.add_stage(result)

        if not result.success:
            return None

        # Update result with mesh stats
        self.result.vertex_count = result.metrics.get('vertex_count', 0)
        self.result.face_count = result.metrics.get('face_count', 0)

        # Update result with texture path if available
        if result.metrics.get('texture_path'):
            self.result.texture_path = Path(result.metrics['texture_path'])

        return result.output_path
    
    def _save_result(self) -> None:
        """Save result to JSON file."""
        import json
        
        result_file = self.config.output_path / "result.json"
        with open(result_file, 'w') as f:
            json.dump(self.result.to_dict(), f, indent=2)
    
    # Convenience methods for running individual stages
    
    def run_colmap_only(self) -> StageResult:
        """Run only COLMAP stage."""
        if not self.config.images_path:
            raise ValueError("images_path required for COLMAP")
        
        runner = COLMAPRunner(
            images_path=self.config.images_path,
            output_path=self.config.output_path / "colmap",
            gpu_id=self.config.gpu_id
        )
        return runner.run()
    
    def run_training_only(self, colmap_path: Path) -> StageResult:
        """Run only training stage."""
        trainer = GaussianTrainer(self.config, colmap_path)
        return trainer.train_full_pipeline()
    
    def run_extraction_only(self, sugar_model_path: Path,
                            colmap_path: Optional[Path] = None,
                            gs_checkpoint_path: Optional[Path] = None) -> StageResult:
        """Run only mesh extraction stage.

        Args:
            sugar_model_path: Path to the SuGaR model output directory.
            colmap_path: Optional path to COLMAP data (for texture extraction).
            gs_checkpoint_path: Optional path to GS checkpoint (for texture extraction).

        Returns:
            StageResult with mesh path and optional texture information.
        """
        extractor = MeshExtractor(
            self.config,
            sugar_model_path,
            colmap_path=colmap_path,
            gs_checkpoint_path=gs_checkpoint_path
        )
        return extractor.extract()
