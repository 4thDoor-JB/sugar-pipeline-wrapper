"""Pipeline configuration for SuGaR wrapper."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Literal
from enum import Enum


class QualityPreset(Enum):
    """Quality presets for mesh extraction."""
    DRAFT = "draft"
    MEDIUM = "medium"
    HIGH = "high"
    ULTRA = "ultra"


class ExportFormat(Enum):
    """Supported export formats."""
    FBX = "fbx"
    GLB = "glb"
    GLTF = "gltf"
    OBJ = "obj"
    PLY = "ply"


# Preset configurations
QUALITY_CONFIGS = {
    QualityPreset.DRAFT: {
        "gs_iterations": 3000,
        "sugar_iterations": 2000,
        "mesh_resolution": 256_000,
        "texture_resolution": 1024,
    },
    QualityPreset.MEDIUM: {
        "gs_iterations": 7000,
        "sugar_iterations": 5000,
        "mesh_resolution": 500_000,
        "texture_resolution": 2048,
    },
    QualityPreset.HIGH: {
        "gs_iterations": 15000,
        "sugar_iterations": 10000,
        "mesh_resolution": 1_000_000,
        "texture_resolution": 4096,
    },
    QualityPreset.ULTRA: {
        "gs_iterations": 30000,
        "sugar_iterations": 20000,
        "mesh_resolution": 2_000_000,
        "texture_resolution": 4096,
    },
}


@dataclass
class PipelineConfig:
    """Configuration for the SuGaR pipeline.
    
    Attributes:
        images_path: Path to source images directory
        colmap_path: Path to existing COLMAP data (optional)
        output_path: Output directory for all results
        quality: Quality preset (draft/medium/high/ultra)
        export_format: Output mesh format
        gpu_id: CUDA device ID
        keep_intermediate: Keep intermediate files
    """
    # Input paths
    images_path: Optional[Path] = None
    colmap_path: Optional[Path] = None
    
    # Output
    output_path: Path = Path("./output")
    export_format: ExportFormat = ExportFormat.FBX
    
    # Quality settings
    quality: QualityPreset = QualityPreset.MEDIUM
    
    # Advanced overrides (if None, uses quality preset)
    gs_iterations: Optional[int] = None
    sugar_iterations: Optional[int] = None
    mesh_resolution: Optional[int] = None
    texture_resolution: Optional[int] = None
    
    # Regularization
    regularization_type: Literal["dn_consistency", "sdf", "density"] = "dn_consistency"
    
    # Hardware
    gpu_id: int = 0
    
    # Options
    keep_intermediate: bool = False
    verbose: bool = True
    
    def __post_init__(self):
        """Validate and convert paths."""
        if self.images_path:
            self.images_path = Path(self.images_path)
        if self.colmap_path:
            self.colmap_path = Path(self.colmap_path)
        self.output_path = Path(self.output_path)
        
        # Validate we have at least one input
        if not self.images_path and not self.colmap_path:
            raise ValueError("Must provide either images_path or colmap_path")
    
    def get_gs_iterations(self) -> int:
        """Get Gaussian Splatting training iterations."""
        if self.gs_iterations is not None:
            return self.gs_iterations
        return QUALITY_CONFIGS[self.quality]["gs_iterations"]
    
    def get_sugar_iterations(self) -> int:
        """Get SuGaR optimization iterations."""
        if self.sugar_iterations is not None:
            return self.sugar_iterations
        return QUALITY_CONFIGS[self.quality]["sugar_iterations"]
    
    def get_mesh_resolution(self) -> int:
        """Get target mesh triangle count."""
        if self.mesh_resolution is not None:
            return self.mesh_resolution
        return QUALITY_CONFIGS[self.quality]["mesh_resolution"]
    
    def get_texture_resolution(self) -> int:
        """Get texture resolution."""
        if self.texture_resolution is not None:
            return self.texture_resolution
        return QUALITY_CONFIGS[self.quality]["texture_resolution"]
    
    @classmethod
    def from_yaml(cls, path: Path) -> "PipelineConfig":
        """Load config from YAML file."""
        import yaml
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        
        # Convert string enums
        if 'quality' in data:
            data['quality'] = QualityPreset(data['quality'])
        if 'export_format' in data:
            data['export_format'] = ExportFormat(data['export_format'])
        
        return cls(**data)
    
    def to_yaml(self, path: Path) -> None:
        """Save config to YAML file."""
        import yaml
        data = {
            'images_path': str(self.images_path) if self.images_path else None,
            'colmap_path': str(self.colmap_path) if self.colmap_path else None,
            'output_path': str(self.output_path),
            'quality': self.quality.value,
            'export_format': self.export_format.value,
            'regularization_type': self.regularization_type,
            'gpu_id': self.gpu_id,
            'keep_intermediate': self.keep_intermediate,
            'verbose': self.verbose,
        }
        with open(path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)
