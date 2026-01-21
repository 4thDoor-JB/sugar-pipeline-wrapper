"""Pipeline result container."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime, timedelta


@dataclass
class StageResult:
    """Result from a pipeline stage."""
    name: str
    success: bool
    duration: timedelta
    output_path: Optional[Path] = None
    error: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass  
class PipelineResult:
    """Complete pipeline result.
    
    Attributes:
        success: Whether pipeline completed successfully
        mesh_path: Path to final exported mesh
        texture_path: Path to texture files
        stages: Results from each pipeline stage
        total_duration: Total pipeline duration
        metrics: Quality and performance metrics
    """
    success: bool
    mesh_path: Optional[Path] = None
    texture_path: Optional[Path] = None
    stages: Dict[str, StageResult] = field(default_factory=dict)
    total_duration: Optional[timedelta] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    
    # Mesh statistics
    vertex_count: int = 0
    face_count: int = 0
    texture_resolution: tuple = (0, 0)
    
    # Quality metrics
    psnr: Optional[float] = None
    ssim: Optional[float] = None
    lpips: Optional[float] = None
    
    def add_stage(self, stage: StageResult) -> None:
        """Add a stage result."""
        self.stages[stage.name] = stage
        if not stage.success:
            self.success = False
    
    def get_summary(self) -> str:
        """Get human-readable summary."""
        lines = [
            "=" * 50,
            "SuGaR Pipeline Result",
            "=" * 50,
            f"Status: {'✓ Success' if self.success else '✗ Failed'}",
            f"Total Time: {self.total_duration}",
            "",
            "Stages:",
        ]
        
        for name, stage in self.stages.items():
            status = "✓" if stage.success else "✗"
            lines.append(f"  {status} {name}: {stage.duration}")
            if stage.error:
                lines.append(f"      Error: {stage.error}")
        
        if self.success:
            lines.extend([
                "",
                "Output:",
                f"  Mesh: {self.mesh_path}",
                f"  Vertices: {self.vertex_count:,}",
                f"  Faces: {self.face_count:,}",
            ])
            if self.texture_path:
                lines.append(f"  Texture: {self.texture_path}")
            
            if self.psnr:
                lines.extend([
                    "",
                    "Quality Metrics:",
                    f"  PSNR: {self.psnr:.2f} dB",
                    f"  SSIM: {self.ssim:.4f}",
                    f"  LPIPS: {self.lpips:.4f}",
                ])
        
        lines.append("=" * 50)
        return "\n".join(lines)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "success": self.success,
            "mesh_path": str(self.mesh_path) if self.mesh_path else None,
            "texture_path": str(self.texture_path) if self.texture_path else None,
            "total_duration_seconds": self.total_duration.total_seconds() if self.total_duration else None,
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "texture_resolution": self.texture_resolution,
            "metrics": {
                "psnr": self.psnr,
                "ssim": self.ssim,
                "lpips": self.lpips,
                **self.metrics
            },
            "stages": {
                name: {
                    "success": s.success,
                    "duration_seconds": s.duration.total_seconds(),
                    "error": s.error,
                    "metrics": s.metrics
                }
                for name, s in self.stages.items()
            }
        }
