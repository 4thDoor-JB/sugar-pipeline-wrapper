"""Unit tests for config and result modules.

These tests do not require CUDA or external dependencies.
"""

import pytest
from pathlib import Path
from datetime import timedelta
import tempfile
import os

from sugar_wrapper.pipeline.config import (
    PipelineConfig,
    QualityPreset,
    ExportFormat,
    QUALITY_CONFIGS,
)
from sugar_wrapper.pipeline.result import PipelineResult, StageResult


# =============================================================================
# PipelineConfig Tests
# =============================================================================

class TestPipelineConfig:
    """Tests for PipelineConfig dataclass."""

    def test_creation_with_images_path(self):
        """Test config creation with images_path."""
        config = PipelineConfig(images_path=Path("/test/images"))

        assert config.images_path == Path("/test/images")
        assert config.colmap_path is None
        assert config.output_path == Path("./output")
        assert config.quality == QualityPreset.MEDIUM
        assert config.export_format == ExportFormat.FBX
        assert config.gpu_id == 0
        assert config.keep_intermediate is False
        assert config.verbose is True

    def test_creation_with_colmap_path(self):
        """Test config creation with colmap_path only."""
        config = PipelineConfig(colmap_path=Path("/test/colmap"))

        assert config.colmap_path == Path("/test/colmap")
        assert config.images_path is None

    def test_creation_with_all_parameters(self):
        """Test config creation with all parameters specified."""
        config = PipelineConfig(
            images_path=Path("/test/images"),
            colmap_path=Path("/test/colmap"),
            output_path=Path("/test/output"),
            quality=QualityPreset.HIGH,
            export_format=ExportFormat.GLB,
            gs_iterations=5000,
            sugar_iterations=3000,
            mesh_resolution=750_000,
            texture_resolution=2048,
            regularization_type="sdf",
            gpu_id=1,
            keep_intermediate=True,
            verbose=False,
        )

        assert config.images_path == Path("/test/images")
        assert config.colmap_path == Path("/test/colmap")
        assert config.output_path == Path("/test/output")
        assert config.quality == QualityPreset.HIGH
        assert config.export_format == ExportFormat.GLB
        assert config.gs_iterations == 5000
        assert config.sugar_iterations == 3000
        assert config.mesh_resolution == 750_000
        assert config.texture_resolution == 2048
        assert config.regularization_type == "sdf"
        assert config.gpu_id == 1
        assert config.keep_intermediate is True
        assert config.verbose is False

    def test_path_conversion_from_string(self):
        """Test that string paths are converted to Path objects."""
        config = PipelineConfig(
            images_path="/test/images",
            colmap_path="/test/colmap",
            output_path="/test/output",
        )

        assert isinstance(config.images_path, Path)
        assert isinstance(config.colmap_path, Path)
        assert isinstance(config.output_path, Path)

    def test_validation_error_missing_paths(self):
        """Test that ValueError is raised when both paths are missing."""
        with pytest.raises(ValueError, match="Must provide either images_path or colmap_path"):
            PipelineConfig()

    def test_validation_error_explicit_none(self):
        """Test that ValueError is raised with explicit None paths."""
        with pytest.raises(ValueError, match="Must provide either images_path or colmap_path"):
            PipelineConfig(images_path=None, colmap_path=None)


class TestQualityPresets:
    """Tests for quality preset configurations."""

    @pytest.mark.parametrize("preset,expected_gs,expected_sugar,expected_mesh,expected_tex", [
        (QualityPreset.DRAFT, 3000, 2000, 256_000, 1024),
        (QualityPreset.MEDIUM, 7000, 5000, 500_000, 2048),
        (QualityPreset.HIGH, 15000, 10000, 1_000_000, 4096),
        (QualityPreset.ULTRA, 30000, 20000, 2_000_000, 4096),
    ])
    def test_quality_preset_values(self, preset, expected_gs, expected_sugar, expected_mesh, expected_tex):
        """Test that quality presets have correct iteration and resolution values."""
        config = PipelineConfig(images_path=Path("/test"), quality=preset)

        assert config.get_gs_iterations() == expected_gs
        assert config.get_sugar_iterations() == expected_sugar
        assert config.get_mesh_resolution() == expected_mesh
        assert config.get_texture_resolution() == expected_tex

    def test_custom_iterations_override_preset(self):
        """Test that custom values override preset defaults."""
        config = PipelineConfig(
            images_path=Path("/test"),
            quality=QualityPreset.DRAFT,
            gs_iterations=10000,
            sugar_iterations=8000,
            mesh_resolution=800_000,
            texture_resolution=3072,
        )

        # Custom values should be returned instead of preset values
        assert config.get_gs_iterations() == 10000
        assert config.get_sugar_iterations() == 8000
        assert config.get_mesh_resolution() == 800_000
        assert config.get_texture_resolution() == 3072

    def test_partial_custom_override(self):
        """Test that partial custom values work correctly."""
        config = PipelineConfig(
            images_path=Path("/test"),
            quality=QualityPreset.HIGH,
            gs_iterations=5000,  # Only override this
        )

        # Overridden value
        assert config.get_gs_iterations() == 5000
        # Preset values
        assert config.get_sugar_iterations() == 10000
        assert config.get_mesh_resolution() == 1_000_000
        assert config.get_texture_resolution() == 4096

    def test_all_quality_presets_exist(self):
        """Test that all presets have configurations defined."""
        for preset in QualityPreset:
            assert preset in QUALITY_CONFIGS
            config = QUALITY_CONFIGS[preset]
            assert "gs_iterations" in config
            assert "sugar_iterations" in config
            assert "mesh_resolution" in config
            assert "texture_resolution" in config


class TestYamlSaveLoad:
    """Tests for YAML save/load functionality."""

    def test_yaml_round_trip(self):
        """Test that config can be saved and loaded correctly."""
        original_config = PipelineConfig(
            images_path=Path("/test/images"),
            colmap_path=Path("/test/colmap"),
            output_path=Path("/test/output"),
            quality=QualityPreset.HIGH,
            export_format=ExportFormat.GLB,
            regularization_type="sdf",
            gpu_id=2,
            keep_intermediate=True,
            verbose=False,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "config.yaml"

            # Save
            original_config.to_yaml(yaml_path)

            # Verify file exists
            assert yaml_path.exists()

            # Load
            loaded_config = PipelineConfig.from_yaml(yaml_path)

            # Verify values
            assert loaded_config.images_path == original_config.images_path
            assert loaded_config.colmap_path == original_config.colmap_path
            assert loaded_config.output_path == original_config.output_path
            assert loaded_config.quality == original_config.quality
            assert loaded_config.export_format == original_config.export_format
            assert loaded_config.regularization_type == original_config.regularization_type
            assert loaded_config.gpu_id == original_config.gpu_id
            assert loaded_config.keep_intermediate == original_config.keep_intermediate
            assert loaded_config.verbose == original_config.verbose

    def test_yaml_round_trip_minimal(self):
        """Test round-trip with minimal config (only required fields)."""
        original_config = PipelineConfig(images_path=Path("/test/images"))

        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "config.yaml"

            original_config.to_yaml(yaml_path)
            loaded_config = PipelineConfig.from_yaml(yaml_path)

            assert loaded_config.images_path == original_config.images_path
            assert loaded_config.quality == QualityPreset.MEDIUM
            assert loaded_config.export_format == ExportFormat.FBX

    def test_yaml_with_all_export_formats(self):
        """Test YAML save/load works with all export formats."""
        for export_format in ExportFormat:
            config = PipelineConfig(
                images_path=Path("/test"),
                export_format=export_format,
            )

            with tempfile.TemporaryDirectory() as tmpdir:
                yaml_path = Path(tmpdir) / "config.yaml"
                config.to_yaml(yaml_path)
                loaded = PipelineConfig.from_yaml(yaml_path)

                assert loaded.export_format == export_format


class TestExportFormat:
    """Tests for ExportFormat enum."""

    def test_all_formats_defined(self):
        """Test all expected formats are defined."""
        expected_formats = {"fbx", "glb", "gltf", "obj", "ply"}
        actual_formats = {fmt.value for fmt in ExportFormat}

        assert actual_formats == expected_formats


# =============================================================================
# PipelineResult Tests
# =============================================================================

class TestStageResult:
    """Tests for StageResult dataclass."""

    def test_creation(self):
        """Test basic StageResult creation."""
        stage = StageResult(
            name="test_stage",
            success=True,
            duration=timedelta(seconds=30),
        )

        assert stage.name == "test_stage"
        assert stage.success is True
        assert stage.duration == timedelta(seconds=30)
        assert stage.output_path is None
        assert stage.error is None
        assert stage.metrics == {}

    def test_creation_with_all_fields(self):
        """Test StageResult creation with all fields."""
        stage = StageResult(
            name="extraction",
            success=False,
            duration=timedelta(minutes=5, seconds=30),
            output_path=Path("/output/mesh.obj"),
            error="Memory allocation failed",
            metrics={"triangles": 100000, "vertices": 50000},
        )

        assert stage.name == "extraction"
        assert stage.success is False
        assert stage.duration == timedelta(minutes=5, seconds=30)
        assert stage.output_path == Path("/output/mesh.obj")
        assert stage.error == "Memory allocation failed"
        assert stage.metrics == {"triangles": 100000, "vertices": 50000}


class TestPipelineResult:
    """Tests for PipelineResult dataclass."""

    def test_creation_default(self):
        """Test default PipelineResult creation."""
        result = PipelineResult(success=True)

        assert result.success is True
        assert result.mesh_path is None
        assert result.texture_path is None
        assert result.stages == {}
        assert result.total_duration is None
        assert result.metrics == {}
        assert result.vertex_count == 0
        assert result.face_count == 0
        assert result.texture_resolution == (0, 0)
        assert result.psnr is None
        assert result.ssim is None
        assert result.lpips is None

    def test_creation_with_all_fields(self):
        """Test PipelineResult creation with all fields."""
        result = PipelineResult(
            success=True,
            mesh_path=Path("/output/mesh.fbx"),
            texture_path=Path("/output/texture.png"),
            total_duration=timedelta(hours=1, minutes=30),
            metrics={"custom_metric": 0.95},
            vertex_count=150000,
            face_count=300000,
            texture_resolution=(4096, 4096),
            psnr=28.5,
            ssim=0.92,
            lpips=0.08,
        )

        assert result.success is True
        assert result.mesh_path == Path("/output/mesh.fbx")
        assert result.texture_path == Path("/output/texture.png")
        assert result.total_duration == timedelta(hours=1, minutes=30)
        assert result.vertex_count == 150000
        assert result.face_count == 300000
        assert result.texture_resolution == (4096, 4096)
        assert result.psnr == 28.5
        assert result.ssim == 0.92
        assert result.lpips == 0.08


class TestPipelineResultAddStage:
    """Tests for PipelineResult.add_stage method."""

    def test_add_successful_stage(self):
        """Test adding a successful stage."""
        result = PipelineResult(success=True)
        stage = StageResult(name="colmap", success=True, duration=timedelta(minutes=10))

        result.add_stage(stage)

        assert "colmap" in result.stages
        assert result.stages["colmap"] == stage
        assert result.success is True

    def test_add_failed_stage_sets_success_false(self):
        """Test that adding a failed stage marks result as failed."""
        result = PipelineResult(success=True)
        stage = StageResult(
            name="extraction",
            success=False,
            duration=timedelta(seconds=5),
            error="Something went wrong",
        )

        result.add_stage(stage)

        assert result.success is False
        assert result.stages["extraction"].error == "Something went wrong"

    def test_add_multiple_stages(self):
        """Test adding multiple stages."""
        result = PipelineResult(success=True)

        stages = [
            StageResult(name="colmap", success=True, duration=timedelta(minutes=10)),
            StageResult(name="gaussian_splatting", success=True, duration=timedelta(minutes=30)),
            StageResult(name="sugar", success=True, duration=timedelta(minutes=20)),
            StageResult(name="mesh_export", success=True, duration=timedelta(minutes=5)),
        ]

        for stage in stages:
            result.add_stage(stage)

        assert len(result.stages) == 4
        assert all(name in result.stages for name in ["colmap", "gaussian_splatting", "sugar", "mesh_export"])
        assert result.success is True


class TestPipelineResultSummary:
    """Tests for PipelineResult.get_summary method."""

    def test_summary_success(self):
        """Test summary generation for successful result."""
        result = PipelineResult(
            success=True,
            mesh_path=Path("/output/mesh.fbx"),
            texture_path=Path("/output/texture.png"),
            total_duration=timedelta(hours=1, minutes=30),
            vertex_count=150000,
            face_count=300000,
            psnr=28.5,
            ssim=0.92,
            lpips=0.08,
        )
        result.add_stage(StageResult(name="stage1", success=True, duration=timedelta(minutes=30)))

        summary = result.get_summary()

        assert "Success" in summary
        assert "stage1" in summary
        assert "150,000" in summary  # vertex_count formatted
        assert "300,000" in summary  # face_count formatted
        assert "28.50" in summary    # psnr
        assert "0.9200" in summary   # ssim
        assert "0.0800" in summary   # lpips
        # Check for path components (cross-platform)
        assert "mesh.fbx" in summary
        assert "texture.png" in summary

    def test_summary_failure(self):
        """Test summary generation for failed result."""
        result = PipelineResult(
            success=True,
            total_duration=timedelta(minutes=5),
        )
        result.add_stage(StageResult(
            name="colmap",
            success=False,
            duration=timedelta(minutes=5),
            error="COLMAP failed to find matches",
        ))

        summary = result.get_summary()

        assert "Failed" in summary
        assert "colmap" in summary
        assert "COLMAP failed to find matches" in summary

    def test_summary_without_metrics(self):
        """Test summary generation without quality metrics."""
        result = PipelineResult(
            success=True,
            mesh_path=Path("/output/mesh.fbx"),
            total_duration=timedelta(minutes=45),
            vertex_count=100000,
            face_count=200000,
        )

        summary = result.get_summary()

        assert "Success" in summary
        assert "Quality Metrics" not in summary  # No metrics section when psnr is None


class TestPipelineResultSerialization:
    """Tests for PipelineResult.to_dict method."""

    def test_to_dict_basic(self):
        """Test basic to_dict serialization."""
        result = PipelineResult(
            success=True,
            mesh_path=Path("/output/mesh.fbx"),
            total_duration=timedelta(seconds=90),
            vertex_count=10000,
            face_count=20000,
        )

        data = result.to_dict()

        assert data["success"] is True
        # Path serialization is platform-dependent, check for the filename
        assert data["mesh_path"] is not None
        assert "mesh.fbx" in data["mesh_path"]
        assert data["total_duration_seconds"] == 90.0
        assert data["vertex_count"] == 10000
        assert data["face_count"] == 20000

    def test_to_dict_with_none_values(self):
        """Test to_dict with None values."""
        result = PipelineResult(success=False)

        data = result.to_dict()

        assert data["success"] is False
        assert data["mesh_path"] is None
        assert data["texture_path"] is None
        assert data["total_duration_seconds"] is None

    def test_to_dict_with_stages(self):
        """Test to_dict with stages included."""
        result = PipelineResult(success=True, total_duration=timedelta(minutes=60))
        result.add_stage(StageResult(
            name="colmap",
            success=True,
            duration=timedelta(minutes=20),
            metrics={"images": 100, "points": 50000},
        ))
        result.add_stage(StageResult(
            name="extraction",
            success=True,
            duration=timedelta(minutes=40),
        ))

        data = result.to_dict()

        assert "stages" in data
        assert "colmap" in data["stages"]
        assert data["stages"]["colmap"]["success"] is True
        assert data["stages"]["colmap"]["duration_seconds"] == 1200.0  # 20 minutes
        assert data["stages"]["colmap"]["metrics"]["images"] == 100
        assert "extraction" in data["stages"]

    def test_to_dict_with_all_metrics(self):
        """Test to_dict includes all metrics."""
        result = PipelineResult(
            success=True,
            psnr=30.0,
            ssim=0.95,
            lpips=0.05,
            metrics={"custom1": "value1", "custom2": 42},
        )

        data = result.to_dict()

        assert data["metrics"]["psnr"] == 30.0
        assert data["metrics"]["ssim"] == 0.95
        assert data["metrics"]["lpips"] == 0.05
        assert data["metrics"]["custom1"] == "value1"
        assert data["metrics"]["custom2"] == 42

    def test_to_dict_texture_resolution(self):
        """Test to_dict includes texture_resolution."""
        result = PipelineResult(
            success=True,
            texture_resolution=(2048, 2048),
        )

        data = result.to_dict()

        assert data["texture_resolution"] == (2048, 2048)

    def test_to_dict_stage_with_error(self):
        """Test to_dict captures stage errors."""
        result = PipelineResult(success=True)
        result.add_stage(StageResult(
            name="failed_stage",
            success=False,
            duration=timedelta(seconds=10),
            error="Critical failure",
        ))

        data = result.to_dict()

        assert data["stages"]["failed_stage"]["error"] == "Critical failure"
        assert data["stages"]["failed_stage"]["success"] is False


# =============================================================================
# Integration Tests
# =============================================================================

class TestConfigResultIntegration:
    """Integration tests for config and result modules together."""

    def test_config_quality_matches_result_expectations(self):
        """Test that quality presets produce reasonable result values."""
        for preset in QualityPreset:
            config = PipelineConfig(images_path=Path("/test"), quality=preset)

            # All presets should have positive iteration counts
            assert config.get_gs_iterations() > 0
            assert config.get_sugar_iterations() > 0
            assert config.get_mesh_resolution() > 0
            assert config.get_texture_resolution() > 0

    def test_result_can_track_full_pipeline(self):
        """Test that result can track a complete pipeline execution."""
        # Create stages that would be produced by a real pipeline
        stages = [
            ("colmap", True, timedelta(minutes=15), None),
            ("gaussian_splatting", True, timedelta(minutes=45), None),
            ("sugar_optimization", True, timedelta(minutes=30), None),
            ("mesh_extraction", True, timedelta(minutes=10), None),
            ("texture_extraction", True, timedelta(minutes=5), None),
        ]

        result = PipelineResult(
            success=True,
            mesh_path=Path("/output/final.fbx"),
            texture_path=Path("/output/texture.png"),
            vertex_count=500000,
            face_count=1000000,
            texture_resolution=(4096, 4096),
        )

        total_time = timedelta()
        for name, success, duration, error in stages:
            stage = StageResult(name=name, success=success, duration=duration, error=error)
            result.add_stage(stage)
            total_time += duration

        result.total_duration = total_time

        # Verify complete result
        assert result.success is True
        assert len(result.stages) == 5
        assert result.total_duration == timedelta(hours=1, minutes=45)

        # Verify serialization works
        data = result.to_dict()
        assert len(data["stages"]) == 5
        assert data["total_duration_seconds"] == 6300.0  # 105 minutes
