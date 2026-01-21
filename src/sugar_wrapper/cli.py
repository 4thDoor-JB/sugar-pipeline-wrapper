"""CLI for SuGaR Pipeline Wrapper."""

import click
from pathlib import Path
import logging

from .pipeline import PipelineConfig, SuGaRPipeline, QualityPreset, ExportFormat


@click.group()
@click.version_option(version="0.1.0")
def main():
    """SuGaR Pipeline Wrapper - Production mesh extraction from images."""
    pass


@main.command()
@click.option('--images', '-i', type=click.Path(exists=True), help='Path to source images')
@click.option('--colmap', '-c', type=click.Path(exists=True), help='Path to existing COLMAP data')
@click.option('--output', '-o', type=click.Path(), default='./output', help='Output directory')
@click.option('--quality', '-q', type=click.Choice(['draft', 'medium', 'high', 'ultra']), 
              default='medium', help='Quality preset')
@click.option('--format', '-f', type=click.Choice(['fbx', 'glb', 'gltf', 'obj', 'ply']),
              default='fbx', help='Output mesh format')
@click.option('--gpu', type=int, default=0, help='GPU device ID')
@click.option('--keep-intermediate', is_flag=True, help='Keep intermediate files')
@click.option('--verbose', '-v', is_flag=True, help='Verbose output')
def run(images, colmap, output, quality, format, gpu, keep_intermediate, verbose):
    """Run the full pipeline from images to mesh.
    
    Examples:
    
        # From images
        sugar-pipeline run --images ./my_scan/ --output ./output/ --quality high
        
        # From existing COLMAP
        sugar-pipeline run --colmap ./colmap_data/ --output ./output/
    """
    config = PipelineConfig(
        images_path=Path(images) if images else None,
        colmap_path=Path(colmap) if colmap else None,
        output_path=Path(output),
        quality=QualityPreset(quality),
        export_format=ExportFormat(format),
        gpu_id=gpu,
        keep_intermediate=keep_intermediate,
        verbose=verbose
    )
    
    pipeline = SuGaRPipeline(config)
    result = pipeline.run()
    
    if result.success:
        click.echo(click.style("\n[OK] Pipeline completed successfully!", fg='green'))
        click.echo(f"  Mesh: {result.mesh_path}")
        click.echo(f"  Vertices: {result.vertex_count:,}")
        click.echo(f"  Faces: {result.face_count:,}")
    else:
        click.echo(click.style("\n[FAIL] Pipeline failed!", fg='red'))
        for name, stage in result.stages.items():
            if not stage.success:
                click.echo(f"  Failed at: {name}")
                click.echo(f"  Error: {stage.error}")
        raise SystemExit(1)


@main.command()
@click.option('--images', '-i', type=click.Path(exists=True), required=True, help='Path to source images')
@click.option('--output', '-o', type=click.Path(), default='./colmap_output', help='Output directory')
@click.option('--gpu', type=int, default=0, help='GPU device ID')
def colmap(images, output, gpu):
    """Run COLMAP structure-from-motion only.
    
    Example:
        sugar-pipeline colmap --images ./photos/ --output ./colmap_data/
    """
    from .pipeline import COLMAPRunner
    
    runner = COLMAPRunner(
        images_path=Path(images),
        output_path=Path(output),
        gpu_id=gpu
    )
    
    result = runner.run()
    
    if result.success:
        click.echo(click.style("\n[OK] COLMAP completed!", fg='green'))
        click.echo(f"  Output: {result.output_path}")
    else:
        click.echo(click.style("\n[FAIL] COLMAP failed!", fg='red'))
        click.echo(f"  Error: {result.error}")
        raise SystemExit(1)


@main.command()
def status():
    """Check system status (GPU, dependencies)."""
    import shutil
    
    click.echo("System Status")
    click.echo("=" * 40)
    
    # Check CUDA
    try:
        import torch
        if torch.cuda.is_available():
            click.echo(click.style("[OK] CUDA available", fg='green'))
            click.echo(f"  Device: {torch.cuda.get_device_name(0)}")
            click.echo(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            click.echo(click.style("[NO] CUDA not available", fg='red'))
    except ImportError:
        click.echo(click.style("[NO] PyTorch not installed", fg='red'))

    # Check COLMAP
    colmap = shutil.which("colmap")
    if colmap:
        click.echo(click.style("[OK] COLMAP found", fg='green'))
        click.echo(f"  Path: {colmap}")
    else:
        click.echo(click.style("[NO] COLMAP not found", fg='yellow'))

    # Check SuGaR
    sugar_paths = [
        Path(__file__).parent.parent.parent / "submodules" / "SuGaR",
        Path.home() / "SuGaR",
    ]
    sugar_found = False
    for p in sugar_paths:
        if p.exists():
            click.echo(click.style("[OK] SuGaR found", fg='green'))
            click.echo(f"  Path: {p}")
            sugar_found = True
            break

    if not sugar_found:
        click.echo(click.style("[NO] SuGaR not found", fg='red'))
        click.echo("  Clone with: git clone https://github.com/Anttwo/SuGaR.git")


if __name__ == '__main__':
    main()
