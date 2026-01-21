"""Mesh extraction from SuGaR models."""

import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple, List
from datetime import datetime
import logging
import shutil
import numpy as np

from .config import PipelineConfig, ExportFormat
from .result import StageResult

logger = logging.getLogger(__name__)

# Common texture file extensions
TEXTURE_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.tga', '.bmp']


class MeshExtractor:
    """Extract and export meshes from SuGaR models."""

    def __init__(self, config: PipelineConfig, sugar_model_path: Path,
                 colmap_path: Optional[Path] = None, gs_checkpoint_path: Optional[Path] = None):
        self.config = config
        self.sugar_model_path = sugar_model_path
        self.colmap_path = colmap_path
        self.gs_checkpoint_path = gs_checkpoint_path
        self.output_path = config.output_path / "mesh"
        self.output_path.mkdir(parents=True, exist_ok=True)

        # Find SuGaR installation for texture extraction script
        self.sugar_repo_path = self._find_sugar_repo()

    def _find_sugar_repo(self) -> Optional[Path]:
        """Find SuGaR repository path for texture extraction scripts."""
        possible_paths = [
            Path(__file__).parent.parent.parent.parent / "submodules" / "SuGaR",
            Path.home() / "SuGaR",
            Path("/opt/SuGaR"),
        ]

        for p in possible_paths:
            if (p / "extract_refined_mesh_with_texture.py").exists():
                return p

        logger.warning("SuGaR repository not found. Texture extraction via script unavailable.")
        return None

    def extract(self, extract_texture: bool = True) -> StageResult:
        """Extract mesh from SuGaR model.

        Args:
            extract_texture: Whether to extract/find texture files.

        Returns:
            StageResult with mesh path and optional texture_path in metrics.
        """
        start_time = datetime.now()
        texture_path = None

        try:
            # Find mesh files from SuGaR output
            mesh_files = list(self.sugar_model_path.rglob("*.obj")) + \
                        list(self.sugar_model_path.rglob("*.ply"))

            if not mesh_files:
                raise RuntimeError("No mesh files found in SuGaR output")

            source_mesh = mesh_files[0]
            logger.info(f"Found mesh: {source_mesh}")

            # Try to find or extract texture
            if extract_texture:
                texture_path = self._extract_texture(source_mesh)
                if texture_path:
                    logger.info(f"Found texture: {texture_path}")
                else:
                    logger.info("No texture found for mesh")

            # Load and process mesh
            mesh_data = self._load_mesh(source_mesh)

            # Decimate if needed
            target_faces = self.config.get_mesh_resolution()
            if mesh_data['face_count'] > target_faces:
                logger.info(f"Decimating from {mesh_data['face_count']:,} to {target_faces:,} faces...")
                mesh_data = self._decimate_mesh(mesh_data, target_faces)

            # Export to desired format
            output_file = self._export_mesh(mesh_data, texture_path)

            # Copy texture to output directory if found (for non-embedded formats)
            exported_texture = None
            fmt = self.config.export_format
            # GLB embeds texture, so no need to copy separately
            if texture_path and texture_path.exists() and fmt not in (ExportFormat.GLB,):
                exported_texture = self._copy_texture_to_output(texture_path, output_file)

            duration = datetime.now() - start_time

            # Build comprehensive texture metrics
            texture_info = mesh_data.get('texture_info', {})
            metrics = {
                "vertex_count": mesh_data['vertex_count'],
                "face_count": mesh_data['face_count'],
                "format": fmt.value,
                "has_texture": mesh_data.get('has_texture', False) or (texture_path is not None),
                "has_uvs": mesh_data.get('has_uvs', False),
                "uvs_preserved": mesh_data.get('uvs_preserved', mesh_data.get('has_uvs', False)),
            }

            # Add texture-specific metrics
            if texture_info.get('texture_size'):
                metrics["texture_size"] = texture_info['texture_size']

            if exported_texture:
                metrics["texture_path"] = str(exported_texture)
            elif texture_path and fmt == ExportFormat.GLB:
                metrics["texture_embedded"] = True
                metrics["texture_source"] = str(texture_path)

            # Format-specific notes
            if fmt == ExportFormat.PLY and mesh_data.get('has_texture', False):
                metrics["texture_note"] = "PLY does not support textures; vertex colors used if available"

            return StageResult(
                name="mesh_extraction",
                success=True,
                duration=duration,
                output_path=output_file,
                metrics=metrics
            )

        except Exception as e:
            duration = datetime.now() - start_time
            logger.error(f"Mesh extraction failed: {e}")
            return StageResult(
                name="mesh_extraction",
                success=False,
                duration=duration,
                error=str(e)
            )

    def _extract_texture(self, mesh_path: Path) -> Optional[Path]:
        """Extract or find texture for the given mesh.

        This method tries multiple strategies:
        1. Look for existing texture files alongside the mesh
        2. Check for textures referenced in MTL files (for OBJ meshes)
        3. Run SuGaR's texture extraction script if available

        Args:
            mesh_path: Path to the source mesh file.

        Returns:
            Path to the texture file if found, None otherwise.
        """
        # Strategy 1: Look for existing texture files alongside mesh
        texture_path = self._find_existing_texture(mesh_path)
        if texture_path:
            return texture_path

        # Strategy 2: Check MTL file for texture references (OBJ files)
        if mesh_path.suffix.lower() == '.obj':
            texture_path = self._find_texture_from_mtl(mesh_path)
            if texture_path:
                return texture_path

        # Strategy 3: Try to run SuGaR's texture extraction script
        texture_path = self._run_sugar_texture_extraction(mesh_path)
        if texture_path:
            return texture_path

        return None

    def _find_existing_texture(self, mesh_path: Path) -> Optional[Path]:
        """Find existing texture files alongside the mesh.

        Looks for common texture file patterns in the same directory
        and parent directories.

        Args:
            mesh_path: Path to the mesh file.

        Returns:
            Path to texture file if found, None otherwise.
        """
        mesh_dir = mesh_path.parent
        mesh_stem = mesh_path.stem

        # Common texture naming patterns
        patterns = [
            # Same name as mesh
            f"{mesh_stem}",
            # Common texture naming conventions
            f"{mesh_stem}_texture",
            f"{mesh_stem}_diffuse",
            f"{mesh_stem}_albedo",
            f"{mesh_stem}_color",
            f"{mesh_stem}_basecolor",
            # Generic texture names
            "texture",
            "diffuse",
            "albedo",
            "material_0",
        ]

        # Search in mesh directory and parent
        search_dirs = [mesh_dir, mesh_dir.parent]

        for search_dir in search_dirs:
            if not search_dir.exists():
                continue

            for pattern in patterns:
                for ext in TEXTURE_EXTENSIONS:
                    texture_path = search_dir / f"{pattern}{ext}"
                    if texture_path.exists():
                        logger.debug(f"Found texture at: {texture_path}")
                        return texture_path

        # Also search recursively in the model output directory
        for ext in TEXTURE_EXTENSIONS:
            textures = list(self.sugar_model_path.rglob(f"*{ext}"))
            if textures:
                # Prefer textures in same directory as mesh
                for tex in textures:
                    if tex.parent == mesh_dir:
                        return tex
                # Otherwise return the first one found
                return textures[0]

        return None

    def _find_texture_from_mtl(self, obj_path: Path) -> Optional[Path]:
        """Parse MTL file to find referenced texture.

        Args:
            obj_path: Path to the OBJ file.

        Returns:
            Path to texture file if found, None otherwise.
        """
        mtl_path = obj_path.with_suffix('.mtl')
        if not mtl_path.exists():
            # Also check for mtl with same name pattern
            mtl_files = list(obj_path.parent.glob("*.mtl"))
            if mtl_files:
                mtl_path = mtl_files[0]
            else:
                return None

        try:
            with open(mtl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    # Look for map_Kd (diffuse texture map)
                    if line.startswith('map_Kd'):
                        parts = line.split(maxsplit=1)
                        if len(parts) > 1:
                            texture_name = parts[1].strip()
                            # Handle relative and absolute paths
                            texture_path = Path(texture_name)
                            if not texture_path.is_absolute():
                                texture_path = mtl_path.parent / texture_name
                            if texture_path.exists():
                                return texture_path
        except Exception as e:
            logger.debug(f"Error parsing MTL file: {e}")

        return None

    def _run_sugar_texture_extraction(self, mesh_path: Path) -> Optional[Path]:
        """Run SuGaR's texture extraction script.

        This requires the SuGaR repository and necessary paths
        (COLMAP data, GS checkpoint, refined model).

        Args:
            mesh_path: Path to the mesh file.

        Returns:
            Path to extracted texture if successful, None otherwise.
        """
        if not self.sugar_repo_path:
            logger.debug("SuGaR repo not found, skipping script-based texture extraction")
            return None

        if not self.colmap_path or not self.gs_checkpoint_path:
            logger.debug("Missing COLMAP or GS checkpoint paths for texture extraction")
            return None

        # Find the refined SuGaR model
        refined_model = self._find_refined_model()
        if not refined_model:
            logger.debug("No refined SuGaR model found for texture extraction")
            return None

        try:
            extract_script = self.sugar_repo_path / "extract_refined_mesh_with_texture.py"

            texture_output_dir = self.output_path / "textured"
            texture_output_dir.mkdir(parents=True, exist_ok=True)

            cmd = [
                sys.executable, str(extract_script),
                "-s", str(self.colmap_path),
                "-c", str(self.gs_checkpoint_path),
                "-m", str(refined_model),
                "-o", str(texture_output_dir),
                "-g", str(self.config.gpu_id),
            ]

            logger.info("Running SuGaR texture extraction...")
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600  # 10 minute timeout
            )

            if result.returncode != 0:
                logger.warning(f"Texture extraction script failed: {result.stderr}")
                return None

            # Find the extracted texture
            for ext in TEXTURE_EXTENSIONS:
                textures = list(texture_output_dir.rglob(f"*{ext}"))
                if textures:
                    return textures[0]

        except subprocess.TimeoutExpired:
            logger.warning("Texture extraction timed out")
        except Exception as e:
            logger.warning(f"Texture extraction failed: {e}")

        return None

    def _find_refined_model(self) -> Optional[Path]:
        """Find the refined SuGaR model checkpoint.

        Returns:
            Path to refined model if found, None otherwise.
        """
        # Common patterns for refined SuGaR model files
        patterns = [
            "**/sugarfine*.pt",
            "**/refined*.pt",
            "**/*refined*.ckpt",
            "**/*fine*.pt",
        ]

        for pattern in patterns:
            matches = list(self.sugar_model_path.rglob(pattern.replace("**/", "")))
            if matches:
                # Prefer the most recently modified
                matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                return matches[0]

        # Also check in parent directories
        parent = self.sugar_model_path.parent
        for pattern in patterns:
            matches = list(parent.rglob(pattern.replace("**/", "")))
            if matches:
                matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                return matches[0]

        return None

    def _copy_texture_to_output(self, texture_path: Path, mesh_output: Path) -> Path:
        """Copy texture file to the mesh output directory.

        Args:
            texture_path: Source texture file path.
            mesh_output: Path to the exported mesh file.

        Returns:
            Path to the copied texture file.
        """
        # Name texture to match the mesh file
        texture_name = f"{mesh_output.stem}_texture{texture_path.suffix}"
        output_texture = self.output_path / texture_name

        shutil.copy2(texture_path, output_texture)
        logger.info(f"Copied texture to: {output_texture}")

        return output_texture

    def _load_mesh(self, path: Path) -> dict:
        """Load mesh from file, including textures if present.

        For OBJ files, this will automatically load associated .mtl and texture files.
        """
        import trimesh

        # Load mesh with materials/textures
        mesh = trimesh.load(str(path), force='mesh')

        # Track texture information
        texture_info = {
            'has_uvs': False,
            'has_texture': False,
            'texture_path': None,
            'texture_size': None,
            'mtl_path': None,
            'source_path': path,
        }

        # Check for UV coordinates
        if hasattr(mesh.visual, 'uv') and mesh.visual.uv is not None:
            texture_info['has_uvs'] = True
            logger.info(f"Mesh has UV coordinates: {mesh.visual.uv.shape}")

        # Check for texture material
        if hasattr(mesh.visual, 'material') and mesh.visual.material is not None:
            material = mesh.visual.material
            texture_info['has_texture'] = True

            # Try to get texture image
            if hasattr(material, 'image') and material.image is not None:
                img = material.image
                texture_info['texture_size'] = (img.width, img.height) if hasattr(img, 'width') else None
                logger.info(f"Loaded texture: {texture_info['texture_size']}")

        # For OBJ files, look for associated MTL and texture files
        if path.suffix.lower() == '.obj':
            texture_info = self._load_obj_textures(path, texture_info, mesh)

        return {
            'mesh': mesh,
            'vertices': np.array(mesh.vertices),
            'faces': np.array(mesh.faces),
            'vertex_count': len(mesh.vertices),
            'face_count': len(mesh.faces),
            'has_uvs': texture_info['has_uvs'],
            'has_texture': texture_info['has_texture'],
            'texture_info': texture_info,
        }

    def _load_obj_textures(self, obj_path: Path, texture_info: dict, mesh) -> dict:
        """Find and load texture files associated with an OBJ file."""
        import trimesh

        parent_dir = obj_path.parent
        base_name = obj_path.stem

        # Look for MTL file
        mtl_candidates = [
            parent_dir / f"{base_name}.mtl",
            parent_dir / "material.mtl",
            parent_dir / "materials.mtl",
        ]

        for mtl_path in mtl_candidates:
            if mtl_path.exists():
                texture_info['mtl_path'] = mtl_path
                logger.info(f"Found MTL file: {mtl_path}")
                break

        # Look for texture files in the same directory
        texture_files = []
        for ext in TEXTURE_EXTENSIONS:
            texture_files.extend(parent_dir.glob(f"*{ext}"))
            texture_files.extend(parent_dir.glob(f"*{ext.upper()}"))

        if texture_files:
            # Prefer textures with matching base name or common names
            preferred_names = [base_name, 'texture', 'diffuse', 'albedo', 'color', 'base_color']
            texture_path = None

            for pref in preferred_names:
                for tf in texture_files:
                    if pref.lower() in tf.stem.lower():
                        texture_path = tf
                        break
                if texture_path:
                    break

            # Fall back to first texture found
            if not texture_path and texture_files:
                texture_path = texture_files[0]

            if texture_path:
                texture_info['texture_path'] = texture_path
                logger.info(f"Found texture file: {texture_path}")

                # If mesh doesn't have texture loaded, try to apply it
                if not texture_info['has_texture'] and texture_info['has_uvs']:
                    try:
                        from PIL import Image
                        img = Image.open(texture_path)
                        texture_info['texture_size'] = (img.width, img.height)
                        texture_info['has_texture'] = True

                        # Apply texture to mesh
                        material = trimesh.visual.material.SimpleMaterial(image=img)
                        mesh.visual = trimesh.visual.TextureVisuals(
                            uv=mesh.visual.uv if hasattr(mesh.visual, 'uv') else None,
                            material=material
                        )
                        logger.info(f"Applied texture to mesh: {texture_path}")
                    except Exception as e:
                        logger.warning(f"Could not load texture {texture_path}: {e}")

        return texture_info
    
    def _decimate_mesh(self, mesh_data: dict, target_faces: int) -> dict:
        """Decimate mesh to target face count, preserving UVs when possible.

        Note: Standard quadric decimation does not preserve UV coordinates.
        When UVs are present, we attempt to use pyfqmr (Fast Quadric Mesh Reduction)
        which can preserve UV attributes, falling back to standard decimation if unavailable.
        """
        import trimesh

        mesh = mesh_data['mesh']
        has_uvs = mesh_data.get('has_uvs', False)
        has_texture = mesh_data.get('has_texture', False)
        texture_info = mesh_data.get('texture_info', {})

        # Store original visual data for potential transfer
        original_visual = mesh.visual if hasattr(mesh, 'visual') else None
        original_uvs = None
        if has_uvs and hasattr(original_visual, 'uv'):
            original_uvs = np.array(original_visual.uv)

        decimated = None
        uvs_preserved = False

        # Try pyfqmr for UV-preserving decimation if mesh has UVs
        if has_uvs:
            try:
                import pyfqmr
                mesh_simplifier = pyfqmr.Simplify()
                mesh_simplifier.setMesh(mesh.vertices, mesh.faces)

                # Set UVs if available
                if original_uvs is not None:
                    mesh_simplifier.setUVs(original_uvs)

                # Simplify
                mesh_simplifier.simplify_mesh(
                    target_count=target_faces,
                    aggressiveness=7,
                    preserve_border=True,
                    verbose=False
                )

                vertices, faces, normals = mesh_simplifier.getMesh()

                # Try to get simplified UVs
                try:
                    simplified_uvs = mesh_simplifier.getUVs()
                    uvs_preserved = simplified_uvs is not None and len(simplified_uvs) > 0
                except Exception:
                    simplified_uvs = None
                    uvs_preserved = False

                decimated = trimesh.Trimesh(vertices=vertices, faces=faces)

                # Re-apply texture visuals with new UVs if preserved
                if uvs_preserved and simplified_uvs is not None and has_texture:
                    try:
                        if hasattr(original_visual, 'material'):
                            decimated.visual = trimesh.visual.TextureVisuals(
                                uv=simplified_uvs,
                                material=original_visual.material
                            )
                        logger.info("UV coordinates preserved during decimation (pyfqmr)")
                    except Exception as e:
                        logger.warning(f"Could not transfer texture visual after decimation: {e}")
                        uvs_preserved = False

            except ImportError:
                logger.info("pyfqmr not available. Using standard quadric decimation (UVs may not be preserved)")
            except Exception as e:
                logger.warning(f"pyfqmr decimation failed: {e}. Falling back to standard decimation")

        # Fall back to standard quadric decimation
        if decimated is None:
            decimated = mesh.simplify_quadric_decimation(target_faces)

            # Try to transfer visual/texture data (approximate - may not be accurate after decimation)
            if has_texture and original_visual is not None:
                try:
                    # For vertex colors, we can try to transfer them
                    if hasattr(original_visual, 'vertex_colors') and original_visual.vertex_colors is not None:
                        # Can't directly transfer vertex colors after decimation
                        # as vertex count changed, but note the limitation
                        logger.info("Note: Vertex colors may not be preserved after decimation")

                    # For textures, UV mapping will be lost with standard decimation
                    if has_uvs:
                        logger.warning(
                            "UV coordinates not preserved during decimation. "
                            "Install pyfqmr for UV-preserving decimation: pip install pyfqmr"
                        )
                        uvs_preserved = False
                except Exception as e:
                    logger.debug(f"Could not transfer visual data: {e}")

        return {
            'mesh': decimated,
            'vertices': np.array(decimated.vertices),
            'faces': np.array(decimated.faces),
            'vertex_count': len(decimated.vertices),
            'face_count': len(decimated.faces),
            'has_uvs': uvs_preserved,  # Only true if we actually preserved them
            'has_texture': has_texture and uvs_preserved,  # Texture only useful with UVs
            'texture_info': texture_info,
            'uvs_preserved': uvs_preserved,
        }
    
    def _export_mesh(self, mesh_data: dict, texture_path: Optional[Path] = None) -> Path:
        """Export mesh to configured format with proper texture handling.

        Args:
            mesh_data: Dictionary containing mesh data.
            texture_path: Optional path to texture file for embedding.

        Returns:
            Path to the exported mesh file.

        Format-specific texture handling:
            - GLB/GLTF: Embeds texture directly in the file
            - OBJ: Copies .mtl and texture files alongside the .obj
            - PLY: Textures not supported (vertex colors only)
            - FBX: Handled via Blender conversion with embedded textures
        """
        import trimesh

        mesh = mesh_data['mesh']
        fmt = self.config.export_format
        texture_info = mesh_data.get('texture_info', {})

        # Get texture path from mesh_data if not provided
        if texture_path is None:
            texture_path = texture_info.get('texture_path')

        if fmt == ExportFormat.FBX:
            output_file = self.output_path / "mesh.fbx"
            self._export_fbx(mesh, output_file, texture_path)

        elif fmt in (ExportFormat.GLB, ExportFormat.GLTF):
            ext = ".glb" if fmt == ExportFormat.GLB else ".gltf"
            output_file = self.output_path / f"mesh{ext}"
            self._export_gltf(mesh, output_file, texture_path, mesh_data)

        elif fmt == ExportFormat.OBJ:
            output_file = self.output_path / "mesh.obj"
            self._export_obj(mesh, output_file, texture_path, texture_info)

        elif fmt == ExportFormat.PLY:
            output_file = self.output_path / "mesh.ply"
            self._export_ply(mesh, output_file, mesh_data)

        else:
            raise ValueError(f"Unsupported format: {fmt}")

        logger.info(f"Exported mesh to: {output_file}")
        return output_file

    def _export_gltf(self, mesh, output_path: Path, texture_path: Optional[Path],
                     mesh_data: dict) -> None:
        """Export mesh as GLB/GLTF with embedded texture.

        Args:
            mesh: The trimesh mesh object.
            output_path: Output file path (.glb or .gltf).
            texture_path: Optional path to texture file to embed.
            mesh_data: Dictionary containing mesh metadata.
        """
        import trimesh

        has_texture = mesh_data.get('has_texture', False)
        has_uvs = mesh_data.get('has_uvs', False)

        # If we have a texture path but mesh doesn't have texture applied, apply it
        if texture_path and texture_path.exists() and has_uvs:
            try:
                from PIL import Image
                img = Image.open(texture_path)

                # Ensure we have UV coordinates
                if hasattr(mesh.visual, 'uv') and mesh.visual.uv is not None:
                    uv = mesh.visual.uv
                else:
                    logger.warning("No UV coordinates found, texture cannot be applied")
                    mesh.export(str(output_path))
                    return

                # Create PBR material with the texture
                material = trimesh.visual.material.PBRMaterial(
                    baseColorTexture=img,
                    metallicFactor=0.0,
                    roughnessFactor=0.5,
                )

                # Apply texture visuals
                mesh.visual = trimesh.visual.TextureVisuals(
                    uv=uv,
                    material=material
                )

                logger.info(f"Embedded texture {texture_path.name} into {output_path.suffix}")

            except Exception as e:
                logger.warning(f"Could not embed texture: {e}")

        # Export - trimesh will handle embedding for GLB
        mesh.export(str(output_path))

    def _export_obj(self, mesh, output_path: Path, texture_path: Optional[Path],
                    texture_info: dict) -> None:
        """Export mesh as OBJ with associated MTL and texture files.

        Args:
            mesh: The trimesh mesh object.
            output_path: Output file path (.obj).
            texture_path: Optional path to texture file to copy.
            texture_info: Dictionary with texture/MTL metadata.
        """
        # Export the OBJ file
        mesh.export(str(output_path))

        # Copy MTL file if present
        source_mtl = texture_info.get('mtl_path')
        if source_mtl and source_mtl.exists():
            dest_mtl = output_path.with_suffix('.mtl')
            shutil.copy2(source_mtl, dest_mtl)
            logger.info(f"Copied MTL file to: {dest_mtl}")

            # Update MTL file to reference the new texture location if needed
            if texture_path and texture_path.exists():
                self._update_mtl_texture_path(dest_mtl, texture_path.name)

        # Copy texture file
        if texture_path and texture_path.exists():
            dest_texture = self.output_path / texture_path.name
            if dest_texture != texture_path:
                shutil.copy2(texture_path, dest_texture)
                logger.info(f"Copied texture to: {dest_texture}")

    def _update_mtl_texture_path(self, mtl_path: Path, texture_filename: str) -> None:
        """Update MTL file to reference the correct texture filename.

        Args:
            mtl_path: Path to the MTL file.
            texture_filename: New texture filename to reference.
        """
        try:
            with open(mtl_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # Replace map_Kd paths with the new texture filename
            import re
            updated_content = re.sub(
                r'(map_Kd\s+).*$',
                f'\\1{texture_filename}',
                content,
                flags=re.MULTILINE
            )

            with open(mtl_path, 'w', encoding='utf-8') as f:
                f.write(updated_content)

        except Exception as e:
            logger.warning(f"Could not update MTL texture path: {e}")

    def _export_ply(self, mesh, output_path: Path, mesh_data: dict) -> None:
        """Export mesh as PLY (vertex colors only, no texture support).

        Args:
            mesh: The trimesh mesh object.
            output_path: Output file path (.ply).
            mesh_data: Dictionary containing mesh metadata.

        Note:
            PLY format does not support UV texture mapping. If the mesh has
            a texture, vertex colors can be baked from the texture, but this
            is lossy. A warning is logged if texture data will be lost.
        """
        has_texture = mesh_data.get('has_texture', False)

        if has_texture:
            logger.warning(
                "PLY format does not support textures. "
                "Texture information will be lost. "
                "Consider using GLB or OBJ format for textured meshes."
            )

            # Optionally bake texture to vertex colors if possible
            if hasattr(mesh.visual, 'to_color') and callable(mesh.visual.to_color):
                try:
                    mesh.visual = mesh.visual.to_color()
                    logger.info("Converted texture to vertex colors for PLY export")
                except Exception as e:
                    logger.debug(f"Could not convert texture to vertex colors: {e}")

        mesh.export(str(output_path))
    
    def _export_fbx(self, mesh, output_path: Path,
                     texture_path: Optional[Path] = None) -> None:
        """Export mesh as FBX with embedded texture.

        Note: trimesh doesn't natively support FBX export,
        so we use Blender for conversion. The texture is embedded
        in the FBX file during conversion.

        Args:
            mesh: The trimesh mesh object.
            output_path: Output file path (.fbx).
            texture_path: Optional path to texture file to embed.
        """
        try:
            # Try using Blender in background mode
            import bpy

            # This would work if running inside Blender
            # For standalone, we fall back to GLB
            raise ImportError("Not in Blender context")

        except ImportError:
            # Fall back to GLB export (widely compatible)
            logger.warning("FBX export requires Blender. Exporting as GLB instead.")
            glb_path = output_path.with_suffix('.glb')
            mesh.export(str(glb_path))

            # Optionally try to convert with external tool
            self._try_convert_to_fbx(glb_path, output_path, texture_path)
    
    def _try_convert_to_fbx(self, glb_path: Path, fbx_path: Path,
                            texture_path: Optional[Path] = None) -> None:
        """Try to convert GLB to FBX using available tools.

        Args:
            glb_path: Path to the source GLB file.
            fbx_path: Path for the output FBX file.
            texture_path: Optional path to texture file for explicit assignment.
        """
        # Try Blender command line
        blender = shutil.which("blender")
        if blender:
            # Build Blender script with optional texture handling
            texture_script = ""
            if texture_path and texture_path.exists():
                texture_script = f'''
# Try to assign texture if not already embedded
for obj in bpy.data.objects:
    if obj.type == 'MESH':
        for mat_slot in obj.material_slots:
            if mat_slot.material:
                mat = mat_slot.material
                mat.use_nodes = True
                nodes = mat.node_tree.nodes
                # Find or create principled BSDF
                principled = None
                for node in nodes:
                    if node.type == 'BSDF_PRINCIPLED':
                        principled = node
                        break
                if principled:
                    # Check if texture already connected
                    base_color_input = principled.inputs.get('Base Color')
                    if base_color_input and not base_color_input.is_linked:
                        # Add image texture node
                        tex_node = nodes.new('ShaderNodeTexImage')
                        tex_node.image = bpy.data.images.load("{str(texture_path).replace(chr(92), '/')}")
                        mat.node_tree.links.new(tex_node.outputs['Color'], base_color_input)
'''

            script = f'''
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath="{str(glb_path).replace(chr(92), '/')}")
{texture_script}
bpy.ops.export_scene.fbx(filepath="{str(fbx_path).replace(chr(92), '/')}", embed_textures=True, path_mode='COPY')
'''
            try:
                subprocess.run([
                    blender, "--background", "--python-expr", script
                ], check=True, capture_output=True, timeout=60)
                logger.info("Converted to FBX using Blender")
                return
            except Exception as e:
                logger.warning(f"Blender FBX conversion failed: {e}")

        logger.info(f"GLB file available at: {glb_path}")
