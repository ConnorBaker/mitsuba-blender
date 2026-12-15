"""MaterialX surface substitution without editing Blender node trees."""

import hashlib
from pathlib import Path
import shutil

import bpy

from ... import ConversionError
from .._identity import material_id
from .openpbr import require_rgb


def _copy_images(params, root, subfolder, copied, visited):
    """Resolve a self-contained resource set for XML and direct loading."""
    if id(params) in visited:
        return
    visited.add(id(params))
    for name, value in params.items():
        if isinstance(value, dict):
            _copy_images(value, root, subfolder, copied, visited)
        elif name == 'filename':
            path = Path(value).resolve(strict=True)
            if path not in copied:
                with path.open('rb') as source:
                    digest = hashlib.file_digest(source, 'sha256').hexdigest()
                relative = Path(subfolder) / ('mx-' + digest + path.suffix.lower())
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if target != path:
                    shutil.copyfile(path, target)
                copied[path] = relative.as_posix()
            params[name] = copied[path]


def wants_opaque_film(material):
    original = getattr(material, 'original', material)
    return getattr(getattr(original, 'mitsuba', None), 'use_materialx_opaque_film', False)


def convert_materialx(ctx, material, *, opaque_film=False):
    require_rgb('materialx_opaque_film' if opaque_film else 'open_pbr_surface')
    from mitsuba.python.materialx import load_materialx

    settings = material.original.mitsuba
    if opaque_film and not settings.materialx_file:
        raise ConversionError('Opaque film requires an external MaterialX file.')
    medium_handled = material_id(material, ctx) in getattr(ctx, 'volume_materials', {})
    if material.node_tree is not None and (opaque_film or not medium_handled):
        output = material.node_tree.get_output_node('CYCLES')
        if opaque_film and output is not None and output.inputs['Displacement'].is_linked:
            raise ConversionError('Opaque film cannot bind a Blender Displacement output.')
        if output is not None and output.inputs['Volume'].is_linked:
            raise ConversionError('A Blender Volume connection cannot be replaced by a '
                                  'MaterialX surface. Keep the volume conversion explicit.')
    path = bpy.path.abspath(settings.materialx_file, library=material.library)
    binding = {}
    if getattr(ctx, 'reconstruct_rgb_spectra', False):
        binding['reconstruct_rgb_spectra'] = True
    if settings.materialx_geometry or settings.materialx_look:
        binding.update(geometry=settings.materialx_geometry or None,
                       look=settings.materialx_look or None)
    if settings.materialx_units_per_meter:
        binding['scene_units_per_meter'] = settings.materialx_units_per_meter
    if settings.use_openpbr_subsurface:
        binding['subsurface_model'] = 'van_de_hulst'
    layers = 'cycles' if settings.use_cycles_layers else 'openpbr'
    if settings.use_openpbr_coat:
        if settings.use_cycles_layers:
            raise ConversionError('Select only one coating model.')
        layers = 'openpbr_coat'
    if opaque_film:
        binding['opaque_film'] = True
    result = load_materialx(
        path, material=settings.materialx_material or None,
        translate_standard_surface=settings.translate_standard_surface,
        layer_model=layers,
        luminance_scale=settings.luminance_scale or None,
        **binding,
    )
    ctx.materialx_converted = True
    surface = result['bsdf']
    eta = surface.get('specular_ior', 1.5)
    weight = surface.get('specular_weight', 1.)
    if (isinstance(eta, dict) or
            (surface.get('transmission_weight') and
             (eta == 1. or isinstance(weight, dict) or weight == 0.))):
        from mitsuba.python.ad.bsdfs.openpbr import OpenPBRSurface
        if not getattr(OpenPBRSurface, 'supports_spatial_indices', False):
            raise ConversionError('This MaterialX surface requires paired OpenPBR support '
                                  'for spatial and matched indices of refraction.')
    _copy_images(result, Path(ctx.directory), ctx.TEXTURES_FOLDER, {}, set())
    if 'interior' in result:
        from ..media import materialx_interior
        interior = result.pop('interior')
        if not ctx.use_volumes:
            ctx.scene_loss('materialx_volume_disabled', 'Disabling View Layer volumes '
                           'removes the optical interior of this MaterialX solid.')
        materialx_interior(ctx, material, interior)
        scene = ctx.volume_scene
        if (ctx.use_volumes and interior.get('albedo') and
                (scene.render.engine == 'CYCLES' or scene.mitsuba.use_cycles_path)
                and not scene.cycles.volume_bounces):
            ctx.log('Cycles volume bounces are zero. A scattering path inside the '
                    'MaterialX solid cannot continue through the exit surface.', 'WARN')
    result.setdefault('emitter', None)
    return result
