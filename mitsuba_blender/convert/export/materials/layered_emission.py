"""Angular attenuation of emission under Cycles coat and sheen layers."""

import numpy as np

from ... import ConversionError


_FIELD = 'blender_layered_emission'
_NORMAL = 'hsr_emit_normal'


def facing_mask(radiance, weight, second, *, bound=False):
    from .textures import _math
    coverage = weight if second else _math('1 - in[0]', weight)
    mask = {'type': _FIELD, 'coverage': coverage, 'radiance': radiance}
    if bound:
        mask['mesh_normal'] = {'type': 'mesh_attribute', 'name': 'vertex_' + _NORMAL}
    return mask


def attenuate(ctx, node, radiance, surface):
    from .fields import available

    if (surface is None or not surface.get('cycles_tables') or not available(_FIELD)
            or any(k in surface for k in ('normalmap', 'clearcoat_normalmap',
                                          'bump_reference'))):
        ctx.scene_loss('principled_layered_emission', f'Node "{node.name}" '
                       'requires paired angular emission without mapped or bumped normals.')
        return radiance

    field = {'type': _FIELD, 'radiance': radiance,
             'bump_map_correction': surface['bump_map_correction']}
    for key in ('clearcoat', 'sheen'):
        weight = surface[key]
        if isinstance(weight, dict) or weight > 0.:
            field.update((k, v) for k, v in surface.items()
                         if k == key or k.startswith(key + '_'))
    return field


def bind_emission_normals(ctx, data, parts, matrix, displacements):
    """Supply the same per-corner shading normal on light and BSDF samples.

    Emissive instances are exported as individual meshes. Bind here, after
    that decision, because the material is shared across all placements.
    """
    bound = False

    def bind(value, name):
        nonlocal bound
        if not isinstance(value, dict):
            return value
        if value.get('type') == _FIELD:
            if matrix is None or displacements.get(name) is not None:
                raise ConversionError(f'Layered emitter "{name}" needs a static mesh '
                                      'with final shading normals.')
            bound = True
            return {**value, 'mesh_normal': {'type': 'mesh_attribute',
                                             'name': 'vertex_' + _NORMAL}}
        # Mix and Add nodes can nest the radiance in a math field. Copy
        # only the changed path and leave the cached material untouched.
        result = value
        for key, child in value.items():
            converted = bind(child, name)
            if converted is not child:
                if result is value:
                    result = value.copy()
                result[key] = converted
        return result

    if not any(emitter for _, _, emitter, _, _ in parts):
        return parts
    result = [(name, bsdf, bind(emitter, name), visibility, mask)
              for name, bsdf, emitter, visibility, mask in parts]
    if not bound:
        return parts
    import mitsuba.python as backend
    if not getattr(backend, 'AREA_MESH_ATTRIBUTES', False):
        raise ConversionError('Layered emitters require sampled mesh attributes.')
    if any(name == _NORMAL for name, _ in data.colors):
        raise ConversionError(f'Layered emitter uses the reserved attribute "{_NORMAL}".')
    linear = np.asarray(ctx.transform_matrix(matrix).matrix, dtype=np.float64)[:3, :3]
    try:
        # Row vectors. PackedMesh transforms and normalizes each corner
        # before interpolation, reversing the winding for mirror scales.
        world = data.normals @ np.linalg.inv(linear)
    except np.linalg.LinAlgError as error:
        raise ConversionError('Singular transform on a layered emitter.') from error
    length = np.linalg.norm(world, axis=1, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 0.)):
        raise ConversionError('Invalid corner normal on a layered emitter.')
    data.colors.append((_NORMAL, np.ascontiguousarray(world / length, dtype=np.float32)))
    return result
