"""Cycles Light Path events and an opt-in proxy for older renderers."""

from urllib.parse import quote

from ... import ConversionError
from ._resolve import trace_source
from .combinators import _shader_input, _white_transparent


_OUTPUTS = {
    'Is Camera Ray': 'visible_camera',
    'Is Shadow Ray': 'visible_shadow',
    'Is Diffuse Ray': 'visible_diffuse',
    'Is Glossy Ray': 'visible_glossy',
    'Is Transmission Ray': 'visible_transmission',
}


def _path_events(integrator):
    kind = integrator.get('type')
    if kind in ('path', 'volpath'):
        return True
    if kind in ('aov', 'moment', 'stokes'):
        children = [v for v in integrator.values() if isinstance(v, dict)]
        return bool(children) and all(_path_events(child) for child in children)
    return False


def event_field(ctx, name):
    """Only path and volpath supply the previous scattering and shadow bits."""
    from .fields import available
    if name not in _OUTPUTS and name != 'Is Volume Scatter Ray':
        return None
    if not getattr(ctx, 'current_material_name', None) or not available('blender_light_path'):
        return None
    if not _path_events(getattr(ctx, 'shader_integrator', {})):
        return None
    return {'type': 'blender_light_path', 'channel': name}


def native_object_shadow_visibility(ctx):
    """Check the paired shape property and the integrator's shadow event."""
    import mitsuba as mi
    return (hasattr(getattr(mi, 'RayMask', None), 'Shadow')
            and hasattr(mi.Shape, 'visibility_mask')
            and hasattr(mi.SurfaceInteraction3f, 'ray_mask')
            and _path_events(getattr(ctx, 'shader_integrator', {})))


def _has_event(value):
    return (isinstance(value, dict) and
            (value.get('type') == 'blender_light_path' or
             any(_has_event(v) for v in value.values())))


def _predicate(socket, stack, visiting):
    node, output, stack = trace_source(socket, stack)
    if node is None:
        return set() if getattr(output, 'default_value', None) == 0. else None
    if node.type == 'LIGHT_PATH':
        name = _OUTPUTS.get(output.name)
        return {name} if name else None
    if node.type != 'MATH' or node.operation not in ('ADD', 'MAXIMUM'):
        return None
    # A clamped Mix factor makes ADD and MAXIMUM equivalent on indicators,
    # including when transmission and diffuse/glossy are both true.
    key = node.as_pointer(), stack
    if key in visiting:
        raise ConversionError(f'Cycle in Light Path predicate at "{node.name}".')
    a, b = (_predicate(node.inputs[i], stack, visiting | {key}) for i in range(2))
    return None if a is None or b is None else a | b


def visibility_fallback(ctx, ref):
    """Recognize a clear second branch at the surface root only."""
    import mitsuba as mi
    if (ref.node.type != 'MIX_SHADER' or not hasattr(getattr(mi, 'RayMask', None), 'Diffuse')
            or hasattr(mi.SurfaceInteraction3f, 'ray_mask')):
        return ref, None
    node = ref.node
    first = _shader_input(node.inputs[1], ref.stack)
    second = _shader_input(node.inputs[2], ref.stack)
    if first is None or not _white_transparent(ctx, second):
        return ref, None
    flags = _predicate(node.inputs['Fac'], ref.stack, set())
    if not flags or flags == {'visible_shadow'}:
        return ref, None
    return first, {flag: False for flag in sorted(flags)}


def record_fallback(ctx, result, material, visibility):
    # A direction sample on an area emitter has no incoming path event.
    # A tagged camera hit alone cannot reproduce direct emitter sampling.
    if _has_event(result['emitter']):
        raise ConversionError('Light Path on area radiance is unavailable during light sampling.')
    if visibility is None:
        return result
    if result['emitter'] is not None:
        raise ConversionError('Shape visibility cannot reproduce light-path-dependent emission.')
    key = 'transparent_visibility/' + quote(material.name_full, safe='')
    ctx.scene_loss(key, f'Material "{material.name}" uses shape visibility for '
                   f'{", ".join(visibility)}. Each skipped pane bypasses the '
                   'transparent bounce limit.')
    result['ray_visibility'] = visibility
    return result


def apply_visibility(ctx, entry, mat_id, *, exclude_shadow=False):
    """Combine material visibility proxies with an object shadow exclusion."""
    if ctx.material_ray_visibility:
        for variants in (ctx.shadowless_materials, ctx.primary_materials):
            mat_id = next((k for k, v in variants.items() if v == mat_id), mat_id)
        entry.update(ctx.material_ray_visibility.get(mat_id, {}))
    if exclude_shadow:
        entry['visible_shadow'] = False
