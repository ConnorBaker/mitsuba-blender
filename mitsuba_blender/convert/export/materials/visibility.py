"""Compatibility with paired renderers predating per-event shader inputs."""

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


def apply_visibility(ctx, entry, mat_id):
    """Look through a material variant attached by object visibility."""
    if not ctx.material_ray_visibility:
        return
    for variants in (ctx.shadowless_materials, ctx.primary_materials):
        mat_id = next((k for k, v in variants.items() if v == mat_id), mat_id)
    entry.update(ctx.material_ray_visibility.get(mat_id, {}))
