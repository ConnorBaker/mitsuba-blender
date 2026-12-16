"""Converters for Blender closure combinators and emission."""

import copy

from ... import ConversionError
from . import convert_shader_node, node_converter
from .textures import _math, _switch_float_operand
from ._resolve import (Constant, NodeRef, _to_color, eval_color, eval_float, resolve,
                       scalar_from_socket, trace_source)


DEFAULT_BSDF = {
    'type': 'diffuse',
    'reflectance': {'type': 'rgb', 'value': 0.0},
}


def _shader_input(socket, stack, *, required_type=None):
    child, _, child_stack = trace_source(socket, stack, required_type=required_type)
    return NodeRef(child, child_stack) if child is not None else None


def _closure(ctx, ref):
    # An empty shader contributes zero scattering and zero emission.
    if ref is None:
        return {'bsdf': copy.deepcopy(DEFAULT_BSDF), 'emitter': None}
    return convert_shader_node(ctx, ref)


def _radiance(emitter):
    if emitter is None:
        return [0.0, 0.0, 0.0]
    if emitter.get('type') != 'area' or not emitter.get('twosided'):
        raise ConversionError('Combining emission requires two-sided area emitters.')
    return _unpack(emitter['radiance'])


def _unpack(params):
    if params['type'] == 'rgb':
        value = params['value']
        return [value] * 3 if isinstance(value, (int, float)) else value
    if params['type'] == 'srgb' and 'color' in params:
        return params['color']
    return params


def _emitter(ctx, radiance):
    if not isinstance(radiance, dict):
        if not any(radiance):
            return None
        radiance = ctx.spectrum(radiance)
    return {'type': 'area', 'radiance': radiance, 'twosided': True}


def _combine_emission(ctx, first, second, weight=None):
    """Emit the sum or affine combination of both closure trees."""
    if first is None and second is None:
        return None
    a, b = _radiance(first), _radiance(second)
    # A smooth mesh presents a geometric frame to an area sample but a
    # shading frame to a direct hit. Bind the per-corner normals once.
    if (getattr(ctx, 'use_cycles_surface', False) and (first is None or second is None)
            and isinstance(weight, dict) and weight.keys() == {'type', 'weight_type', 'blend'}
            and weight['type'] == 'layer_weight' and weight['weight_type'] == 'FACING'
            and (first or second)['radiance'].get('type') == 'rgb'):
        from .layered_emission import facing_mask
        return _emitter(ctx, facing_mask((first or second)['radiance'], weight, first is None))
    if not any(isinstance(x, dict) for x in (a, b, weight)):
        wa, wb = (1., 1.) if weight is None else (1. - weight, weight)
        radiance = [wa * x + wb * y for x, y in zip(a, b)]
    elif weight is None:
        radiance = _math('in[0] + in[1]', a, b)
    else:
        radiance = _math('lerp(in[0], in[1], clip(in[2], 0, 1))', a, b, weight)
    return _emitter(ctx, radiance)


@node_converter('EMISSION')
def convert_emission(ctx, ref):
    inputs = ref.node.inputs
    strength = eval_float(ctx, inputs['Strength'], stack=ref.stack)
    if isinstance(strength, dict) and strength.get('type') == 'math' and 'in0' not in strength:
        # Preserve a uniform emitter for constant arithmetic expressions.
        strength = scalar_from_socket(ctx, inputs['Strength'], stack=ref.stack)
    if strength == 0:
        return _closure(ctx, None)
    color = _unpack(eval_color(ctx, inputs['Color'], stack=ref.stack))
    if strength == 1:
        radiance = color
    elif isinstance(strength, dict) or isinstance(color, dict):
        radiance = _math('in[0] * in[1]', color, strength)
    else:
        radiance = [c * strength for c in color]
    return {'bsdf': copy.deepcopy(DEFAULT_BSDF), 'emitter': _emitter(ctx, radiance)}


@node_converter('HOLDOUT')
def convert_holdout(ctx, ref):
    ctx.scene_loss('holdout', f'Holdout node "{ref.node.name}" is approximated by a null BSDF.')
    return {'type': 'null'}


@node_converter('ADD_SHADER')
def convert_add(ctx, ref):
    a, b = (_closure(ctx, _shader_input(s, ref.stack)) for s in ref.node.inputs[:2])
    if a['bsdf'] == DEFAULT_BSDF:
        bsdf = b['bsdf']
    elif b['bsdf'] == DEFAULT_BSDF:
        bsdf = a['bsdf']
    else:
        raise ConversionError(f'Add Shader node "{ref.node.name}" needs unweighted '
                              'addition of two scattering closures.')
    return {'bsdf': bsdf, 'emitter': _combine_emission(ctx, a['emitter'], b['emitter'])}


def _white_transparent(ctx, ref):
    if ref is None or ref.node.type != 'BSDF_TRANSPARENT':
        return False
    color = resolve(ctx, ref.node.inputs['Color'], stack=ref.stack)
    return isinstance(color, Constant) and _to_color(color.value)[:3] == (1., 1., 1.)


def _is_shadow_ray(socket, stack):
    node, source, _ = trace_source(socket, stack)
    return (node is not None and node.type == 'LIGHT_PATH' and
            source.name == 'Is Shadow Ray')


@node_converter('MIX_SHADER')
def convert_mix(ctx, ref):
    from .visibility import event_field
    node = ref.node
    a = _shader_input(node.inputs[1], ref.stack)
    b = _shader_input(node.inputs[2], ref.stack)
    if (_white_transparent(ctx, b) and _is_shadow_ray(node.inputs['Fac'], ref.stack)
            and event_field(ctx, 'Is Shadow Ray') is None):
        # A plain shadow test does not require the general Light Path mask.
        # Shadow null events still participate in the integrator's depth cap.
        result = _closure(ctx, a)
        result['bsdf'] = {'type': 'shadowless', 'bsdf': result['bsdf']}
        return result

    weight = eval_float(ctx, node.inputs['Fac'], stack=ref.stack)
    if not isinstance(weight, dict):
        if weight <= 0.:
            return _closure(ctx, a)
        if weight >= 1.:
            return _closure(ctx, b)
    return _blend_closures(ctx, _closure(ctx, a), _closure(ctx, b), weight)


def _blend_closures(ctx, first, second, weight):
    # Cycles scales every closure independently. Keep emission on the area
    # light, and use the same weights for both BSDFs, including the black
    # scattering contribution of a pure Emission or empty input.
    x, y = first['bsdf'], second['bsdf']
    if ((x == DEFAULT_BSDF and y == DEFAULT_BSDF) or
            (x == {'type': 'null'} and y == {'type': 'null'})):
        bsdf = x
    elif x == {'type': 'null'}:
        bsdf = {'type': 'mask', 'opacity': weight, 'bsdf': y}
    elif y == {'type': 'null'}:
        # Keep the transparent event discrete. Mixing densities across a
        # null and an ordinary scattering lobe would give the wrong PDF.
        opacity = _math('1 - in[0]', weight) if isinstance(weight, dict) else 1.0 - weight
        bsdf = {'type': 'mask', 'opacity': opacity, 'bsdf': x}
    else:
        bsdf = {'type': 'blendbsdf', 'weight': weight, 'bsdf1': x, 'bsdf2': y}
    return {'bsdf': bsdf,
            'emitter': _combine_emission(ctx, first['emitter'], second['emitter'], weight)}


@node_converter('GeometryNodeSwitch')
def convert_linked_shader_switch(ctx, ref):
    '''Lower Blender's linked Shader Switch to a binary closure mixture.'''
    from .fields import _require
    node = ref.node
    selector = _switch_float_operand(ctx, ref, 'Switch')

    def branch(name):
        result = _shader_input(node.inputs[name], ref.stack, required_type='SHADER')
        if result is None:
            raise ConversionError(f'shader switch "{node.name}" selects an unlinked shader')
        return result

    if isinstance(selector, float):
        return _closure(ctx, branch('True' if selector > 0.0 else 'False'))

    _require('math')
    branches = []
    failure = f'dynamic shader switch "{node.name}" requires opaque Lambertian diffuse branches'
    for name in ('False', 'True'):
        child = branch(name)
        # blendbsdf merges both branches' flags before evaluating their
        # weight. Limit the dynamic case to the same opaque diffuse lobe.
        if child.node.type != 'BSDF_DIFFUSE':
            raise ConversionError(failure)
        result = _closure(ctx, child)
        bsdf = result['bsdf']
        if not (result['emitter'] is None and isinstance(bsdf, dict) and bsdf.get('type') == 'twosided'
                and bsdf.get('bsdf', {}).get('type') == 'diffuse'):
            raise ConversionError(failure)
        branches.append(result)
    # Compare the replicated Float before any luminance reduction, then
    # re-quantize the mask to exactly zero or one for blendbsdf's scalar read.
    mask = _math('in[0].r > 0', selector)
    weight = _math('in[0] > 0.5', mask)
    return _blend_closures(ctx, branches[0], branches[1], weight)
