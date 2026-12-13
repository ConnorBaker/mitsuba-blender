"""Cycles procedural color and factor outputs for paired RGB Fields."""

from ... import ConversionError
from . import fields, texture_converter
from ._resolve import eval_color, eval_float


def _params(ctx, ref, output, plugin, *inputs):
    fields._require(plugin)
    if output.identifier not in ('Color', 'Fac'):
        raise ConversionError(f'Unsupported {plugin} output "{output.identifier}".')
    params = {'type': plugin, 'channel': output.identifier.lower(),
              'vector': fields._procedural_coordinate(ctx, ref)}
    _scalars(ctx, ref, params, ('Scale', *inputs))
    return params


def _scalars(ctx, ref, params, names):
    for name in names:
        params[name.lower().replace(' ', '_')] = eval_float(
            ctx, ref.node.inputs[name], stack=ref.stack)


@texture_converter('TEX_WAVE')
def convert_wave(ctx, ref, output):
    node = ref.node
    params = _params(ctx, ref, output, 'blender_wave', 'Phase Offset', 'Distortion')
    params.update(wave_type=node.wave_type, wave_profile=node.wave_profile)
    if node.wave_type == 'BANDS':
        params['bands_direction'] = node.bands_direction
    else:
        params['rings_direction'] = node.rings_direction
    if params['distortion'] != 0.:
        _scalars(ctx, ref, params, ('Detail', 'Detail Scale', 'Detail Roughness'))
    return params


@texture_converter('TEX_BRICK')
def convert_brick(ctx, ref, output):
    node = ref.node
    params = _params(ctx, ref, output, 'blender_brick', 'Mortar Size', 'Mortar Smooth',
                     'Brick Width', 'Row Height')
    params.update(offset=node.offset, squash=node.squash,
                  offset_frequency=node.offset_frequency,
                  squash_frequency=node.squash_frequency)
    if params['channel'] == 'color':
        _scalars(ctx, ref, params, ('Bias',))
        for name in ('Color1', 'Color2', 'Mortar'):
            params[name.lower()] = eval_color(ctx, node.inputs[name], stack=ref.stack)
    return params


@texture_converter('TEX_MAGIC')
def convert_magic(ctx, ref, output):
    params = _params(ctx, ref, output, 'blender_magic', 'Distortion')
    params['turbulence_depth'] = ref.node.turbulence_depth
    return params
