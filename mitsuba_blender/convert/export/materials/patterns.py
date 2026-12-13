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


@texture_converter('TEX_VORONOI')
def convert_voronoi(ctx, ref, output):
    fields._require('blender_voronoi')
    node = ref.node
    dim = int(node.voronoi_dimensions[0])
    kind = node.feature
    radius = kind == 'N_SPHERE_RADIUS'
    edge = kind == 'DISTANCE_TO_EDGE'
    channel = output.identifier.lower()
    if not output.enabled or channel not in ('distance', 'color', 'position', 'w', 'radius'):
        raise ConversionError(f'Unavailable Voronoi output {output.identifier!r} for {kind}.')
    params = {'type': 'blender_voronoi', 'dimensions': dim, 'channel': channel, 'feature': kind}
    if dim != 1:
        params['vector'] = fields._procedural_coordinate(ctx, ref)
    active = ['Scale', 'Randomness']
    if dim in (1, 4):
        active.append('W')
    if not radius:
        params['normalize'] = node.normalize
        active.extend(('Detail', 'Roughness', 'Lacunarity'))
    if kind == 'SMOOTH_F1':
        active.append('Smoothness')
    if dim != 1 and not (radius or edge):
        params['metric'] = node.distance
        if node.distance == 'MINKOWSKI':
            active.append('Exponent')
    _scalars(ctx, ref, params, active)
    if 'exponent' in params and not isinstance(params['exponent'], dict) and params['exponent'] <= 0.:
        raise ConversionError('Voronoi Minkowski requires a positive exponent.')
    if ((edge or channel in ('position', 'w')) and params.get('lacunarity') == 0.
            and params['detail'] != 0. and params['roughness'] != 0.):
        raise ConversionError('Fractal Voronoi position and edge outputs need nonzero lacunarity.')
    return params


@texture_converter('TEX_GABOR')
def convert_gabor(ctx, ref, output):
    fields._require('blender_gabor')
    node = ref.node
    channel = output.identifier.lower()
    if channel not in ('value', 'phase', 'intensity') or node.gabor_type not in ('2D', '3D'):
        raise ConversionError(f'Unsupported Gabor shader {node.gabor_type!r} {output.identifier!r}.')
    dim = int(node.gabor_type[0])
    params = {'type': 'blender_gabor', 'dimensions': dim, 'channel': channel,
              'vector': fields._procedural_coordinate(ctx, ref)}
    _scalars(ctx, ref, params, ('Scale', 'Frequency', 'Anisotropy'))
    # Blender displays both sockets as "Orientation". The identifiers
    # distinguish an angle in radians from a signed direction vector.
    orientation = next((s for s in node.inputs if s.identifier == f'Orientation {dim}D'), None)
    if orientation is None:
        raise ConversionError(f'Gabor shader is missing Orientation {dim}D.')
    if dim == 2:
        params['orientation'] = eval_float(ctx, orientation, stack=ref.stack)
    else:
        params['orientation'] = fields.vector(ctx, orientation, ref.stack)
    return params
