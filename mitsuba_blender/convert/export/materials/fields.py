"""Lower Blender procedural nodes to the paired Mitsuba Field plugins."""

from ... import ConversionError
from . import texture_converter
from . import coordinates
from .autobump import reference
from ._resolve import eval_color, eval_float, eval_vector, trace_source


def available(name):
    import mitsuba as mi
    return (hasattr(mi.ObjectType, 'Field') and mi.is_rgb and not mi.is_polarized and
            mi.PluginManager.instance().plugin_type(name) == mi.ObjectType.Field)


def _require(name):
    if not available(name):
        raise ConversionError(f'The {name} Field requires the paired JIT RGB renderer.')


def vector(ctx, socket, stack):
    """Encode a constant as raw, unbounded RGB for get_unbounded_texture."""
    value = eval_vector(ctx, socket, stack=stack)
    return value if isinstance(value, dict) else ctx.spectrum(value)


def _procedural_coordinate(ctx, ref):
    socket = ref.node.inputs['Vector']
    # A coordinate default applies only to the texture node's own socket.
    # An unconnected group input routed to it has its own authored value.
    source, terminal, _ = trace_source(socket, ref.stack)
    if source is None and terminal == socket:
        _require('texture_coordinate')
        point = coordinates.local_coordinate(generated=True)
    else:
        point = vector(ctx, socket, ref.stack)
    if ref.node.type == 'TEX_WHITE_NOISE':
        return point
    return _texture_mapping(ctx, point, getattr(ref.node, 'texture_mapping', None))


def _texture_mapping(ctx, point, mapping):
    """Cycles get_tex_mapping and TextureMapping::compute_transform.

    Texture storage has its own transform in addition to any Mapping node
    feeding Vector. A default transform skips the node even in NORMAL mode.
    """
    if mapping is None:
        return point
    axes = (mapping.mapping_x, mapping.mapping_y, mapping.mapping_z)
    shift = tuple(mapping.translation)
    angles = tuple(mapping.rotation)
    scale = tuple(mapping.scale)
    if axes == ('NONE', 'NONE', 'NONE'):
        point = ctx.spectrum([0., 0., 0.])
    elif axes != ('X', 'Y', 'Z'):
        from .textures import _math
        components = {'X': 'in[0].r', 'Y': 'in[0].g', 'Z': 'in[0].b', 'NONE': '0.0'}
        point = _math('rgb(' + ', '.join(components[a] for a in axes) + ')', point)
    elif not any(shift + angles) and scale == (1., 1., 1.):
        return point
    _require('mapping')
    kind = mapping.vector_type
    if kind in ('TEXTURE', 'NORMAL'):
        # Cycles keeps the texture storage matrix invertible.
        scale = tuple(s if abs(s) >= 1e-5 else (-1e-5 if s < 0. else 1e-5)
                      for s in scale)
    return {'type': 'mapping', 'vector': point, 'vector_type': kind,
            'location': ctx.spectrum(list(shift)),
            'rotation': ctx.spectrum(list(angles)),
            'scale': ctx.spectrum(list(scale))}


def _matrix(source, destination):
    import math
    from mitsuba import ScalarTransform4f
    try:
        transform = destination.inverted() @ source
        transform.inverted()
    except ValueError as exc:
        raise ConversionError('Shader coordinates require nonsingular transforms.') from exc
    if not all(math.isfinite(item) for row in transform for item in row):
        raise ConversionError('Nonfinite shader transform.')
    return ScalarTransform4f([list(row) for row in transform])


@texture_converter('CAMERA')
def convert_camera_data(ctx, ref, output):
    _require('blender_transform')
    if ctx.bindings.obj is None:
        raise ConversionError('Camera Data requires a surface shading position.')
    if output.name not in ('Camera', 'View Vector', 'View Z Depth', 'View Distance'):
        raise ConversionError(f'Unsupported Camera Data channel {output.name!r}.')
    # Camera quantities use the optical pose, before crop, shift and lens fit.
    camera = ctx.axis_mat @ ctx.bindings.frame('CAMERA')
    return {'type': 'blender_transform', 'channel': output.name,
            'transform': _matrix(ctx.bindings.frame('WORLD'), camera)}


@texture_converter('VECT_TRANSFORM')
def convert_vector_transform(ctx, ref, output):
    _require('blender_transform')
    node = ref.node
    src, dst = node.convert_from, node.convert_to
    if 'LIGHT' in (src, dst):
        raise ConversionError('Vector Transform cannot bind a per-light frame.')
    if src == dst:
        # Cycles bypasses even normal normalization in this case.
        return vector(ctx, node.inputs['Vector'], ref.stack)
    if node.vector_type not in ('NORMAL', 'POINT', 'VECTOR'):
        raise ConversionError(f'Unsupported Vector Transform type {node.vector_type!r}.')
    return {'type': 'blender_transform', 'channel': node.vector_type,
            'transform': _matrix(ctx.bindings.frame(src), ctx.bindings.frame(dst)),
            'vector': vector(ctx, node.inputs['Vector'], ref.stack)}


def _surface_coordinate(ctx, channel):
    _require('blender_surface_coordinate')
    if ctx.bindings.obj is None:
        raise ConversionError(f'{channel} requires a surface interaction.')
    details = {}
    destination = 'WORLD'
    if channel == 'Window':
        if ctx.bindings.window is None:
            raise ConversionError('Window requires a perspective or orthographic camera.')
        destination = 'CAMERA'
        details = ctx.bindings.window
    else:
        if channel == 'Normal':
            destination = 'OBJECT'
        details = reference(ctx)
    transform = ctx.axis_mat @ ctx.bindings.frame(destination)
    return {'type': 'blender_surface_coordinate', 'channel': channel, **details,
            'transform': _matrix(ctx.bindings.frame('WORLD'), transform)}


@texture_converter('TEX_COORD', 'UVMAP')
def convert_coordinate(ctx, ref, output):
    node = ref.node
    if getattr(node, 'from_instancer', False):
        raise ConversionError(f'Node "{node.name}" needs coordinates from its instancer.')
    if output.name == 'Camera':
        return convert_camera_data(ctx, ref, output)
    if output.name in ('Normal', 'Window', 'Reflection'):
        return _surface_coordinate(ctx, output.name)
    if node.type == 'UVMAP' or output.name == 'UV':
        if node.type == 'UVMAP' and node.uv_map:
            return {'type': 'blender_uv', 'uv_set': coordinates.uv_attribute(node.uv_map)}
        return {'type': 'blender_uv'}
    _require('texture_coordinate')
    if output.name == 'Generated':
        return coordinates.local_coordinate(generated=True)
    if output.name == 'Object':
        if node.object is None:
            return coordinates.local_coordinate(generated=False)
        obj = node.object.evaluated_get(ctx.deg)
        if ctx.motion and (obj.animation_data or obj.parent or obj.constraints):
            ctx.scene_loss('texture_coordinate_motion',
                           f'Texture Coordinate "{node.name}" freezes the transform of "{obj.name}".')
        transform = ctx.transform_matrix(obj.matrix_world)
        if abs(obj.matrix_world.determinant()) < 1e-12:
            raise ConversionError(f'Texture Coordinate object "{obj.name}" has a singular transform.')
        return {'type': 'texture_coordinate', 'channel': 'Object',
                'to_object': transform.inverse()}
    raise ConversionError(f'Unsupported Texture Coordinate output "{output.name}".')


@texture_converter('MAPPING')
def convert_mapping(ctx, ref, output):
    _require('mapping')
    node = ref.node
    params = {'type': 'mapping', 'vector_type': node.vector_type}
    for name in ('Vector', 'Location', 'Rotation', 'Scale'):
        if name == 'Location' and node.vector_type not in ('POINT', 'TEXTURE'):
            continue
        params[name.lower()] = vector(ctx, node.inputs[name], ref.stack)
    return params


@texture_converter('ShaderNodeRadialTiling')
def convert_radial_tiling(ctx, ref, output):
    _require('blender_radial_tiling')
    node = ref.node
    result = {
        'type': 'blender_radial_tiling', 'channel': output.name,
        'normalize': bool(node.normalize),
        'vector': vector(ctx, node.inputs['Vector'], ref.stack),
        'sides': eval_float(ctx, node.inputs['Sides'], stack=ref.stack),
    }
    if output.name == 'Segment ID':
        return result
    rounding = eval_float(ctx, node.inputs['Roundness'], stack=ref.stack)
    sides = result['sides']
    if (output.name != 'Segment Rotation' and (isinstance(sides, dict) or sides <= 2.)
            and (isinstance(rounding, dict) or 0. < rounding < 1.)):
        ctx.scene_loss('radial_tiling_degenerate',
            f'Radial Tiling "{node.name}" can reach a partially rounded two-sided '
            'polygon. Its Cycles fillet is singular. Using straight segments there.')
    result['roundness'] = rounding
    return result


@texture_converter('WAVELENGTH')
def convert_wavelength(ctx, ref, output):
    from mathutils import Color, Matrix
    _require('blender_wavelength')
    # Use Blender's OCIO transform before the nonnegative clamp. A Rec.709
    # clamp followed by conversion changes saturated colors in other gamuts.
    columns = [tuple(Color(axis).from_xyz_d65_to_scene_linear())
               for axis in Matrix.Identity(3)]
    transform = Matrix(columns).transposed().to_4x4()
    return {
        'type': 'blender_wavelength',
        'from_xyz': _matrix(transform, Matrix.Identity(4)),
        'nanometers': eval_float(ctx, ref.node.inputs['Wavelength'], stack=ref.stack),
    }


@texture_converter('TEX_GRADIENT')
def convert_gradient(ctx, ref, output):
    _require('gradient')
    return {'type': 'gradient', 'gradient_type': ref.node.gradient_type,
            'vector': _procedural_coordinate(ctx, ref)}


@texture_converter('TEX_WHITE_NOISE')
def convert_noise(ctx, ref, output):
    node = ref.node
    white = node.type == 'TEX_WHITE_NOISE'
    name = 'white_noise' if white else 'noise_texture'
    _require(name)
    dims = int(node.noise_dimensions[0])
    params = {'type': name, 'dimensions': dims,
              'channel': 'color' if output.name == 'Color' else 'fac'}
    if dims != 1:
        params['vector'] = _procedural_coordinate(ctx, ref)
    if dims in (1, 4):
        params['w'] = eval_float(ctx, node.inputs['W'], stack=ref.stack)
    if not white:
        params['noise_type'] = getattr(node, 'noise_type', 'FBM')
        params['normalize'] = bool(node.normalize)
        for name in ('Scale', 'Detail', 'Roughness', 'Lacunarity',
                     'Offset', 'Gain', 'Distortion'):
            socket = node.inputs.get(name)
            if socket is not None and socket.enabled:
                params[name.lower()] = eval_float(ctx, socket, stack=ref.stack)
    return params


@texture_converter('LAYER_WEIGHT')
def convert_layer_weight(ctx, ref, output):
    _require('layer_weight')
    if ref.node.inputs['Normal'].is_linked:
        raise ConversionError('Layer Weight with a custom normal needs a different shading frame.')
    return {'type': 'layer_weight', 'weight_type': output.name.upper(),
            **reference(ctx),
            'blend': eval_float(ctx, ref.node.inputs['Blend'], stack=ref.stack)}


@texture_converter('AMBIENT_OCCLUSION')
def convert_occlusion(ctx, ref, output):
    _require('ambient_occlusion')
    node = ref.node
    if node.only_local or node.inputs['Normal'].is_linked:
        raise ConversionError('Ambient Occlusion requires global tracing around the shading normal.')
    distance = eval_float(ctx, node.inputs['Distance'], stack=ref.stack)
    # Cycles' SVM compiler sets NODE_AO_GLOBAL_RADIUS for a constant
    # zero, including inputs disconnected by constant folding. A field
    # evaluating to zero at a shading point still means full visibility.
    if distance == 0.0:
        world = ctx.deg.scene_eval.world
        distance = world.light_settings.distance if world is not None else 10.0
    result = {'type': 'ambient_occlusion', 'channel': output.name,
              **reference(ctx),
              'samples': int(node.samples), 'inside': bool(node.inside),
              'distance': distance}
    if output.name == 'Color':
        result['color'] = eval_color(ctx, node.inputs['Color'], stack=ref.stack)
    ctx.uses_ambient_occlusion = True
    return result


def geometry(ctx, output):
    _require('blender_geometry')
    from mitsuba import ScalarTransform4f
    channel = getattr(output, 'name', output)
    return {'type': 'blender_geometry', 'channel': channel,
            **(reference(ctx) if channel == 'Normal' else {}),
            'to_blender': ScalarTransform4f([list(row) for row in ctx.axis_mat.inverted()])}



@texture_converter('TEX_SKY')
def convert_hosek_sky(ctx, ref, output):
    from .hosek_sky import encode, parameters, working_matrix

    node = ref.node
    if node.sky_type != 'HOSEK_WILKIE' or output.identifier != 'Color':
        raise ConversionError('Only the Hosek–Wilkie Sky Texture Color output is supported.')
    scene = getattr(getattr(ctx, 'deg', None), 'scene', None)
    if getattr(getattr(scene, 'cycles', None), 'shading_system', None) is not False:
        raise ConversionError('Hosek–Wilkie Sky Texture requires Cycles SVM material shading.')
    _require('blender_hosek_sky')
    theta, phi, xyz = parameters(node.sun_direction, node.turbidity, node.ground_albedo)
    return {'type': 'blender_hosek_sky', 'vector': _procedural_coordinate(ctx, ref),
            'sun_angles': encode([theta, phi]), 'xyz_model': encode(xyz),
            'xyz_to_rgb': encode(working_matrix())}
