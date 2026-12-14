'''Socket resolution for material export.

`resolve` follows node links through reroutes and muted nodes and classifies
what feeds an input socket:

- `Constant(value)`: the socket is unlinked
- `Texture(params)`: the socket is fed by a node with a registered texture
  converter, and `params` is the resulting Mitsuba texture dict.
- `Unsupported(reason)`: anything else, with a message naming the node that
  could not be handled.
'''
import mitsuba as mi
import drjit as dr

from typing import NamedTuple
from urllib.parse import quote
from ....io.exporter.export_context import ExportContext
from ... import ConversionError

ERROR_COLOR = [1.0, 0.0, 0.3]
FALLBACK_COLOR = [0.5, 0.5, 0.5]
_CONSTANT_FALLBACKS = {
    'ShaderNodeNewGeometry' : {
        'Backfacing' : 0.0,
        'Pointiness' : 0.5,
    },
}

class Constant:
    '''A constant: a float, or a tuple for vectors and colors.
    ``source_type`` is the Blender type of the socket it came from
    ('VALUE', 'VECTOR', 'RGBA') when known.'''

    def __init__(self, value, source_type=None):
        self.value = value
        self.source_type = source_type

    def __repr__(self):
        return f'Constant({self.value!r})'


class Texture:
    '''A Mitsuba texture dict produced by a registered texture converter.
    ``source_type`` is the Blender type of the output socket that produced
    it ('VALUE', 'VECTOR', 'RGBA') when known.'''

    def __init__(self, params, source_type=None):
        self.params = params
        self.source_type = source_type

    def __repr__(self):
        return f'Texture({self.params!r})'


class Unsupported:
    '''Marks a socket whose input cannot be converted, with the reason.'''

    def __init__(self, reason):
        self.reason = reason

    def __repr__(self):
        return f'Unsupported({self.reason!r})'


def _average(texture):
    ''' Mean of a texture over a 5x5 grid of UV samples

    Some Mitsuba parameters are read as float at construction and cannot
    take a texture, so a subgraph driving one has to collapse to a number.
    Callers check is_spatially_varying() first, so this is only reached
    when the value genuinely varies and the result is an approximation.
    The grid size is arbitrary: 25 samples are cheap at export time and no
    choice is correct, since the parameter is constant over the surface
    either way.
    '''
    n = 5
    if 'scalar' in mi.variant():
        total = 0.0
        for i in range(n):
            for j in range(n):
                si = dr.zeros(mi.SurfaceInteraction3f)
                si.uv = mi.Point2f(i / (n - 1), j / (n - 1))
                total += float(texture.eval_1(si))
        return total / (n * n)
    x = dr.linspace(mi.Float, 0.0, 1.0, n)
    x, y = dr.meshgrid(x, x)
    si = dr.zeros(mi.SurfaceInteraction3f, dr.width(x))
    si.uv = mi.Point2f(x, y)
    return float(dr.slice(dr.mean(texture.eval_1(si)), 0))


def _average_vector(texture):
    '''As _average, but per channel, for parameters that take three floats'''
    n = 5
    if 'scalar' in mi.variant():
        total = [0.0, 0.0, 0.0 ]
        for i in range(n):
            for j in range(n):
                si = dr.zeros(mi.SurfaceInteraction3f)
                si.uv = mi.Point2f(i / (n - 1), j / (n - 1))
                c = texture.eval_3(si)
                total[0] += float(c.x)
                total[1] += float(c.y)
                total[2] += float(c.z)
        return [v / (n * n) for v in total]
    x = dr.linspace(mi.Float, 0.0, 1.0, n)
    x, y = dr.meshgrid(x, x)
    si = dr.zeros(mi.SurfaceInteraction3f, dr.width(x))
    si.uv = mi.Point2f(x, y)

    colors = texture.eval_3(si)
    return [float(dr.slice(dr.mean(c), 0)) for c in colors]

def _absolutify_filenames(params, directory):
    import os
    params = dict(params)
    for k, v in params.items():
        if k == 'filename' and isinstance(v, str) and not os.path.isabs(v):
            params[k] = os.path.join(directory, v)
        elif isinstance(v, dict):
            params[k] = _absolutify_filenames(v, directory)
    return params


def _unsupported_input(export_ctx, socket, stack, result):
    """Use an explicit socket fallback in relaxed mode only."""
    if export_ctx.strict:
        raise ConversionError(result.reason)
    owner = getattr(export_ctx, 'current_material_name', None) or _owner_name(
        NodeRef(socket.node, stack))
    path = (owner, *(node.name for node in stack), socket.node.name, socket.identifier)
    key = 'shader_input/' + '/'.join(quote(item, safe='') for item in path)
    export_ctx.scene_loss(key, f'{result.reason}. Using the socket default.')


def _host_scalar(value):
    """Read one value on scalar and JIT variants."""
    return float(value if isinstance(value, (float, int)) else dr.slice(value, 0))


def scalar_from_socket(export_ctx: ExportContext, socket, stack=(), *,
                       keep_spatial=False) -> float | dict:
    '''
    Fold a uniform graph to a scalar. Preserve a varying input when the
    plugin accepts a Field, otherwise report the UV-grid approximation.
    '''
    result = resolve(export_ctx, socket, stack=stack)
    if isinstance(result, Constant):
        return _constant_float(result)
    if isinstance(result, Unsupported):
        _unsupported_input(export_ctx, socket, stack, result)
        return _to_float(socket_default(socket))
    params = _absolutify_filenames(result.params, export_ctx.directory)

    texture = mi.load_dict(params)

    if not texture.is_spatially_varying():
        si = dr.zeros(mi.SurfaceInteraction3f)
        # float() does not unwrap a size-one CUDA array.
        return _host_scalar(texture.eval_1(si))
    if keep_spatial:
        return _float_field(export_ctx, result, explicit_color=True)
    export_ctx.scene_loss('scalar_texture_average',
        f'Approximating the spatially varying input "{socket.name}" of '
        f'"{socket.node.name}" by its mean over a UV grid.')
    return _average(texture)


def vector_from_socket(export_ctx: ExportContext, ref, socket, *, keep_spatial=False):
    '''
    Fold a uniform graph to a vector, optionally retaining spatial Fields.
    '''
    result = resolve(export_ctx, socket, stack=ref.stack)
    if isinstance(result, Constant):
        return _to_vector(result.value)
    if isinstance(result, Unsupported):
        _unsupported_input(export_ctx, socket, ref.stack, result)
        return _to_vector(socket_default(socket))
    params = _absolutify_filenames(result.params, export_ctx.directory)

    texture = mi.load_dict(params)

    if not texture.is_spatially_varying():
        si = dr.zeros(mi.SurfaceInteraction3f)
        c = texture.eval_3(si)
        return [_host_scalar(v) for v in c]
    if keep_spatial:
        return result.params
    export_ctx.scene_loss('vector_texture_average',
        f'Approximating the spatially varying input "{socket.name}" of '
        f'"{socket.node.name}" by its mean over a UV grid.')
    return _average_vector(texture)


_texture_converters = {}


def texture_converter(*node_types):
    '''Register a converter for a texture-producing shader node type (the
    value of `node.type`, e.g. TEX_IMAGE). The function receives
    (export_ctx, node, out_socket) and returns a Mitsuba texture dict, or
    raises ConversionError.'''
    def decorator(func):
        for node_type in node_types:
            _texture_converters[node_type] = func
        return func
    return decorator


def _active_output(tree):
    '''The live NodeGroupOutput node of a node group tree, or None

    A tree may hold several Group output nodes, only the one flagged
    is_active_output is evaluated, the rest are inert. If nothing is flagged,
    it takes the first one'''

    outs = [n for n in tree.nodes if n.type == 'GROUP_OUTPUT']
    return next((n for n in outs if n.is_active_output), None) or (outs[0] if outs else None)

def _index_of(sockets, socket):
    '''The position of `socket` in a node's inputs or outputs collection
    or None if it is not there'''
    for i, s in enumerate(sockets):
        if s == socket:
            return i
    return None


def _literal_switch_input(node, source):
    """Return one typed branch of a Blender shader switch with a literal selector."""
    binary = node.bl_idname == 'GeometryNodeSwitch'
    selector = node.inputs['Switch' if binary else 'Index']
    if selector.is_linked:
        raise ConversionError(f'shader switch "{node.name}" requires an unlinked selector')
    index = int(selector.default_value)
    if binary:
        selected = node.inputs['True' if index else 'False']
    else:
        if not 0 <= index < len(node.index_switch_items):
            raise ConversionError(f'shader switch "{node.name}" index {index} is out of range')
        selected = node.inputs[index + 1]

    if selected.type != source.type or source.type not in {'SHADER', 'RGBA', 'VECTOR', 'VALUE', 'INT', 'BOOLEAN'}:
        raise ConversionError(f'shader switch "{node.name}" has an unsupported socket type {source.type}')
    link = selected.links[0] if selected.is_linked else None
    if link is not None and not link.is_muted:
        if link.from_socket.type != selected.type:
            raise ConversionError(f'shader switch "{node.name}" requires a same-type branch link')
    elif source.type == 'SHADER':
        raise ConversionError(f'shader switch "{node.name}" selects an unlinked shader')
    return selected


def trace_source(socket, stack=(), *, required_type=None):
    '''Given an input socket and the current path, return where its value comes from
    This gives us two cases:
        - (node, out_socket, stack) a real node produces the value
        - (node, terminal, stack)   nothing does: `terminal` is where the walk stopped

    Raise a ConversionError when the links form a cycle (Blender permits cycles made
    of reroutes or muted nodes). If required_type is provided, reject conversions
    between the producing socket and the original input.'''

    original_input = socket
    visited = set()
    # The loop rewrites `socket` and `stack` in place and iterates.
    # Every branch either moves or stops (return)
    #
    # At the top of each iteration
    # - `socket` is an input socket which we want its feeding value
    # - `stack` lists the group instances we are currently inside, outermost first
    while socket.is_linked:
        if required_type is not None and socket != original_input and socket.type != required_type:
            raise ConversionError(f'"{socket.node.name}.{socket.name}" requires a {required_type} source path')
        key = (socket.as_pointer(), stack)
        if key in visited:
            raise ConversionError(f'the links feeding socket '
                                  f'"{socket.name}" of node '
                                  f'"{socket.node.name}" form a cycle')

        visited.add(key)

        link = socket.links[0]
        if link.is_muted:
            break
        if not link.is_valid:
            raise ConversionError(f'invalid link to "{socket.node.name}.{socket.name}"')

        node, source = link.from_node, link.from_socket
        if required_type is not None and source.type != required_type:
            raise ConversionError(f'"{socket.node.name}.{socket.name}" requires a {required_type} source path')
        # pass through
        if node.type == 'REROUTE':
            socket = node.inputs[0]

        elif node.mute:
            internal = [l for l in node.internal_links if l.to_socket == source]
            if not internal:
                return None, socket, stack
            socket = internal[0].from_socket

        elif getattr(node, 'bl_idname', '') in {'GeometryNodeSwitch', 'GeometryNodeIndexSwitch'}:
            if source.type == 'VALUE' or (node.bl_idname == 'GeometryNodeSwitch' and source.type == 'SHADER'):
                selector = node.inputs[0]
                if selector.is_linked and selector.links[0].from_socket.type == 'VALUE':
                    return node, source, stack
            socket = _literal_switch_input(node, source)

        # We enter into a new group.
        elif node.type == 'GROUP':
            tree = node.node_tree
            if tree is None:
                raise ConversionError(f'group "{node.name}" has no node tree')

            active = _active_output(tree)
            if active is None:
                raise ConversionError(f'group "{node.name}" has no output node')

            stack = stack + (node,)
            i = _index_of(node.outputs, source)
            if i is None or i >= len(active.inputs):
                raise ConversionError(f'group "{node.name}" has no matching output')

            socket = active.inputs[i]

        # We are going outside the current group, hence we pop it, map the
        # Group input node's output to the same position input on the group node
        elif node.type == 'GROUP_INPUT':
            if not stack:
                raise ConversionError(f'group input "{node.name}" has no parent')
            # Equivalent to stack = list(stack); outer = stack.pop()
            outer, stack = stack[-1], stack[:-1]

            i = _index_of(node.outputs, source)
            if i is None or i >= len(outer.inputs):
                raise ConversionError(f'group "{outer.name}" has no matching input')

            # outer group input socket for the node.outputs -> source link
            socket = outer.inputs[i]
        else:
            return node, source, stack
    if required_type is not None and socket.type != required_type:
        raise ConversionError(f'"{socket.node.name}.{socket.name}" requires a {required_type} source path')
    return None, socket, stack

def socket_default(socket):
    '''The default value of a socket, as a float or tuple.'''
    value = socket.default_value
    if isinstance(value, (int, float)):
        return float(value)
    return tuple(value)


_LIGHT_EVALUATION = {
    'ShaderNodeLightAccumulation', 'ShaderNodeLightEvaluation', 'ShaderNodeLightInfo',
    'ShaderNodeLightIterInternalInput', 'ShaderNodeLightIterInternalOutput',
    'ShaderNodeShadowRaycast',
}


def resolve(export_ctx, socket, stack=(), *, required_type=None):
    '''Classify the input of a socket as Constant, Texture or Unsupported.'''
    try:
        node, source, stack = trace_source(socket, stack=stack, required_type=required_type)
    except ConversionError as e:
        return Unsupported(str(e))

    if node is None:
        return Constant(socket_default(source), source.type)

    if node.bl_idname in _LIGHT_EVALUATION or (
            node.bl_idname in ('ShaderNodeAttribute', 'ShaderNodeVectorTransform') and
            (getattr(node, 'attribute_type', None) == 'LIGHT' or
             getattr(node, 'convert_from', None) == 'LIGHT' or
             getattr(node, 'convert_to', None) == 'LIGHT' or
             ('LightIndex' in node.inputs and node.inputs['LightIndex'].is_linked))):
        export_ctx.scene_loss('shader_light_evaluation',
            f'Node "{node.name}" requires per-light evaluation or shadow queries. '
            'A static texture cannot reproduce its interaction with scene lights.')
    ref = NodeRef(node, stack)
    if node.type == 'OBJECT_INFO' and getattr(export_ctx, 'bindings', None) is not None:
        try:
            return Constant(export_ctx.bindings.info(source.name), source.type)
        except ConversionError as exc:
            export_ctx.scene_loss('object_info', str(exc))
            return Constant(_get_object_info(ref, source), source.type)
    if node.type == 'LIGHT_PATH':
        from .visibility import event_field
        params = event_field(export_ctx, source.name)
        if params is not None:
            return Texture(params, source.type)
    if node.type == 'BLACKBODY':
        temperature = resolve(export_ctx, node.inputs['Temperature'], stack=stack)
        if isinstance(temperature, Unsupported):
            return temperature
        if isinstance(temperature, Constant):
            from ..blackbody import scene_linear
            try:
                value = scene_linear(_constant_float(temperature))
            except (ConversionError, ImportError) as exc:
                return Unsupported(str(exc))
            return Constant(_convert(value, socket.type))
        from . import fields
        if not fields.available('blender_blackbody'):
            return Unsupported('Textured Blackbody requires the paired RGB renderer.')
        return Texture({'type': 'blender_blackbody', 'temperature': temperature.params},
                       source.type)
    if node.type == 'NEW_GEOMETRY' and source.name in (
            'Position', 'Incoming', 'Normal', 'True Normal'):
        from . import fields
        try:
            return Texture(fields.geometry(export_ctx, source), source.type)
        except ConversionError as exc:
            return Unsupported(str(exc))
    # Recent Blender classes such as ShaderNodeRadialTiling have no unique
    # legacy enum. Never register their shared CUSTOM value as a converter.
    converter = _texture_converters.get(node.bl_idname) or _texture_converters.get(node.type)
    if converter is not None:
        try:
            return Texture(converter(export_ctx, ref, source), source.type)
        except ConversionError as e:
            return Unsupported(str(e))

    backfacing = getattr(export_ctx, 'backfacing', None)
    if node.bl_idname == 'ShaderNodeNewGeometry' and \
            source.name == 'Backfacing' and backfacing is not None:
        return Constant(_convert(backfacing, required_type or socket.type))

    if ref.node.type in _GETTERS:
        getter = _GETTERS[ref.node.type]
    else:
        fallback = _CONSTANT_FALLBACKS.get(node.bl_idname)
        if fallback is not None and source.name in fallback:
            export_ctx.scene_loss('shader_constant',
                f'Node "{node.name}" of type {node.bl_idname} has no Mitsuba '
                'equivalent; substituting a constant.')
            return Constant(_convert(fallback[source.name], socket.type))

        return Unsupported(f'node "{node.name}" of type {node.type} is not '
                       f'supported (feeding socket "{socket.name}" of node '
                       f'"{socket.node.name}")')
    if node.type == 'LIGHT_PATH':
        _warn_light_path(export_ctx, ref, source)
    elif node.type == 'OBJECT_INFO':
        export_ctx.scene_loss('object_info',
            f'Object Info output "{source.name}" of "{node.name}" is '
            'replaced by a constant across instances.')
    try:
        return Constant(_convert(getter(ref, source), required_type or socket.type))
    except _Uncastable as e:
        return Unsupported(f'{e} (feeding socket "{socket.name}" of node '
                           f'"{socket.node.name}")')


def _constant_float(result):
    if result.source_type == 'VECTOR' and not isinstance(result.value, (int, float)):
        return sum(result.value[:3]) / 3.0
    return _to_float(result.value)


def _float_field(export_ctx, result, *, explicit_color=False):
    if result.source_type == 'VECTOR':
        return {'type': 'math', 'expr': 'mean(in[0])', 'in0': result.params}
    # A scalar socket can participate in a later RGB expression. Cast at
    # this edge before an outer Field chooses its evaluation width.
    if result.source_type == 'RGBA' and (explicit_color or export_ctx.use_cycles_surface or
            result.params.get('type') in {'noise_texture', 'white_noise',
                                          'blender_blackbody', 'ambient_occlusion',
                                          'rgb_curve'}):
        return {'type': 'math', 'expr': 'luminance(in[0])', 'in0': result.params}
    return result.params


def eval_float(export_ctx, socket, default=None, stack=(), *, explicit_color=False):
    '''Resolve a float socket to a float or a Mitsuba texture dict. On
    unsupported input, a warning is logged and the default is used (the
    socket default if none is given).

    Blender converts a colour to a float by its luminance and a vector by
    the mean of its components (Cycles' NODE_CONVERT_CF and NODE_CONVERT_VF).
    Mitsuba's monochromatic texture queries take the luminance, so a vector
    source is wrapped in a mean() expression. Set explicit_color for a
    scalar input that will be embedded in a subsequent RGB expression.'''
    result = resolve(export_ctx, socket, stack=stack)
    if isinstance(result, Constant):
        return _constant_float(result)
    if isinstance(result, Texture):
        return _float_field(export_ctx, result, explicit_color=explicit_color)

    _unsupported_input(export_ctx, socket, stack, result)
    return _to_float(default if default is not None else socket_default(socket))


def eval_color(export_ctx, socket, default=None, stack=()):
    '''Resolve a color socket to a Mitsuba spectrum or texture dict. On
    unsupported input, a warning is logged and the default is used (the
    socket default if none is given).'''
    result = resolve(export_ctx, socket, stack=stack)
    if isinstance(result, Constant):
        return _color_constant(export_ctx, result.value)
    if isinstance(result, Texture):
        return result.params

    _unsupported_input(export_ctx, socket, stack, result)

    return _color_constant(export_ctx, default if default is not None
                           else socket_default(socket))


def _color_constant(export_ctx, value):
    rgb = list(_to_color(value))[:3]
    if any(c < 0.0 or c > 1.0 for c in rgb):
        # Mitsuba's 'rgb' rejects reflectances outside [0, 1]; Cycles
        # accepts them (e.g. BSDF colors scaled up inside a Mix Shader)
        return {'type': 'srgb', 'color': rgb, 'unbounded': True}
    return export_ctx.spectrum(rgb)


def eval_vector(export_ctx, socket, default=None, stack=()):
    '''Resolve a vector socket to a 3-component value or a Mitsuba texture
    dict. Unlike eval_color the result carries no colour semantics, so
    constants are emitted as raw values and the fallback is the socket
    default rather than the error colour.'''

    result = resolve(export_ctx, socket, stack=stack)
    if isinstance(result, Constant):
        return _to_vector(result.value)
    if isinstance(result, Texture):
        return result.params

    _unsupported_input(export_ctx, socket, stack, result)
    return _to_vector(default if default is not None else socket_default(socket))



#############################
##  Value representations  ##
#############################

class _Uncastable(Exception):
    pass


def _luminance(rgb):
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def _to_float(value):
    if isinstance(value, (int, float)):
        return float(value)
    return _luminance(value)


def _to_vector(value):
    if isinstance(value, (int, float)):
        return (float(value),) * 3
    # Blender 5.3 exposes two components for Radial Tiling's Vector.
    # Field constants carry three components. Its Z input is unused.
    value = tuple(value)
    return value + (0.,) if len(value) == 2 else value[:3]


def _to_color(value):
    if isinstance(value, (int, float)):
        value = float(value)
        return (value, value, value, 1.0)
    value = tuple(value)
    if len(value) == 3:
        return value + (1.0,)
    return value


_SOCKET_CONVERTERS = {
    'VALUE': _to_float,
    'VECTOR': _to_vector,
    'RGBA': _to_color,
}


def _convert(value, socket_type):
    converter = _SOCKET_CONVERTERS.get(socket_type)
    if converter is None:
        raise _Uncastable(f'cannot cast into a socket of type {socket_type}')
    return converter(value)

####################
##  Nodes         ##
####################

class NodeRef(NamedTuple):
    node : object
    stack: tuple


def _get_rgb(ref, out_socket):
    # The value lives on the output socket; node.color is the header color.
    node = ref.node
    return tuple(node.outputs['Color'].default_value)


def _get_value(ref, out_socket):
    node = ref.node
    return float(node.outputs['Value'].default_value)

def _get_object_info(ref, out_socket):
    # Used only after reporting the missing placement explicitly.
    if out_socket.name == 'Random':
        return 0.5
    if out_socket.type == 'VALUE':
        return 0.0
    return (0.0, 0.0, 0.0)


_LIGHT_PATH_DEFAULTS = {
    'Is Camera Ray': 1.0,
    'Is Shadow Ray': 0.0,
    'Is Diffuse Ray': 0.0,
    'Is Glossy Ray': 0.0,
    'Is Singular Ray': 0.0,
    'Is Reflection Ray': 0.0,
    'Is Transmission Ray': 0.0,
    'Ray Depth': 0.0,
    'Diffuse Depth': 0.0,
    'Glossy Depth': 0.0,
    'Transparent Depth': 0.0,
    'Transmission Depth': 0.0,
}


def _get_light_path(ref, out_socket):
    # TODO: these describe the path rather than the surface, and a Mitsuba
    # texture is evaluated from a SurfaceInteraction which carries none of
    # it. Defaulting to a camera ray at depth zero reproduces the primary
    # appearance, which is roughly what EEVEE does for the outputs it
    # cannot support either.
    return _LIGHT_PATH_DEFAULTS.get(out_socket.name, 0.0)


def _owner_name(ref):
    '''Name of the material, light or world whose node tree holds the node
    (for a node inside a group, the one holding the outermost group node)'''
    import bpy
    tree = ref.stack[0].id_data if ref.stack else ref.node.id_data
    # The exporter may hand over evaluated copies of the owners
    tree = tree.original
    for collection in (bpy.data.materials, bpy.data.lights, bpy.data.worlds):
        for owner in collection:
            if getattr(owner, 'node_tree', None) == tree:
                return owner.name
    return tree.name


def _warn_light_path(export_ctx, ref, out_socket):
    '''Report a Light Path output that is replaced by a constant, once per
    owner and output'''
    owner = _owner_name(ref)
    key = (owner, out_socket.name)
    if key in export_ctx.light_path_warnings:
        return
    export_ctx.light_path_warnings.add(key)
    value = _LIGHT_PATH_DEFAULTS.get(out_socket.name, 0.0)
    export_ctx.scene_loss('light_path',
        f'"{owner}": Light Path output "{out_socket.name}" is '
        f'exported as {value:g}, its value for a camera ray at '
        'depth zero, for every ray.')

_GETTERS = {
    'RGB': _get_rgb,
    'VALUE': _get_value,
    'OBJECT_INFO' : _get_object_info,
    'LIGHT_PATH' : _get_light_path
}
