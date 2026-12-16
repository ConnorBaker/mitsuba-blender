'''Texture and vector-input converters for material export.

Image data is referenced without side effects on the .blend file: images
that already exist on disk are copied verbatim, everything else (packed,
generated or edited images) is saved through a temporary copy of the
datablock or a read-only snapshot during render callbacks.

Besides the registered texture converters, this module provides two helpers
for other converters: BSDF converters call `convert_normal_input` on their
Normal input socket to wrap the produced BSDF in normalmap/bumpmap plugins,
and the world exporter calls `convert_environment_texture`.
'''

import os
import shutil

import bpy
from mathutils import Euler, Matrix

from ....compat import image_colorspace, set_image_data
from ....io.exporter.export_context import ExportContext

from ... import ConversionError
from .. import sanitize_attribute_name
from . import texture_converter
from ._resolve import (Constant, Texture, NodeRef, _constant_float, eval_color, eval_float,
                    eval_vector, resolve, scalar_from_socket,
                    vector_from_socket, trace_source)


########################
##  Image references  ##
########################

# File types Mitsuba can read directly; anything else is converted on export
_READABLE_EXTS = {'.bmp', '.exr', '.hdr', '.jpeg', '.jpg', '.pfm', '.png',
                  '.ppm', '.tga'}

_SAVE_FORMATS = {
    'BMP': '.bmp',
    'HDR': '.hdr',
    'JPEG': '.jpg',
    'PNG': '.png',
    'OPEN_EXR': '.exr',
    'TARGA': '.tga',
}

# Color spaces whose pixel values Mitsuba should use as-is
_DATA_COLORSPACES = {'Non-Color', 'Raw', 'Linear', 'Linear Rec.709'}

def _unique_name(cache, name):
    used = {os.path.basename(path) for path, _, _ in cache.values()}
    if name not in used:
        return name
    stem, ext = os.path.splitext(name)
    counter = 1
    while f'{stem}-{counter}{ext}' in used:
        counter += 1
    return f'{stem}-{counter}{ext}'


class ImageDataError(ConversionError):
    '''Raised when an image datablock has no usable pixel data.'''


# What Cycles samples wherever an image cannot be loaded
# (TEX_IMAGE_MISSING_* in cycles/kernel/types.h)
_MISSING_IMAGE = (1.0, 0.0, 1.0)
_MISSING_ALPHA = 1.0


def _lazy_load(image):
    '''Touch the first pixel to trigger Blender's lazy load. Images whose
    file is missing stay empty and raise here, which is not an error yet:
    the caller decides after checking `has_data`.'''
    try:
        _ = image.pixels[0]
    except (IndexError, RuntimeError):
        pass


def _snapshot(ctx, image, alpha=False):
    """Never create, edit or delete Blender datablocks in RenderEngine.render."""
    import mitsuba as mi
    import numpy as np

    cache = ctx.__dict__.setdefault('exported_images', {})
    key = (image.name_full, 'Alpha') if alpha else image.name_full
    if key in cache:
        return cache[key][:2]
    if not image.has_data:
        _lazy_load(image)
    if not image.has_data or image.channels not in (1, 3, 4):
        raise ImageDataError(f'No usable image data for "{image.name}"')
    folder = os.path.join(ctx.directory, ctx.TEXTURES_FOLDER)
    os.makedirs(folder, exist_ok=True)
    pixels = np.empty(len(image.pixels), dtype=np.float32)
    image.pixels.foreach_get(pixels)
    w, h = image.size
    pixels = pixels.reshape(h, w, image.channels)[::-1]
    suffix = ''
    if alpha:
        pixels = pixels[..., 3] if image.channels == 4 else np.ones((h, w), np.float32)
        suffix = '_alpha'
    if image.is_float or alpha:
        ext = '.exr'
        raw = True
    else:
        # RNA exposes encoded byte channels divided by 255. Restore the
        # original bytes and let the field decode only sRGB color data.
        pixels = np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8)
        ext = '.png'
        raw = False
    name = _unique_name(cache, bpy.path.clean_name(image.name) + suffix + ext)
    path = f'{ctx.TEXTURES_FOLDER}/{name}'
    mi.Bitmap(np.ascontiguousarray(pixels)).write(os.path.join(ctx.directory, path))
    cache[key] = (path, raw, image.is_dirty)
    return path, raw


def export_image(export_ctx, image):
    '''Copy or save an image into the textures subfolder of the export
    directory and return its path relative to the scene file. The Blender
    image datablock is never modified.'''
    cache = export_ctx.__dict__.setdefault('exported_images', {})
    key = image.name_full
    if key in cache:
        path, raw, was_dirty = cache[key]
        if was_dirty == image.is_dirty and os.path.isfile(os.path.join(export_ctx.directory, path)):
            return path, raw

    folder = os.path.join(export_ctx.directory,
                          export_ctx.TEXTURES_FOLDER)
    os.makedirs(folder, exist_ok=True)

    source = ''
    raw = False
    if image.filepath_raw and not image.packed_file:
        source = bpy.path.abspath(image.filepath_raw, library=image.library)
    # Fallback: resolve by basename when the full path doesn't exist
    # (common with scenes authored on Windows and opened on Linux)
    if source and not os.path.isfile(source):
        basename = os.path.basename(source)
        blend_dir = os.path.dirname(bpy.data.filepath)
        if blend_dir:
            for root, dirs, files in os.walk(blend_dir):
                if basename in files:
                    source = os.path.join(root, basename)
                    break

    if source and os.path.isfile(source) and not image.is_dirty \
            and os.path.splitext(source)[1].lower() in _READABLE_EXTS:
        name = _unique_name(cache, os.path.basename(source))
        target = os.path.join(folder, name)
        if os.path.abspath(source) != os.path.abspath(target):
            # An earlier export may have left a read-only copy behind, and
            # copying the mode of a read-only source would create one
            if os.path.exists(target):
                os.chmod(target, 0o644)
            shutil.copyfile(source, target)
    elif export_ctx.blender_result or export_ctx.use_cycles_surface:
        return _snapshot(export_ctx, image)
    else:

        if not image.has_data:
            image.buffers_free()
            _lazy_load(image)

        if not image.has_data:
            for sibling in bpy.data.images:
                if sibling == image:
                    continue
                # Strong match: same file on disk
                if sibling.filepath and sibling.filepath == image.filepath:
                    pass
                # Weak match: same stem, but only if same dimensions and colorspace
                elif (sibling.name.split('.')[0] == image.name.split('.')[0]
                    and sibling.size[:] == image.size[:]
                    and sibling.size[0] > 0
                    and image_colorspace(sibling) == image_colorspace(image)):
                    pass
                else:
                    continue
                # Try to load the candidate
                if sibling.packed_file and not sibling.has_data:
                    sibling.buffers_free()
                    _lazy_load(sibling)
                if sibling.has_data:
                    export_ctx.scene_loss('image_substitution',
                        f'Image "{image.name}" has no data; using'
                        f'sibling "{sibling.name}" instead')
                    image = sibling
                    break

        if not image.has_data:
            raise ImageDataError(
                f'image "{image.name}" has no data (file '
                f'"{image.filepath_raw}" is missing or unreadable)')

        import numpy as np
        file_format = image.file_format
        if file_format not in _SAVE_FORMATS:
            file_format = 'OPEN_EXR' if image.is_float else 'PNG'
        ext = _SAVE_FORMATS[file_format]
        base = image.name if not image.name.lower().endswith(ext) \
            else image.name[:-len(ext)]
        name = _unique_name(cache, f'{base}{ext}')
        copy = image.copy()
        try:
            if image.is_float:
                set_image_data(copy)
                raw = True
            pixels = np.empty(len(image.pixels), dtype=np.float32)
            image.pixels.foreach_get(pixels)
            copy.pixels.foreach_set(pixels)
            copy.filepath_raw = os.path.join(folder, name)
            copy.file_format = file_format
            copy.save()
        finally:
            bpy.data.images.remove(copy)


    path = f'{export_ctx.TEXTURES_FOLDER}/{name}'
    cache[key] = (path, raw, image.is_dirty)
    return path, raw


######################
##  UV coordinates  ##
######################

# Blender addresses the first image row at v = 1, Mitsuba at v = 0
_FLIP = Matrix.Translation((0.0, 1.0, 0.0)) @ Matrix.Diagonal((1.0, -1.0, 1.0, 1.0))


def _to_uv_param(matrix):
    from mitsuba import ScalarTransform4f
    return ScalarTransform4f([list(row) for row in matrix])


def _mapping_matrix(export_ctx, ref):
    node = ref.node
    location = vector_from_socket(export_ctx, ref, node.inputs['Location'])
    rotation = vector_from_socket(export_ctx, ref, node.inputs['Rotation'])
    scale = vector_from_socket(export_ctx, ref, node.inputs['Scale'])

    if abs(rotation[0]) > 1e-6 or abs(rotation[1]) > 1e-6:
        raise ConversionError(f'mapping node "{node.name}" rotates out of '
                              'the UV plane')
    matrix = Euler(rotation).to_matrix().to_4x4() @ Matrix.Diagonal((*scale, 1.0))

    if node.vector_type == 'POINT':
        matrix = Matrix.Translation(location) @ matrix
    elif node.vector_type == 'TEXTURE':
        matrix = Matrix.Translation(location) @ matrix
        if abs(matrix.determinant()) < 1e-12:
            raise ConversionError(f'mapping node "{node.name}" is not '
                                  'invertible')
        matrix = matrix.inverted()
    elif node.vector_type != 'VECTOR':
        raise ConversionError(f'mapping type {node.vector_type} of node '
                              f'"{node.name}" is not supported')
    return matrix


def _uv_chain_matrix(export_ctx, socket, stack):
    '''The Blender-UV-space transform of the chain feeding a texture Vector
    input. Only UV sources are supported.'''
    node, source, node_stack = trace_source(socket, stack)
    if node is None:
        if source != socket or socket.node.type == 'MAPPING':
            raise ConversionError('The coordinate chain has a constant vector input.')
        return Matrix.Identity(4)
    if getattr(node, 'from_instancer', False):
        raise ConversionError(f'Node "{node.name}" reads coordinates from its instancer.')
    if node.type == 'TEX_COORD':
        if source.name != 'UV':
            raise ConversionError(
                f'texture coordinate output "{source.name}" is not '
                'supported; only UV coordinates map to Mitsuba')
        return Matrix.Identity(4)
    if node.type == 'UVMAP':
        if node.uv_map or getattr(node, 'from_instancer', False):
            # _image_coordinates will retain the original coordinate Field.
            raise ConversionError(f'UV map node "{node.name}" needs a separate coordinate source')
        return Matrix.Identity(4)
    if node.type == 'MAPPING':
        if any(s.is_linked and s.enabled for s in node.inputs if s.name != 'Vector'):
            raise ConversionError(f'Mapping "{node.name}" uses a computed transform.')
        if node.vector_type in ('TEXTURE', 'POINT', 'VECTOR'):
            return _mapping_matrix(export_ctx,
                                    NodeRef(node, node_stack)) @ _uv_chain_matrix(export_ctx, node.inputs['Vector'],
                                    node_stack)
        # TODO: allow other vector type
        raise ConversionError(f'node "{node.name}" of type MAPPING of vector '
                                f'type "{node.vector_type}" is not supported.'
                                f' Only texture is.')

    raise ConversionError(f'node "{node.name}" of type {node.type} feeding '
                          'a texture Vector input is not supported')


def _image_coordinates(export_ctx, ref, params):
    """Fold affine UV chains and keep nonlinear coordinates as Fields."""
    from . import fields
    node = ref.node
    if node.projection != 'FLAT':
        if (node.projection in ('BOX', 'SPHERE', 'TUBE') and
                fields.available('blender_projection')):
            socket = node.inputs['Vector']
            source, terminal, _ = trace_source(socket, ref.stack)
            # Blender uses the active UV layer for an unlinked Image
            # Texture input. The unconnected group input case is different.
            vector = ({'type': 'blender_uv'} if source is None and terminal == socket
                      else fields.vector(export_ctx, socket, ref.stack))
            projected = {'type': 'blender_projection', 'projection': node.projection,
                         'image': params, 'vector': vector}
            if node.projection == 'BOX':
                from . import coordinates
                projected.update(normal_attribute=coordinates.box_normal(),
                                 blend=node.projection_blend)
            return projected
        export_ctx.scene_loss('image_projection', f'Image "{node.name}" uses '
                              f'{node.projection} projection. Falling back to UV coordinates.')
    try:
        matrix = _uv_chain_matrix(export_ctx, node.inputs['Vector'], ref.stack)
    except ConversionError as e:
        if fields.available('uv_wrapper'):
            # The wrapper flips V once after evaluating the Blender graph.
            return {'type': 'uv_wrapper', 'input': params,
                    'uv': fields.vector(export_ctx, node.inputs['Vector'], ref.stack)}
        export_ctx.scene_loss('image_mapping',
            f'{e}; ignoring the texture mapping of node '
            f'"{node.name}"')
        matrix = Matrix.Identity(4)
    return {**params, 'to_uv': _to_uv_param(_FLIP @ matrix)}


##########################
##  Texture converters  ##
##########################

_MATH_EXPRESSIONS = {
    # Two-input arithmetic
    'ADD':            'in[0] + in[1]',
    'SUBTRACT':       'in[0] - in[1]',
    'MULTIPLY':       'in[0] * in[1]',
    'DIVIDE':         'in[1] != 0 ? in[0] / in[1] : 0.0',
    # util/math_base.h::safe_powf handles negative integral powers on
    # GPUs by restoring the sign after evaluating a positive base.
    'POWER':          'tmp[0] = pow(abs(in[0]), in[1]); '
                      'in[1] == 0 ? 1 : in[0] == 0 ? 0 : in[0] > 0 ? tmp[0] : '
                      'trunc(in[1]) != in[1] ? 0 : fmod(in[1], 2) == 0 ? tmp[0] : -tmp[0]',
    'LOGARITHM':      'in[0] > 0 && in[1] > 0 && in[1] != 1 ? log(in[0]) / log(in[1]) : 0.0',
    'MODULO':         'in[1] != 0 ? fmod(in[0], in[1]) : 0.0',
    'FLOORED_MODULO': 'in[1] != 0 ? in[0] - floor(in[0] / in[1]) * in[1] : 0.0',
    'MINIMUM':        'min(in[0], in[1])',
    'MAXIMUM':        'max(in[0], in[1])',
    'LESS_THAN':      'in[0] < in[1] ? 1.0 : 0.0',
    'GREATER_THAN':   'in[0] > in[1] ? 1.0 : 0.0',
    'COMPARE':        'in[0] == in[1] || abs(in[0] - in[1]) <= max(in[2], 1.1920928955078125e-7) ? 1 : 0',
    'ARCTAN2':        'atan2(in[0], in[1])',
    'SNAP':           'in[1] != 0 ? floor(in[0] / in[1]) * in[1] : 0',

    # One-input
    'SQRT':           'sqrt(max(in[0], 0))',
    'INVERSE_SQRT':   'in[0] > 0 ? rsqrt(in[0]) : 0.0',
    'ABSOLUTE':       'abs(in[0])',
    'NEGATE':         '-in[0]',
    'SIGN':           'in[0] > 0 ? 1.0 : (in[0] < 0 ? -1.0 : 0.0)',
    'ROUND':          'floor(in[0] + 0.5)',
    'FLOOR':          'floor(in[0])',
    'CEIL':           'ceil(in[0])',
    'TRUNC':          'trunc(in[0])',
    'FRACT':          'in[0] - floor(in[0])',
    'SINE':           'sin(in[0])',
    'COSINE':         'cos(in[0])',
    'TANGENT':        'tan(in[0])',
    'ARCSINE':        'asin(clip(in[0], -1, 1))',
    'ARCCOSINE':      'acos(clip(in[0], -1, 1))',
    'ARCTANGENT':     'atan(in[0])',
    'EXPONENT':       'exp(in[0])',
    'RADIANS':        'in[0] * pi / 180.0',
    'DEGREES':        'in[0] * 180.0 / pi',
    'SINH':           'sinh(in[0])',
    'COSH':           'cosh(in[0])',
    'TANH':           'tanh(in[0])',

    # Three-input
    'MULTIPLY_ADD':   'fma(in[0], in[1], in[2])',

    # Cycles util/math_base.h::pingpongf, wrapf, smoothminf.
    'PINGPONG':       'tmp[0] = in[1] != 0 ? (in[0] - in[1]) / (2 * in[1]) : 0; '
                      'abs((tmp[0] - floor(tmp[0])) * 2 * in[1] - in[1])',
    'WRAP':           'tmp[0] = in[1] - in[2]; tmp[0] != 0 ? in[0] - tmp[0] * floor((in[0] - in[2]) / tmp[0]) : in[2]',
    'SMOOTH_MIN':     'tmp[0] = in[2] > 0 ? max(in[2] - abs(in[0] - in[1]), 0) / in[2] : 0; '
                      'min(in[0], in[1]) - tmp[0] * tmp[0] * tmp[0] * in[2] / 6',
    'SMOOTH_MAX':     'tmp[0] = in[2] > 0 ? max(in[2] - abs(in[0] - in[1]), 0) / in[2] : 0; '
                      'max(in[0], in[1]) + tmp[0] * tmp[0] * tmp[0] * in[2] / 6',
}


def _literal(value):
    '''A constant as an expression literal: a parenthesized float, or
    ``rgb(..)`` for a 3-vector. A gray 3-vector becomes a float, since
    ``rgb()`` would force trichromatic evaluation of the expression.'''
    if isinstance(value, (int, float)):
        return f'({float(value)!r})'
    r, g, b = (float(v) for v in tuple(value)[:3])
    if r == g == b:
        return f'({r!r})'
    return f'rgb({r!r}, {g!r}, {b!r})'


def _math(expr, *inputs):
    '''A ``math`` texture dict evaluating ``expr`` over ``inputs``, which are
    floats, 3-tuples, or texture dicts as eval_float/eval_color/eval_vector
    return them. Constants are inlined as literals, so ``in[i]`` in ``expr``
    refers to the i-th input rather than to the i-th texture.'''
    params = {'type': 'math'}
    tex_index = 0
    for i, value in enumerate(inputs):
        if isinstance(value, dict) and value.get('type') == 'rgb':
            literal = _literal(value['value'])
        elif isinstance(value, dict) and value.get('type') == 'srgb' \
                and 'color' in value:
            literal = _literal(value['color'])
        elif isinstance(value, dict):
            literal = f'in[{tex_index}]'
            params[f'in{tex_index}'] = value
            tex_index += 1
        else:
            literal = _literal(value)
        expr = expr.replace(f'in[{i}]', literal)
    params['expr'] = expr
    return params


def _switch_float_operand(export_ctx, ref, name):
    result = resolve(export_ctx, ref.node.inputs[name], stack=ref.stack, required_type='VALUE')
    if isinstance(result, Constant):
        return _constant_float(result)
    if isinstance(result, Texture):
        return result.params
    raise ConversionError(result.reason)


@texture_converter('GeometryNodeSwitch', 'GeometryNodeIndexSwitch')
def convert_linked_float_switch(export_ctx, ref, out_socket):
    '''Lower Float switches with a linked scalar selector to a math field.'''
    if out_socket.type != 'VALUE':
        raise ConversionError('A linked Shader Switch must feed a Shader input.')
    from . import fields
    fields._require('math')
    node = ref.node

    def value(name):
        return _switch_float_operand(export_ctx, ref, name)

    if node.bl_idname == 'GeometryNodeIndexSwitch':
        count = len(node.index_switch_items)
        if count == 0:
            return _math('0')
        index = value('Index')
        if isinstance(index, float):
            if not -1.0 < index < count:
                raise ConversionError(f'shader switch "{node.name}" index {index:g} is out of range')
            return _math('in[0]', value(int(index) + 1))
        # The math field stores constants in an 8-bit pool. Every branch
        # can add one literal besides its clamped mix's integer offset.
        if count > 128:
            raise ConversionError(f'shader switch "{node.name}" exceeds the math field branch limit')
        inputs = [index, *(value(i + 1) for i in range(count))]
        # Cycles truncates first. It then folds the branches between two
        # zero-valued endpoints, clamping each interpolation factor.
        expr = '0'
        for i in range(count + 1):
            factor = f'clip(tmp[0] + ({1 - i}), 0, 1)'
            branch = f'in[{i + 1}]' if i < count else '0'
            expr = f'((1 - {factor}) * {expr} + {factor} * {branch})'
        # Select on the scalar's replicated RGB value. A field's eval_1
        # can reduce replicated color through luminance and move a tie.
        return _math(f'tmp[0] = trunc(in[0].r); {expr}', *inputs)

    condition = value('Switch')
    if isinstance(condition, float):
        return _math('in[0]', value('True' if condition > 0.0 else 'False'))
    return _math('in[0] > 0 ? in[1] : in[2]', condition, value('True'), value('False'))


@texture_converter('TEX_IMAGE')
def convert_image_texture(export_ctx, ref, out_socket):
    '''Convert an image texture node. An image that cannot be loaded is
    replaced by the constant Cycles samples in its place, so that a single
    missing file does not take the whole material down.'''
    try:
        return _convert_image_texture(export_ctx, ref, out_socket)
    except ImageDataError as e:
        export_ctx.scene_loss('image_missing',
            f'Image texture node "{ref.node.name}": {e}. Using the '
            'constant Cycles samples for a missing image.')
        if out_socket.name == 'Alpha':
            return export_ctx.spectrum(_MISSING_ALPHA)
        return export_ctx.spectrum(_MISSING_IMAGE)


def uses_straight_srgb(node):
    image = node.image
    return (image is not None
            and image.source == 'FILE' and image.file_format == 'PNG'
            and image.alpha_mode == 'STRAIGHT' and image_colorspace(image) == 'sRGB'
            and not image.is_float and image.depth == 32 and image.channels == 4)


def _image_sampler(ref):
    """Image parameters Cycles uses when merging identical image nodes."""
    node = ref.node
    mapping = node.texture_mapping
    source, socket, stack = trace_source(node.inputs['Vector'], ref.stack)
    if source is None:
        if socket == node.inputs['Vector']:
            coordinate = ('default',)
        elif socket.type in {'VALUE', 'INT', 'BOOLEAN'}:
            coordinate = ('constant', socket.type, socket.default_value)
        elif socket.type in {'VECTOR', 'RGBA'}:
            coordinate = ('constant', socket.type, tuple(socket.default_value))
        else:
            coordinate = (socket, stack)
    elif source.type == 'TEX_COORD' and socket.name == 'UV':
        # Even distinct Texture Coordinate nodes compile to the same UV input.
        coordinate = ('uv', source.from_instancer)
    else:
        coordinate = (source, socket, stack)
    return (node.image.original, node.interpolation, node.extension,
            node.projection, node.projection_blend,
            tuple(mapping.translation), tuple(mapping.rotation), tuple(mapping.scale),
            tuple(mapping.min), tuple(mapping.max), mapping.use_min, mapping.use_max,
            mapping.vector_type, mapping.mapping_x, mapping.mapping_y, mapping.mapping_z,
            mapping.mapping, coordinate)


def _aov_inputs(tree, stack, active):
    for node in tree.nodes:
        if node.mute:
            continue
        if node.type == 'OUTPUT_AOV' and node.aov_name in active:
            yield node.inputs[active[node.aov_name]], stack
        elif node.type == 'GROUP' and node.node_tree is not None:
            # Cycles inlines AOVs even when the group's outputs are unused.
            yield from _aov_inputs(node.node_tree, stack + (node,), active)


def _live_inputs(node, stack):
    if node.type == 'MATH' and node.operation == 'MULTIPLY':
        # The SVM graph folds x * 0 before compiling the Image Texture.
        for slot in node.inputs[:2]:
            source, terminal, _ = trace_source(slot, stack)
            if source is None and terminal.type == 'VALUE' and terminal.default_value == 0.:
                return ()
    return ((slot, stack) for slot in node.inputs if slot.enabled)


def _uses_image_alpha(ctx, ref):
    """Find live Alpha links before the renderer unassociates its Color."""
    tree = (ref.stack[0] if ref.stack else ref.node).id_data
    root = tree.get_output_node('CYCLES')
    layer = getattr(getattr(ctx, 'deg', None), 'view_layer', None)
    aovs = {a.name: ('Value' if a.type == 'VALUE' else 'Color')
            for a in getattr(layer, 'aovs', ()) if a.is_valid}
    pending = list(_aov_inputs(tree, (), aovs)) if aovs else []
    if root is not None:
        pending.extend(_live_inputs(root, ()))
    seen = set()
    while pending:
        slot, stack = pending.pop()
        if not slot.is_linked:
            continue
        node, socket, stack = trace_source(slot, stack)
        if node is None:
            continue
        owner = NodeRef(node, stack)
        if (node.type == 'TEX_IMAGE' and socket.name == 'Alpha'
                and node.image and node.image.original == ref.node.image.original
                and (owner == ref or _image_sampler(owner) == _image_sampler(ref))):
            return True
        if owner not in seen:
            seen.add(owner)
            pending.extend(_live_inputs(node, stack))
    return False


def _convert_image_texture(export_ctx, ref, out_socket):
    from . import fields
    node = ref.node
    image = node.image
    if image is None:
        raise ImageDataError(f'image texture node "{node.name}" has no image')

    params: dict[str, object] = {'type': 'bitmap'}

    if image.source in ('TILED', 'MOVIE', 'SEQUENCE'):
        export_ctx.scene_loss('image_source', f'Image "{image.name}" uses '
                              f'{image.source}, which needs per-tile or per-frame export.')
    if fields.available('blender_image'):
        # Cycles interpolates premultiplied sRGB bytes, then divides by
        # the filtered alpha when both image outputs drive the shader.
        mode = {}
        if out_socket.name == 'Color' and uses_straight_srgb(node):
            mode['unassociate_srgb' if _uses_image_alpha(export_ctx, ref) else 'associate_srgb'] = True
        if (mode or node.interpolation == 'Cubic' or node.extension == 'CLIP'
                or out_socket.name == 'Alpha'):
            if node.interpolation not in ('Closest', 'Linear', 'Cubic'):
                raise ConversionError(f'Unknown interpolation {node.interpolation!r}.')
            filename, raw = export_image(export_ctx, image)
            colorspace = image_colorspace(image)
            if colorspace not in _DATA_COLORSPACES and colorspace != 'sRGB':
                export_ctx.scene_loss('image_colorspace', f'Unsupported color space {colorspace!r}.')
            return _image_coordinates(export_ctx, ref, {
                'type': 'blender_image',
                'filename': filename,
                'raw': raw or colorspace in _DATA_COLORSPACES,
                'output': out_socket.name,
                **mode,
                'extension': node.extension,
                'interpolation': node.interpolation,
            })
    if out_socket.name == 'Alpha' and export_ctx.blender_result:
        params['filename'], params['raw'] = _snapshot(export_ctx, image, alpha=True)
    elif out_socket.name == 'Alpha':
        if image.channels < 4:
            raise ImageDataError(f'image "{image.name}" has no alpha channel')

        import numpy as np
        if not image.has_data:
            _lazy_load(image)
        if not image.has_data:
            raise ImageDataError(f'image "{image.name}" has no data')
        pixels = np.empty(len(image.pixels), dtype=np.float32)
        image.pixels.foreach_get(pixels)
        alpha = pixels.reshape(-1, image.channels)[:, 3]

        alpha_img = bpy.data.images.new(
            f'{image.name}_alpha', image.size[0], image.size[1],
            alpha=False, float_buffer=image.is_float)
        try:
            # Changing the color space frees the pixel buffer of a generated
            # image, so it has to be set before the values are written.
            set_image_data(alpha_img)
            rgba = np.zeros((len(alpha), 4), dtype=np.float32)
            rgba[:, :3] = alpha[:, np.newaxis]
            rgba[:, 3] = 1.0
            alpha_img.pixels.foreach_set(rgba.ravel())
            params['filename'], _ = export_image(export_ctx, alpha_img)
        finally:
            bpy.data.images.remove(alpha_img)
        params['raw'] = True

    else:
        colorspace = image_colorspace(image)
        params['filename'], raw = export_image(export_ctx, image)

        if raw or colorspace in _DATA_COLORSPACES:
            params['raw'] = True
        elif colorspace != 'sRGB':
            export_ctx.scene_loss('image_colorspace',
                f'Color space "{colorspace}" of image "{image.name}" '
                'is not supported; Mitsuba will interpret the file '
                'as sRGB.')

    if node.interpolation == 'Closest':
        params['filter_type'] = 'nearest'
    elif node.interpolation != 'Linear':
        export_ctx.scene_loss('image_interpolation',
            f'Interpolation {node.interpolation} of node '
            f'"{node.name}" is approximated by bilinear '
            'filtering.')

    if node.extension in ('EXTEND', 'CLIP'):
        params['wrap_mode'] = 'clamp'
        if node.extension == 'CLIP':
            export_ctx.scene_loss('image_extension',
                f'Extension mode CLIP of node "{node.name}" '
                'is approximated by clamping.')

    elif node.extension == 'MIRROR':
        params['wrap_mode'] = 'mirror'

    return _image_coordinates(export_ctx, ref, params)


@texture_converter('TEX_CHECKER')
def convert_checker_texture(export_ctx, ref, out_socket):
    if export_ctx.use_cycles_surface:
        from .spatial import checker
        return checker(export_ctx, ref, out_socket)

    node = ref.node
    factor = out_socket.identifier == 'Fac'
    params = {
        'type': 'checkerboard',
        # Once the UV flip is folded into to_uv below, Blender's Color1
        # cells land exactly on Mitsuba's color1 cells
        'color1': 1.0 if factor else eval_color(export_ctx, node.inputs['Color1'],
                                                stack=ref.stack),
        'color0': 0.0 if factor else eval_color(export_ctx, node.inputs['Color2'],
                                                stack=ref.stack),
    }

    scale_input = resolve(export_ctx, node.inputs['Scale'], stack=ref.stack)
    if isinstance(scale_input, Constant):
        scale = float(scale_input.value)
    else:
        scale = node.inputs['Scale'].default_value
        export_ctx.scene_loss('checker_scale',
            f'The scale of checker texture node "{node.name}" '
            'must be a constant; using the socket value.')

    if not node.inputs['Vector'].is_linked:
        export_ctx.scene_loss('checker_coordinates',
            f'Checker texture node "{node.name}" uses generated '
            'coordinates, which are approximated by UV '
            'coordinates.')
    try:
        matrix = _uv_chain_matrix(export_ctx, node.inputs['Vector'], ref.stack)
    except ConversionError as e:
        from . import fields
        if fields.available('uv_wrapper'):
            # Undo the image wrapper's V flip for this procedural.
            scale_xy = Matrix.Diagonal((scale / 2.0, scale / 2.0, 1.0, 1.0))
            params['to_uv'] = _to_uv_param(scale_xy @ _FLIP)
            return {'type': 'uv_wrapper', 'input': params,
                    'uv': fields.vector(export_ctx, node.inputs['Vector'], ref.stack)}
        export_ctx.scene_loss('image_mapping',
            f'{e}; ignoring the texture mapping of node '
            f'"{node.name}"')
        matrix = Matrix.Identity(4)

    # A Mitsuba checkerboard has 2x2 cells per to_uv period, a Blender one
    # has scale x scale cells per UV unit
    checker = Matrix.Diagonal((scale / 2.0, scale / 2.0, 1.0, 1.0)) @ matrix
    params['to_uv'] = _to_uv_param(checker)
    return params


@texture_converter('ATTRIBUTE')
def convert_named_geometry_color(export_ctx, ref, out_socket):
    from .coordinates import named_color_attribute

    node = ref.node
    if node.attribute_type != 'GEOMETRY' or out_socket.name != 'Color':
        raise ConversionError(
            f'Attribute node "{node.name}" requires a Geometry color output.')
    return {'type': 'mesh_attribute',
            'name': named_color_attribute(export_ctx, node.attribute_name)}


@texture_converter('VERTEX_COLOR')
def convert_vertex_color(export_ctx, ref, out_socket):
    node = ref.node
    if out_socket.name == 'Alpha':
        raise ConversionError(f'the Alpha output of color attribute node '
                              f'"{node.name}" is not supported')
    if not node.layer_name:
        raise ConversionError(f'color attribute node "{node.name}" does not '
                              'name a color attribute')
    return {
        'type': 'mesh_attribute',
        # The mesh exporter sanitizes attribute names the same way, so the
        # reference matches the exported attribute
        'name': f'vertex_{sanitize_attribute_name(node.layer_name)}',
    }


# Cycles bakes color ramps and curves into tables of this many entries
# (RAMP_TABLE_SIZE), sampled at i / (N - 1), and interpolates them linearly
RAMP_TABLE_SIZE = 256


def _lut(export_ctx, table, input, kind, **params):
    '''A ``lut`` texture dict over ``table`` of shape (N,) or (N, 3). The
    table is written into the luts subfolder of the export directory as a
    float32 EXR named by its content, so that identical tables share a
    file. An RGB table with identical channels is written as a scalar one,
    which is cheaper to look up.'''
    import hashlib
    import mitsuba as mi
    import numpy as np

    table = np.ascontiguousarray(table, dtype=np.float32)
    if table.ndim == 2 and np.allclose(table[:, :1], table, atol=1e-6):
        table = np.ascontiguousarray(table[:, 0])

    name = f'{kind}_{hashlib.sha1(table.tobytes()).hexdigest()[:12]}.exr'
    folder = os.path.join(export_ctx.directory, export_ctx.LUTS_FOLDER)
    path = os.path.join(folder, name)
    if not os.path.isfile(path):
        os.makedirs(folder, exist_ok=True)
        mi.Bitmap(table[None]).write(path)

    return {'type': 'lut', 'input': input,
            'filename': export_ctx.LUTS_FOLDER + '/' + name, **params}


@texture_converter('VALTORGB')
def convert_color_ramp(export_ctx, ref: NodeRef, out_socket):
    if export_ctx.use_cycles_surface:
        from .curves import convert_ramp
        return convert_ramp(export_ctx, ref, out_socket)
    import numpy as np
    node = ref.node
    ramp = node.color_ramp
    n = RAMP_TABLE_SIZE
    alpha = out_socket.name == 'Alpha'
    fac = eval_float(export_ctx, node.inputs['Fac'], stack=ref.stack)

    stops = sorted((e.position, tuple(e.color)) for e in ramp.elements)
    colors = [c[3] if alpha else c[:3] for _, c in stops]

    # Ramps with one or two stops are cheap arithmetic, which is exact and
    # avoids a table file
    if len(stops) == 1:
        value = colors[0]
        if not alpha and any(c < 0.0 or c > 1.0 for c in value):
            return {'type': 'srgb', 'color': list(value), 'unbounded': True}
        return export_ctx.spectrum(value)
    if len(stops) == 2 and stops[0][0] < stops[1][0] and \
            (alpha or ramp.color_mode == 'RGB'):
        p0, p1 = stops[0][0], stops[1][0]
        if ramp.interpolation == 'LINEAR':
            return _math(f'lerp(in[1], in[2], clip((in[0] - {p0!r}) * '
                         f'{1.0 / (p1 - p0)!r}, 0, 1))', fac, *colors)
        if ramp.interpolation == 'CONSTANT':
            return _math(f'in[0] < {p1!r} ? in[1] : in[2]', fac, *colors)

    # ramp.evaluate() implements every interpolation and color mode
    table = np.array([ramp.evaluate(i / (n - 1)) for i in range(n)],
                     dtype=np.float32)
    params = {}
    if ramp.interpolation == 'CONSTANT':
        params['filter_type'] = 'nearest'
    return _lut(export_ctx, table[:, 3] if alpha else table[:, :3], fac,
                'ramp', **params)

@texture_converter('MATH')
def convert_math(export_ctx, ref, out_socket):
    node = ref.node
    op = node.operation
    expr = _MATH_EXPRESSIONS.get(op)
    if expr is None:
        raise ConversionError(
            f'Math operation {op} of node "{node.name}" is not supported')

    input_sockets = [s for s in node.inputs if s.enabled]

    # Math sockets take scalars before applying the operation. When the
    # result feeds a color socket, the math field runs in RGB mode, so a
    # scalar field query on the final result would be too late.
    inputs = []
    for socket in input_sockets:
        result = resolve(export_ctx, socket, stack=ref.stack)
        if isinstance(result, Constant):
            inputs.append(_constant_float(result))
        elif isinstance(result, Texture):
            if result.source_type == 'VECTOR':
                inputs.append(_math('mean(in[0])', result.params))
            elif result.source_type == 'RGBA':
                inputs.append(_math('luminance(in[0])', result.params))
            else:
                inputs.append(result.params)
        else:
            raise ConversionError(result.reason)
    if node.use_clamp:
        # Temporaries are statements and cannot occur inside clip().
        assignments, separator, value = expr.rpartition(';')
        expr = f'{assignments}{separator}clip({value}, 0, 1)'
    return _math(expr, *inputs)


@texture_converter('HUE_SAT')
def convert_hue_saturation_value(export_ctx: ExportContext, ref: NodeRef, out_socket):
    node = ref.node
    # As in Cycles: shift the hue, scale the saturation (clamped) and the
    # value, clamp the result to be non-negative and blend it in by Fac
    return _math('tmp[0] = rgb_to_hsv(in[0]); '
                 'tmp[1] = hsv_to_rgb(rgb(tmp[0].r + in[1] + 0.5, '
                 'clip(tmp[0].g * in[2], 0, 1), tmp[0].b * in[3])); '
                 'lerp(in[0], max(tmp[1], 0), in[4])',
                 eval_color(export_ctx, node.inputs['Color'], stack=ref.stack),
                 eval_float(export_ctx, node.inputs['Hue'], stack=ref.stack),
                 eval_float(export_ctx, node.inputs['Saturation'], stack=ref.stack),
                 eval_float(export_ctx, node.inputs['Value'], stack=ref.stack),
                 eval_float(export_ctx, node.inputs['Fac'], stack=ref.stack))


@texture_converter('CURVE_RGB')
def convert_rgb_curve(export_ctx: ExportContext, ref : NodeRef, out_socket):
    if export_ctx.use_cycles_surface:
        from .curves import convert_curve
        return convert_curve(export_ctx, ref, out_socket)
    import numpy as np
    node = ref.node
    mapping = node.mapping
    mapping.update()
    curves = mapping.curves # R, G, B and the combined curve
    n = RAMP_TABLE_SIZE

    # Generic LUTs clamp outside the curve union. Paired Fields above also
    # handle the endpoint extrapolation selected by Blender.
    xs = [point.location[0] for curve in curves for point in curve.points]
    min_x, max_x = min(xs), max(xs)
    xs = np.linspace(min_x, max_x, n)
    table = np.empty((n, 3), dtype=np.float32)
    for i, x in enumerate(xs):
        t = mapping.evaluate(curves[3], float(x))
        table[i] = [mapping.evaluate(curves[k], t) for k in range(3)]

    color = eval_color(export_ctx, node.inputs['Color'], stack=ref.stack)
    if np.allclose(table, xs[:, None], atol=1e-6):
        # Untouched curves only clamp the input to their range
        lut = _math(f'clip(in[0], {min_x!r}, {max_x!r})', color)
    else:
        params = {'curve': True}
        if min_x != 0.0:
            params['input_min'] = min_x
        if max_x != 1.0:
            params['input_max'] = max_x
        lut = _lut(export_ctx, table, color, 'curves', **params)

    fac = eval_float(export_ctx, node.inputs['Fac'], stack=ref.stack)
    if fac == 1.0:
        return lut

    params = {'type': 'math', 'in0': color, 'in1': lut}
    if isinstance(fac, dict):
        params['expr'] = 'lerp(in[0], in[1], in[2])'
        params['in2'] = fac
    else:
        params['expr'] = f'lerp(in[0], in[1], {float(fac)})'
    return params


def _socket(sockets, identifier):
    return next(s for s in sockets if s.identifier == identifier)

# Cycles kernel/svm/color_util.h over the inputs a, b and
# the factor t, held in tmp[0]
_MIX_EXPRESSIONS = {
    'MIX':        'lerp(in[0], in[1], tmp[0])',
    'ADD':        'in[0] + tmp[0] * in[1]',
    'MULTIPLY':   'in[0] * (1 - tmp[0] + tmp[0] * in[1])',
    'SUBTRACT':   'in[0] - tmp[0] * in[1]',
    'SCREEN':     '1 - (1 - tmp[0] + tmp[0] * (1 - in[1])) * (1 - in[0])',
    'DIVIDE':     'in[1] != 0 ? (1 - tmp[0]) * in[0] + tmp[0] * in[0] / in[1] : in[0]',
    'DIFFERENCE': '(1 - tmp[0]) * in[0] + tmp[0] * abs(in[0] - in[1])',
    'DARKEN':     'lerp(in[0], min(in[0], in[1]), tmp[0])',
    'LIGHTEN':    'lerp(in[0], max(in[0], in[1]), tmp[0])',
    'EXCLUSION':  'max(lerp(in[0], in[0] + in[1] - 2 * in[0] * in[1], tmp[0]), 0)',
    'DODGE':      'tmp[1] = 1 - tmp[0] * in[1]; '
                  'in[0] == 0 ? 0 : tmp[1] <= 0 ? 1 : min(in[0] / tmp[1], 1)',
    'BURN':       'tmp[1] = 1 - tmp[0] + tmp[0] * in[1]; '
                  'tmp[1] <= 0 ? 0 : clip(1 - (1 - in[0]) / tmp[1], 0, 1)',
    'LINEAR_LIGHT': 'in[0] + tmp[0] * (2 * in[1] - 1)',
    'SOFT_LIGHT': 'tmp[1] = 1 - (1 - in[1]) * (1 - in[0]); '
                  'lerp(in[0], (1 - in[0]) * in[1] * in[0] + in[0] * tmp[1], tmp[0])',
    'HUE':        'tmp[1] = rgb_to_hsv(in[0]); tmp[2] = rgb_to_hsv(in[1]); '
                  'tmp[3] = hsv_to_rgb(rgb(tmp[2].r, tmp[1].g, tmp[1].b)); '
                  'tmp[2].g == 0 ? in[0] : lerp(in[0], tmp[3], tmp[0])',
    'SATURATION': 'tmp[1] = rgb_to_hsv(in[0]); tmp[2] = rgb_to_hsv(in[1]); '
                  'tmp[3] = lerp(tmp[1].g, tmp[2].g, tmp[0]); '
                  'tmp[1].g == 0 ? in[0] : hsv_to_rgb(rgb(tmp[1].r, tmp[3], tmp[1].b))',
    'VALUE':      'tmp[1] = rgb_to_hsv(in[0]); tmp[2] = rgb_to_hsv(in[1]); '
                  'hsv_to_rgb(rgb(tmp[1].r, tmp[1].g, lerp(tmp[1].b, tmp[2].b, tmp[0])))',
    'COLOR':      'tmp[1] = rgb_to_hsv(in[0]); tmp[2] = rgb_to_hsv(in[1]); '
                  'tmp[3] = hsv_to_rgb(rgb(tmp[2].r, tmp[2].g, tmp[1].b)); '
                  'tmp[2].g == 0 ? in[0] : lerp(in[0], tmp[3], tmp[0])',
    'OVERLAY':    'in[0] < 0.5 ? in[0] * (1 - tmp[0] + 2 * tmp[0] * in[1]) '
                  ': 1 - (1 - tmp[0] + 2 * tmp[0] * (1 - in[1])) * (1 - in[0])',
}


@texture_converter('MIX', 'MIX_RGB')
def convert_mix(export_ctx: ExportContext, ref: NodeRef, out_socket):
    node = ref.node

    def read(name, evaluate):
        return evaluate(export_ctx, _socket(node.inputs, name), stack=ref.stack)

    legacy = node.type == 'MIX_RGB'
    data_type = 'RGBA' if legacy else node.data_type
    if data_type == 'VECTOR' and node.factor_mode == 'NON_UNIFORM':
        factor = read('Factor_Vector', eval_vector)
    else:
        factor = read('Fac' if legacy else 'Factor_Float', eval_float)

    if data_type == 'RGBA':
        a = read('Color1' if legacy else 'A_Color', eval_color)
        b = read('Color2' if legacy else 'B_Color', eval_color)
        expr = _MIX_EXPRESSIONS.get(node.blend_type)
        if expr is None:
            raise ConversionError(f'Unsupported Mix operation {node.blend_type}.')
        clamp = node.use_clamp if legacy else node.clamp_result
        if clamp:
            assignments, separator, value = expr.rpartition(';')
            expr = f'{assignments}{separator}clip({value}, 0, 1)'
    elif data_type in ('FLOAT', 'VECTOR'):
        kind, evaluate = ('Float', eval_float) if data_type == 'FLOAT' else ('Vector', eval_vector)
        a = read(f'A_{kind}', evaluate)
        b = read(f'B_{kind}', evaluate)
        expr = _MIX_EXPRESSIONS['MIX']
    else:
        raise ConversionError(f'Mix node "{node.name}": data type {data_type} is not supported')

    # Cycles always clamps the legacy factor. The modern node offers a
    # separate toggle and limits result clamping to color outputs.
    t = 'clip(in[2], 0, 1)' if legacy or node.clamp_factor else 'in[2]'
    return _math(f'tmp[0] = {t}; {expr}', a, b, factor)


@texture_converter('INVERT')
def convert_invert(export_ctx: ExportContext, ref : NodeRef, out_socket):
    fac = eval_float(export_ctx, ref.node.inputs['Fac'], stack=ref.stack)
    color = eval_color(export_ctx, ref.node.inputs['Color'], stack=ref.stack)
    return _math('lerp(in[0], (1.0) - in[0], in[1])', color, fac)


@texture_converter('BRIGHTCONTRAST')
def convert_brightness_contrast(export_ctx: ExportContext, ref : NodeRef, out_socket):
    # node_shader_brightness.cc: gain 1 + contrast, offset bright - contrast/2,
    # clamped to zero from below
    return _math('max((1 + in[2]) * in[0] + in[1] - 0.5 * in[2], 0)',
                 eval_color(export_ctx, ref.node.inputs['Color'], stack=ref.stack),
                 eval_float(export_ctx, ref.node.inputs['Bright'], stack=ref.stack),
                 eval_float(export_ctx, ref.node.inputs['Contrast'], stack=ref.stack))


@texture_converter('RGBTOBW')
def convert_rgb_to_bw(export_ctx: ExportContext, ref: NodeRef, out_socket):
    color = eval_color(export_ctx, ref.node.inputs['Color'], stack=ref.stack)
    return _math('luminance(in[0])', color)


@texture_converter('GAMMA')
def convert_gamma(export_ctx: ExportContext, ref: NodeRef, out_socket):
    color = eval_color(export_ctx, ref.node.inputs['Color'], stack=ref.stack)
    gamma = eval_float(export_ctx, ref.node.inputs['Gamma'], stack=ref.stack)
    return _math('in[1] == 0 ? 1 : in[0] > 0 ? pow(max(in[0], 0), in[1]) : in[0]',
                 color, gamma)

@texture_converter('CLAMP')
def convert_clamp(export_ctx: ExportContext, ref: NodeRef, out_socket):
    node, stack = ref.node, ref.stack
    value = eval_float(export_ctx, node.inputs['Value'], stack=stack)
    lo = eval_float(export_ctx, node.inputs['Min'], stack=stack)
    hi = eval_float(export_ctx, node.inputs['Max'], stack=stack)

    if node.clamp_type == 'RANGE':
        lo, hi = (_math('min(in[0], in[1])', lo, hi),
                  _math('max(in[0], in[1])', lo, hi))

    return _math('clip(in[0], in[1], in[2])', value, lo, hi)


# Interpolation of the Map Range node (node_shader_map_range.cc): statements
# turning the linear factor tmp[0] into tmp[2], with the step count in in[5].
# The smoothstep variants clamp the factor regardless of the clamp setting.
_MAP_RANGE_INTERPOLATION = {
    'LINEAR':       'tmp[2] = tmp[0]',
    'STEPPED':      'tmp[2] = in[5] > 0 ? floor(tmp[0] * (in[5] + 1)) / in[5] : 0',
    'SMOOTHSTEP':   'tmp[1] = clip(tmp[0], 0, 1); '
                    'tmp[2] = (3 - 2 * tmp[1]) * tmp[1] * tmp[1]',
    'SMOOTHERSTEP': 'tmp[1] = clip(tmp[0], 0, 1); '
                    'tmp[2] = tmp[1] * tmp[1] * tmp[1] * (tmp[1] * (tmp[1] * 6 - 15) + 10)',
}


@texture_converter('MAP_RANGE')
def convert_map_range(export_ctx: ExportContext, ref : NodeRef, out_socket):
    node = ref.node
    interpolation = _MAP_RANGE_INTERPOLATION.get(node.interpolation_type)
    if interpolation is None:
        raise ConversionError(f'Map Range node "{node.name}": interpolation '
                              f'{node.interpolation_type} is not supported')

    scalar = node.data_type == 'FLOAT'
    if scalar:
        ev = eval_float
        names = ('Value', 'From Min', 'From Max', 'To Min', 'To Max', 'Steps')
    else:
        # Both socket banks share display labels, even when only one bank
        # is active. Resolve identifiers, including vector-valued steps.
        ev = eval_vector
        names = ('Vector', 'From_Min_FLOAT3', 'From_Max_FLOAT3',
                 'To_Min_FLOAT3', 'To_Max_FLOAT3', 'Steps_FLOAT3')
    if node.interpolation_type != 'STEPPED':
        names = names[:-1]
    inputs = [ev(export_ctx, _socket(node.inputs, name), stack=ref.stack) for name in names]

    # Cycles treats a zero-width scalar source range as a zero result.
    # Vector Map Range zeroes the factor on each collapsed axis instead.
    mapped = 'in[3] + tmp[2] * (in[4] - in[3])'
    if scalar:
        mapped = f'in[1] == in[2] ? 0 : {mapped}'
    expr = ('tmp[0] = in[2] != in[1] ? (in[0] - in[1]) / (in[2] - in[1]) : 0; '
            f'{interpolation}; tmp[3] = {mapped}; ')
    if node.clamp and (scalar or node.interpolation_type in ('LINEAR', 'STEPPED')):
        expr += 'clip(tmp[3], min(in[3], in[4]), max(in[3], in[4]))'
    else:
        expr += 'tmp[3]'
    return _math(expr, *inputs)


@texture_converter('COMBXYZ')
def convert_combine_xyz(export_ctx: ExportContext, ref: NodeRef, out_socket):
    return _math('rgb(in[0], in[1], in[2])',
                 eval_float(export_ctx, ref.node.inputs['X'], stack=ref.stack),
                 eval_float(export_ctx, ref.node.inputs['Y'], stack=ref.stack),
                 eval_float(export_ctx, ref.node.inputs['Z'], stack=ref.stack))


@texture_converter('SEPXYZ')
def convert_separate_xyz(export_ctx: ExportContext, ref: NodeRef, out_socket):
    channel = {'X': 'r', 'Y': 'g', 'Z': 'b'}[out_socket.identifier]
    return _math(f'in[0].{channel}',
                 eval_vector(export_ctx, ref.node.inputs['Vector'], stack=ref.stack))

@texture_converter('SEPARATE_COLOR')
def convert_separate_color(export_ctx: ExportContext, ref: NodeRef, out_socket):
    node = ref.node
    channel = {'Red': 'r', 'Green': 'g', 'Blue': 'b'}.get(out_socket.name)
    if channel is None:
        raise ConversionError(
            f'output "{out_socket.name}" of Separate Color node '
            f'"{node.name}" is not supported')
    color = {'RGB': 'in[0]', 'HSV': 'rgb_to_hsv(in[0])',
             'HSL': 'rgb_to_hsl(in[0])'}[node.mode]
    return _math(f'{color}.{channel}',
                 eval_color(export_ctx, node.inputs['Color'], stack=ref.stack))


@texture_converter('COMBINE_COLOR')
def convert_combine_color(export_ctx: ExportContext, ref: NodeRef, out_socket):
    node = ref.node
    expr = {'RGB': 'rgb(in[0], in[1], in[2])',
            'HSV': 'hsv_to_rgb(rgb(in[0], in[1], in[2]))',
            'HSL': 'hsl_to_rgb(rgb(in[0], in[1], in[2]))'}[node.mode]
    return _math(expr,
                 eval_float(export_ctx, node.inputs['Red'], stack=ref.stack),
                 eval_float(export_ctx, node.inputs['Green'], stack=ref.stack),
                 eval_float(export_ctx, node.inputs['Blue'], stack=ref.stack))


# Vector Math operations: the expression and the sockets it reads. Scalar
# results are broadcast to all channels.
_VECT_MATH_EXPRESSIONS = {
    'ADD':           ('in[0] + in[1]', 2),
    'SUBTRACT':      ('in[0] - in[1]', 2),
    'MULTIPLY':      ('in[0] * in[1]', 2),
    'DIVIDE':        ('in[1] != 0 ? in[0] / in[1] : 0', 2),
    'MULTIPLY_ADD':  ('fma(in[0], in[1], in[2])', 3),
    'CROSS_PRODUCT': ('rgb(in[0].g * in[1].b - in[0].b * in[1].g, '
                      'in[0].b * in[1].r - in[0].r * in[1].b, '
                      'in[0].r * in[1].g - in[0].g * in[1].r)', 2),
    'DOT_PRODUCT':   ('tmp[0] = in[0] * in[1]; tmp[0].r + tmp[0].g + tmp[0].b', 2),
    'DISTANCE':      ('tmp[0] = (in[0] - in[1]) * (in[0] - in[1]); '
                      'sqrt(tmp[0].r + tmp[0].g + tmp[0].b)', 2),
    'LENGTH':        ('tmp[0] = in[0] * in[0]; sqrt(tmp[0].r + tmp[0].g + tmp[0].b)', 1),
    'PROJECT':       ('tmp[0] = 3 * mean(in[1] * in[1]); '
                      'tmp[0] == 0 ? 0 : (3 * mean(in[0] * in[1]) / tmp[0]) * in[1]', 2),
    'REFLECT':       ('tmp[0] = 3 * mean(in[1] * in[1]); '
                      'tmp[1] = tmp[0] > 0 ? in[1] / sqrt(tmp[0]) : 0; '
                      'in[0] - 6 * tmp[1] * mean(in[0] * tmp[1])', 2),
    'REFRACT':       ('tmp[0] = 3 * mean(in[1] * in[1]); '
                      'tmp[1] = tmp[0] > 0 ? in[1] / sqrt(tmp[0]) : 0; '
                      'tmp[2] = 3 * mean(in[0] * tmp[1]); '
                      'tmp[3] = 1 - in[2] * in[2] * (1 - tmp[2] * tmp[2]); '
                      'tmp[3] < 0 ? 0 : in[2] * in[0] - '
                      '(in[2] * tmp[2] + sqrt(max(tmp[3], 0))) * tmp[1]', 'refract'),
    'FACEFORWARD':   ('mean(in[1] * in[2]) < 0 ? in[0] : -in[0]', 3),
    'ROUND':         ('floor(in[0] + 0.5)', 1),
    'POWER':         (_MATH_EXPRESSIONS['POWER'], 2),
    'SIGN':          (_MATH_EXPRESSIONS['SIGN'], 1),
    'SNAP':          (_MATH_EXPRESSIONS['SNAP'], 2),
    'WRAP':          (_MATH_EXPRESSIONS['WRAP'], 3),
    'SCALE':         ('in[0] * in[1]', 'scale'),
    'NORMALIZE':     ('tmp[0] = in[0] * in[0]; tmp[1] = sqrt(tmp[0].r + tmp[0].g + tmp[0].b); '
                      'tmp[1] > 0 ? in[0] / tmp[1] : 0', 1),
    'ABSOLUTE':      ('abs(in[0])', 1),
    'MINIMUM':       ('min(in[0], in[1])', 2),
    'MAXIMUM':       ('max(in[0], in[1])', 2),
    'FLOOR':         ('floor(in[0])', 1),
    'CEIL':          ('ceil(in[0])', 1),
    'FRACTION':      ('in[0] - floor(in[0])', 1),
    'MODULO':        ('in[1] != 0 ? fmod(in[0], in[1]) : 0', 2),
    'SINE':          ('sin(in[0])', 1),
    'COSINE':        ('cos(in[0])', 1),
    'TANGENT':       ('tan(in[0])', 1),
}


@texture_converter('VECT_MATH')
def convert_vect_math(export_ctx: ExportContext, ref: NodeRef, out_socket):
    node = ref.node
    entry = _VECT_MATH_EXPRESSIONS.get(node.operation)
    if entry is None:
        raise ConversionError(f'Vector math operation {node.operation} of '
                              f'node "{node.name}" is not supported')
    expr, arity = entry
    count = {'scale': 1, 'refract': 2}.get(arity, arity)
    names = ('Vector', 'Vector_001', 'Vector_002')[:count]
    inputs = [eval_vector(export_ctx, _socket(node.inputs, name), stack=ref.stack)
              for name in names]
    if arity in ('scale', 'refract'):
        inputs.append(eval_float(export_ctx, node.inputs['Scale'], stack=ref.stack))
    return _math(expr, *inputs)


@texture_converter('TEX_NOISE')
def convert_tex_noise(export_ctx: ExportContext, ref: NodeRef, out_socket):
    from . import fields
    if fields.available('noise_texture'):
        return fields.convert_noise(export_ctx, ref, out_socket)
    node, stack = ref.node, ref.stack

    if node.noise_dimensions != '3D':
        export_ctx.scene_loss('noise_dimensions',
            f'Noise node "{node.name}" is {node.noise_dimensions}; '
            'approximating it with 3D noise.')
    if out_socket.identifier != 'Fac':
        raise ConversionError(f'the {out_socket.name} output of noise node '
                              f'"{node.name}" is not supported')
    params = {
        'type': 'tex_noise',
        'scale': eval_float(export_ctx, node.inputs['Scale'], stack=stack),
        'detail': scalar_from_socket(export_ctx, node.inputs['Detail'], stack=stack),
        'roughness': scalar_from_socket(export_ctx, node.inputs['Roughness'], stack=stack),
        'lacunarity': scalar_from_socket(export_ctx, node.inputs['Lacunarity'], stack=stack),
        'normalize': node.normalize,
    }

    vector = node.inputs['Vector']
    if vector.is_linked:
        params['vector'] = eval_vector(export_ctx, vector, stack=stack)
    else:
        export_ctx.scene_loss('noise_coordinates',
            f'Noise "{node.name}" requires Generated coordinates. Using world position.')

    distortion = scalar_from_socket(export_ctx, node.inputs['Distortion'], stack=stack)
    if distortion != 0.0:
        export_ctx.scene_loss('noise_distortion',
            f'Noise node "{node.name}": distortion is not '
            'supported; ignoring it.')

    return params

###########################
##  Normal and bump map  ##
###########################

def _paired_tangent(ctx, color):
    """Express a tangent map in blender_principled's z-mirrored frame."""
    from . import fields
    if fields.available('blender_tangent'):
        return {'type': 'blender_tangent', 'normal': color}
    # Older paired builds can evaluate the same two sign tests through
    # the existing geometry and arithmetic Fields.
    return _math(
        'tmp[0] = in[1] * in[2]; '
        'tmp[1] = tmp[0].r + tmp[0].g + tmp[0].b < 0 ? 1 - in[0] : in[0]; '
        'rgb(tmp[1].r, tmp[1].g, in[3].r > 0 ? 1 - tmp[1].b : tmp[1].b)',
        color, fields.geometry(ctx, 'Incoming'), fields.geometry(ctx, 'True Normal'),
        fields.geometry(ctx, 'Backfacing'))


def _wrap_normalmap(export_ctx, ref, bsdf, *, paired_frame=False):
    import mitsuba as mi

    node = ref.node
    if node.space not in ('TANGENT', 'OBJECT', 'WORLD', 'BLENDER_OBJECT', 'BLENDER_WORLD'):
        raise ConversionError(f'Unsupported normal map space {node.space!r}.')

    named = node.space == 'TANGENT' and bool(node.uv_map)
    if named:
        from . import fields
        if (not fields.available('blender_named_tangent') or
                not export_ctx.blender_triangulation or
                getattr(export_ctx, 'automatic_bump', None) is not None):
            export_ctx.scene_loss('normal_uv_layer',
                f'Normal Map "{node.name}" requests UV layer "{node.uv_map}". '
                'The tangent frame uses the active render UV layer.')
            named = False
    elif (node.space == 'TANGENT' and getattr(export_ctx, 'automatic_bump', None) is None
          and getattr(getattr(export_ctx, 'bindings', None), 'obj', None)
          and export_ctx.bindings.obj.get('Scaled Tangent') is not None):
        # Cycles maps in the local basis before applying the inverse
        # transpose to the result. A normalized world basis loses scale.
        from . import fields
        named = fields.available('blender_named_tangent')
    texture = eval_color(export_ctx, node.inputs['Color'], stack=ref.stack)
    if (node.space == 'TANGENT' and texture['type'] == 'rgb'
            and tuple(texture['value']) == (0.5, 0.5, 1.0)
            and getattr(export_ctx, 'automatic_bump', None) is None):
        return bsdf

    if texture.get('type') == 'bitmap' and texture.get('filename'):
        img_path = texture['filename']
        if not os.path.isabs(img_path):
            img_path = os.path.join(export_ctx.directory, img_path)

        try:
            bmp = mi.Bitmap(img_path)
            if bmp.channel_count() < 3:
                raise ConversionError(
                    f'normal map node "{node.name}" uses a grayscale image '
                    f'("{os.path.basename(texture["filename"])}"); '
                        'a normal map requires an RGB image')
        except ConversionError:
            raise
        except (OSError, RuntimeError) as exc:
            raise ConversionError(f'Cannot read normal map "{img_path}": {exc}') from exc

    if texture.get('type') == 'bitmap' and not texture.get('raw'):
        export_ctx.scene_loss('normal_colorspace',
            f'The image of normal map node "{node.name}" should '
            'use a Non-Color space; interpreting it as raw '
            'data.')
        texture['raw'] = True

    if node.space != 'TANGENT':
        from . import fields
        from .autobump import reference
        fields._require('blender_absolute_normal')
        world = export_ctx.axis_mat
        if node.space in ('OBJECT', 'BLENDER_OBJECT'):
            world = world @ export_ctx.bindings.frame('OBJECT')
        params = {
            'type': 'blender_absolute_normal',
            'to_world': fields._matrix(world, Matrix.Identity(4)),
            'color': texture,
            'strength': eval_float(export_ctx, node.inputs['Strength'], stack=ref.stack),
            'paired_frame': paired_frame,
            'legacy': node.space in ('BLENDER_OBJECT', 'BLENDER_WORLD'),
            'directx': getattr(node, 'convention', 'OPENGL') == 'DIRECTX',
            **reference(export_ctx),
        }
        return {'type': 'normalmap', 'normalmap': params, 'bsdf': bsdf}

    params = texture
    if getattr(node, 'convention', 'OPENGL') == 'DIRECTX':
        params = _math('rgb(in[0].r, 1 - in[0].g, in[0].b)', texture)
    if node.inputs['Strength'].is_linked \
            or abs(node.inputs['Strength'].default_value - 1.0) > 1e-6:
        # Cycles svm_node_normal_map saturates the tangent-space Z blend
        # even when X and Y are amplified by a strength above one.
        strength = eval_float(export_ctx, node.inputs['Strength'], stack=ref.stack)
        params = _math('tmp[0] = in[0] * 2 - 1; tmp[1] = in[1]; '
                       'rgb(tmp[0].r * tmp[1], tmp[0].g * tmp[1], '
                       '1 + clip(tmp[1], 0, 1) * (tmp[0].b - 1)) * 0.5 + 0.5',
                       params, strength)

    if named:
        from . import coordinates
        from .tangents import tangent_attribute
        world = export_ctx.axis_mat @ export_ctx.bindings.frame('OBJECT')
        params = {
            'type': 'blender_named_tangent',
            'normal': params,
            'to_world': fields._matrix(world, Matrix.Identity(4)),
            'tangent_attribute': tangent_attribute(node.uv_map),
            'normal_attribute': coordinates.box_normal(),
        }

    return {
        'type': 'normalmap',
        'normalmap': _paired_tangent(export_ctx, params) if paired_frame else params,
        'bsdf': bsdf,
    }


def _wrap_bumpmap(export_ctx, ref, bsdf, *, paired_frame=False):
    node = ref.node
    # A chained perturbation on the Normal input becomes the outer plugin. The
    # bump texture then sees its result as the shading frame of the
    # interaction, which is the input normal that Cycles perturbs.
    texture = eval_float(export_ctx, node.inputs['Height'], stack=ref.stack)
    if isinstance(texture, dict):
        from .fields import available
        if export_ctx.use_cycles_surface and available('bump'):
            from mitsuba.python.plugins.textures import bump
            if getattr(bump.Bump, 'supports_position_offsets', False):
                return _cycles_bump(export_ctx, ref, texture, bsdf, paired_frame=paired_frame)
        bsdf = _bump_bsdf(export_ctx, ref, texture, bsdf)
    return convert_normal_input(export_ctx, node.inputs['Normal'], bsdf,
                                ref.stack, paired_frame=paired_frame)


def _cycles_bump(ctx, ref, height, bsdf, *, paired_frame=False):
    """Use the paired shader's full-pixel sampling and nested normal input."""
    node = ref.node
    params = {'type': 'bump', 'height': height, 'invert': bool(node.invert)}
    for key in ('Strength', 'Distance', 'Filter Width'):
        socket = node.inputs.get(key)
        if socket is not None:
            params[key.lower().replace(' ', '_')] = eval_float(ctx, socket, stack=ref.stack)
    if node.inputs['Normal'].is_linked or getattr(ctx, 'automatic_bump', None) is not None:
        marker = {}
        child = convert_normal_input(ctx, node.inputs['Normal'], marker, ref.stack,
                                     paired_frame=paired_frame)
        if child is not marker:
            if child.get('type') != 'normalmap' or child['bsdf'] is not marker:
                raise ConversionError('Nested bump inputs require one encoded tangent-space normal')
            params['normal'] = child['normalmap']
    return {'type': 'normalmap', 'normalmap': params,
            'use_shadowing_function': False, 'bsdf': bsdf}


def _bump_bsdf(export_ctx, ref, texture, bsdf):
    node = ref.node
    strength = scalar_from_socket(export_ctx, node.inputs['Strength'], stack=ref.stack)
    distance = scalar_from_socket(export_ctx, node.inputs['Distance'], stack=ref.stack)
    if node.invert:
        distance = -distance
    # The blender_bumpmap texture plugin reproduces the Bump node and returns
    # a tangent space normal. Cycles has no shadowing term.
    bump = {
        'type': 'blender_bumpmap',
        'texture': texture,
        'scale': distance,
        'strength': strength,
    }
    filter_width = node.inputs.get('Filter Width')
    if filter_width is not None:
        bump['filter_width'] = scalar_from_socket(export_ctx, filter_width, stack=ref.stack)
    return {
        'type': 'normalmap',
        'normalmap': bump,
        'use_shadowing_function': False,
        'bsdf': bsdf,
    }


def _combined_normal(ctx, ref, bsdf, *, paired_frame=False):
    """Combine two normals expressed in the same orthonormal tangent frame."""
    node = ref.node
    if node.operation not in ('ADD', 'SUBTRACT'):
        raise ConversionError(f'Vector Math "{node.name}" requires {node.operation} on normals')

    def operand(socket):
        source, output, stack = trace_source(socket, ref.stack)
        neutral = (.5, .5, 1.)
        marker = {}
        if source is None:
            raise ConversionError('Combining a normal with a world-space constant is unsupported')
        child = NodeRef(source, stack)
        if source.type == 'NORMAL_MAP':
            wrapped = _wrap_normalmap(ctx, child, marker, paired_frame=paired_frame)
        elif source.type == 'BUMP':
            wrapped = _wrap_bumpmap(ctx, child, marker, paired_frame=paired_frame)
        elif source.type == 'NEW_GEOMETRY' and output.name == 'Normal':
            return getattr(ctx, 'automatic_bump', None) or neutral
        else:
            raise ConversionError(f'Expected a normal, found "{source.name}"')
        if wrapped is marker:
            return neutral
        if wrapped.get('type') != 'normalmap' or wrapped['bsdf'] is not marker:
            raise ConversionError('The graph combines normals from different tangent frames')
        return wrapped['normalmap']

    # Normal Map and Bump both emit normalized world-space vectors in
    # Cycles. Rotate into a common basis, add and normalize before encoding.
    # Handle cancelling and zero-length inputs as unperturbed normals.
    sign = '+' if node.operation == 'ADD' else '-'
    normal = _math(
        'tmp[0] = 2 * in[0] - 1; tmp[1] = 2 * in[1] - 1; '
        'tmp[2] = 3 * mean(tmp[0] * tmp[0]); tmp[3] = 3 * mean(tmp[1] * tmp[1]); '
        'tmp[4] = tmp[2] > 0 ? tmp[0] / sqrt(tmp[2]) : rgb(0, 0, 1); '
        'tmp[5] = tmp[3] > 0 ? tmp[1] / sqrt(tmp[3]) : rgb(0, 0, 1); '
        f'tmp[6] = tmp[4] {sign} tmp[5]; tmp[7] = 3 * mean(tmp[6] * tmp[6]); '
        'tmp[7] > 0 ? tmp[6] * (0.5 / sqrt(tmp[7])) + 0.5 : rgb(0.5, 0.5, 1)',
        operand(node.inputs[0]), operand(node.inputs[1]))
    return {'type': 'normalmap', 'normalmap': normal, 'use_shadowing_function': False,
            'bsdf': bsdf}


def convert_normal_input(export_ctx, socket, bsdf, stack=(), *, paired_frame=False):
    '''Wrap a converted BSDF dict in Mitsuba normalmap/bumpmap plugins
    according to what feeds the given Normal input socket. An unsupported
    normal requires explicit acceptance when guarding scene losses.'''
    try:
        node, output, node_stack = trace_source(socket, stack)
        if node is None or (node.type == 'NEW_GEOMETRY' and output.name == 'Normal'):
            auto = getattr(export_ctx, 'automatic_bump', None)
            if auto is not None:
                return {'type': 'normalmap', 'normalmap': auto,
                        'use_shadowing_function': False, 'bsdf': bsdf}
            return bsdf
        ref = NodeRef(node, node_stack)
        if node.type == 'NORMAL_MAP':
            return _wrap_normalmap(export_ctx, ref, bsdf, paired_frame=paired_frame)
        if node.type == 'BUMP':
            return _wrap_bumpmap(export_ctx, ref, bsdf, paired_frame=paired_frame)
        if node.type == 'VECT_MATH':
            return _combined_normal(export_ctx, ref, bsdf, paired_frame=paired_frame)
        raise ConversionError(f'node "{node.name}" of type {node.type} is '
                              'not supported as a normal input')
    except ConversionError as e:
        export_ctx.scene_loss('normal_input',
            f'{e}; ignoring the normal input of node '
            f'"{socket.node.name}"')
        return bsdf


###########################
##  Environment texture  ##
###########################

def convert_environment_texture(export_ctx, ref):
    '''Convert a TEX_ENVIRONMENT node into a partial envmap emitter dict
    holding the image reference; the world exporter adds scale and
    to_world.'''
    node = ref.node
    image = node.image
    if image is None:
        raise ConversionError(f'environment texture node "{node.name}" has '
                              'no image')
    if node.projection != 'EQUIRECTANGULAR':
        raise ConversionError(f'projection {node.projection} of environment '
                              f'texture node "{node.name}" is not supported')
    params = {'type': 'envmap'}
    if node.interpolation == 'Linear':
        params['latitude_texel_centers'] = True
    params['filename'], _ = export_image(export_ctx, image)

    colorspace = image_colorspace(image)
    if colorspace != 'sRGB' and colorspace not in _DATA_COLORSPACES:
        export_ctx.scene_loss('image_colorspace',
            f'Color space "{colorspace}" of image "{image.name}" is not '
            'supported; Mitsuba will interpret the file as sRGB.')
    return params
