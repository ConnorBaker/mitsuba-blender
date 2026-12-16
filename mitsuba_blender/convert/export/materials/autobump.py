"""Cycles' material-level bump from a scalar Displacement node."""

from hashlib import blake2s
from urllib.parse import quote

import numpy as np

from ... import ConversionError
from ._resolve import NodeRef, eval_float, eval_vector, trace_source


def _direction(ctx, socket, stack):
    """Return the displacement direction in its actual coordinate system."""
    from .textures import _wrap_normalmap
    source, output, source_stack = trace_source(socket, stack)
    if source is None and output == socket:
        return {}
    if source is not None:
        if source.type == 'NEW_GEOMETRY' and output.name == 'Normal':
            return {}
        if source.type == 'NORMAL_MAP':
            marker = {}
            result = _wrap_normalmap(ctx, NodeRef(source, source_stack), marker)
            return {} if result is marker else {'displacement_normal': result['normalmap']}
        if source.type == 'BUMP':
            # Cycles refines this node before copying the graph. A nested
            # three-tap Field would apply the differential offset twice.
            raise ConversionError('A Bump node inside the displacement direction '
                                  'requires nested shader differentials.')
    # A raw Normal socket takes a vector in Blender scene coordinates.
    # In WORLD mode even its length contributes to the resulting offset.
    import mitsuba as mi
    vector = eval_vector(ctx, socket, stack=stack)
    return {
        'displacement_vector': vector if isinstance(vector, dict) else ctx.spectrum(vector),
        'from_blender': mi.ScalarTransform4f([list(row) for row in ctx.axis_mat]),
    }


def _coincident_inner_bump_taps(inputs, stack):
    """Recognize a pure Height expression over a collapsed scalar-noise Bump."""
    if stack or any(inputs[key].is_linked for key in ('Normal', 'Midlevel', 'Scale')):
        return False
    bump, out, stack = trace_source(inputs['Height'], stack)
    if not stack and bump is not None and bump.type == 'MATH':
        if out.identifier != 'Value' or bump.operation != 'MULTIPLY':
            return False
        left, right = bump.inputs[:2]
        if left.is_linked == right.is_linked:
            return False
        varying, constant = (left, right) if left.is_linked else (right, left)
        # A normalized Normal converted to float is bounded. Keep headroom
        # so the authored Float32 multiplication cannot produce an infinity.
        if not abs(constant.default_value) <= np.finfo(np.float32).max / 2.:
            return False
        bump, out, stack = trace_source(varying, stack)
    if (stack or bump is None or bump.type != 'BUMP' or out.identifier != 'Normal'
            or any(socket.is_linked for socket in bump.inputs if socket.name != 'Height')):
        return False
    noise, out, stack = trace_source(bump.inputs['Height'], stack)
    if (stack or noise is None or noise.type != 'TEX_NOISE' or out.identifier != 'Fac'
            or noise.noise_dimensions != '3D' or noise.noise_type != 'FBM'
            or any(socket.is_linked for socket in noise.inputs if socket.name != 'Vector')):
        return False
    coord, out, stack = trace_source(noise.inputs['Vector'], stack)
    if not stack and coord is not None and coord.type == 'MAPPING':
        if (out.identifier != 'Vector'
                or any(socket.is_linked for socket in coord.inputs if socket.name != 'Vector')):
            return False
        coord, out, stack = trace_source(coord.inputs['Vector'], stack)
    return (not stack and coord is not None and coord.type == 'TEX_COORD'
            and out.identifier in ('Generated', 'UV'))


def _displacement_height(ctx, inputs, stack, both):
    if not both and _coincident_inner_bump_taps(inputs, stack):
        import bpy
        scene = getattr(getattr(ctx, 'deg', None), 'scene', None)
        cycles = getattr(scene, 'cycles', None)
        if (bpy.app.version != (5, 3, 1) or
                getattr(cycles, 'shading_system', None) is not False):
            raise ConversionError(
                'Nested Bump in Displacement Height is only verified for Blender 5.3.1 '
                'Cycles SVM; the OSL degenerate-differential case can differ.')
        # Cycles refines the inner Bump first. Each outer displacement copy
        # overwrites all three inner tap offsets, so their noise values match.
        # The inner Bump then returns the same unoffset Normal in every outer
        # tap. The optional scalar Math receives the same input in each tap.
        # Preserve the automatic bump field, whose Height is differentiated,
        # and leave the separate surface Bump's original taps intact.
        return 0.
    return eval_float(ctx, inputs['Height'], stack=stack)


def _convert(ctx, socket, both):
    source, _, stack = trace_source(socket)
    if source is None or source.type != 'DISPLACEMENT':
        raise ConversionError('Automatic bump supports a scalar Displacement node.')
    inputs = source.inputs
    if (not any(inputs[key].is_linked for key in ('Height', 'Scale', 'Midlevel', 'Normal'))
            or (not inputs['Scale'].is_linked and inputs['Scale'].default_value == 0.)):
        return None
    from .fields import available
    if not ctx.use_cycles_surface or not available('bump'):
        raise ConversionError('Automatic bump requires the paired Cycles surface model.')
    from mitsuba.python.ad.bsdfs.blender_principled import BlenderPrincipledBSDF
    from mitsuba.python.plugins.textures.bump import Bump
    if (not getattr(Bump, 'supports_scalar_displacement', False)
            or not getattr(BlenderPrincipledBSDF, 'supports_bump_reference', False)):
        raise ConversionError('The installed renderer lacks automatic displacement bump.')
    if both and not getattr(Bump, 'supports_undisplaced_bump', False):
        raise ConversionError('Displacement and Bump needs the undisplaced surface '
                              'and its full differentials.')
    if source.space not in ('OBJECT', 'WORLD'):
        raise ConversionError(f'Unsupported displacement space {source.space!r}.')
    result = {
        'type': 'bump', 'filter_width': .1, 'distance': 1., 'strength': 1.,
        'height': _displacement_height(ctx, inputs, stack, both),
        'midlevel': eval_float(ctx, inputs['Midlevel'], stack=stack),
        'displacement_scale': eval_float(ctx, inputs['Scale'], stack=stack),
        'displacement_space': source.space.lower(),
        **_direction(ctx, inputs['Normal'], stack),
    }
    if both:
        if 'displacement_normal' in result:
            raise ConversionError('An explicit mapped displacement normal needs the original tangent frame.')
        result['undisplaced'] = True
    return result


def automatic_bump(ctx, material):
    """Read the displacement graph before changing the surface's shading normal."""
    output = material.node_tree.get_output_node('CYCLES')
    if not output or not output.inputs['Displacement'].is_linked:
        return None
    method = material.displacement_method
    if method not in ('BUMP', 'BOTH'):
        return None
    try:
        return _convert(ctx, output.inputs['Displacement'], method == 'BOTH')
    except ConversionError as exc:
        ctx.scene_loss('displacement_bump/' + quote(material.name_full, safe=''),
                       f'Material "{material.name}": {exc} Omitting automatic bump.')
        return None


def reference(ctx):
    """The normal set by ShaderGraph::bump_from_displacement, if active."""
    value = getattr(ctx, 'automatic_bump', None)
    return {'bump_reference': value} if value is not None else {}


def needs_bump(value):
    return (isinstance(value, dict)
            and ('bump_reference' in value or 'displacement_space' in value
                 or any(needs_bump(v) for v in value.values())))


def store_material(ctx, value, key):
    """Hide unplaced BOTH templates and wrappers from both the XML and dict loaders."""
    def unplaced(node):
        if not isinstance(node, dict):
            return False
        if node.get('type') == 'ref':
            return node['id'] in ctx.bump_templates
        if node.get('type') == 'bump' and node.get('undisplaced') and 'to_world' not in node:
            return True
        return any(unplaced(v) for v in node.values())

    if getattr(ctx, 'uses_displacement_bump', False) and unplaced(value):
        ctx.bump_templates[ctx.sanitize(key)] = value
    else:
        ctx.data_add(value, key)


def needs_placement(ctx, bsdf_id):
    """Object-space bump scales with the geometry, including linked mesh copies."""
    def check(node):
        if not isinstance(node, dict):
            return False
        if node.get('type') == 'ref':
            return needs_placement(ctx, node['id'])
        if node.get('type') == 'bump' and node.get('displacement_space') == 'object':
            return True
        return any(check(v) for v in node.values())

    return getattr(ctx, 'uses_displacement_bump', False) and check(ctx.data_get(bsdf_id))


def _base_coordinates(value, to_world):
    """Use the pre-displacement shading point for object-space coordinates."""
    if not isinstance(value, dict):
        return value
    from .coordinates import _NORMAL, _OBJECT
    if value.get('type') == 'texture_coordinate' and value.get('generated_attribute') == _OBJECT:
        return {'type': 'texture_coordinate', 'channel': 'Object', 'to_object': to_world.inverse()}
    return {key: ('vertex_blender_base_normal' if isinstance(item, str) and item == _NORMAL
                  else _base_coordinates(item, to_world)) for key, item in value.items()}


def specialize_bump(ctx, bsdf_id, to_world, name, *, final=False):
    """Bind object-space bump to one static mesh placement.

    Packed meshes consume their transform when loading the vertices. A
    Blender material can be shared between objects with different scales,
    including shear. Keep the template intact and share each specialization
    among equivalent placements. Visibility and media still use bsdf_id.
    """
    if not getattr(ctx, 'uses_displacement_bump', False):
        return bsdf_id
    seen = set()

    def transform(value):
        if not isinstance(value, dict):
            return value
        if value.get('type') == 'ref':
            original_id = value['id']
            child = specialize(original_id)
            return value if original_id == child else ctx.create_ref(child)
        if value.get('type') == 'bump' and 'displacement_space' in value:
            if value.get('undisplaced') and not final:
                ctx.scene_loss('displacement_bump_mesh',
                               f'Mesh "{name}" lacks the undisplaced surface required by BOTH.')
                value = {k: v for k, v in value.items() if k != 'undisplaced'}
            if value['displacement_space'] == 'world' and not value.get('undisplaced'):
                return value
            if to_world is None:
                ctx.scene_loss('displacement_bump_instance',
                               f'Mesh "{name}" requires a separate object-space bump '
                               'transform per instance. Assuming identity.')
                return value
            if value.get('undisplaced'):
                value = _base_coordinates(value, to_world)
            return dict(value, to_world=to_world)
        result = {k: transform(v) for k, v in value.items()}
        return result if any(result[k] is not v for k, v in value.items()) else value

    def specialize(key):
        if key in seen:
            raise ConversionError(f'Cyclic material reference "{key}" on mesh "{name}".')
        original = ctx.data_get(key)
        seen.add(key)
        result = transform(original)
        seen.remove(key)
        if result is original:
            return key
        signature = blake2s(key.encode('utf8'), digest_size=16)
        signature.update(bytes([bool(final)]))
        if to_world is not None:
            matrix = np.asarray(to_world.matrix, dtype=np.float64)
            linear = matrix[:3, :3]
            if not np.isfinite(matrix).all() or np.linalg.det(linear) == 0.:
                raise ConversionError(f'Mesh "{name}" has an invalid bump transform.')
            signature.update((matrix if final else linear).tobytes())
        variant = 'hsr-bump-' + signature.hexdigest()
        if ctx.data_get(variant) is None:
            ctx.data_add(result, variant)
        return variant

    return specialize(bsdf_id)
