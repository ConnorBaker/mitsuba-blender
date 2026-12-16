"""Keep procedural coordinates local to the mesh across reuse and instancing."""

from hashlib import blake2s

import numpy as np

from ... import ConversionError

_GENERATED = 'vertex_hsr_generated'
_OBJECT = 'vertex_hsr_object'
_NORMAL = 'vertex_hsr_local_normal'
_UV = 'vertex_hsr_uv_'
_NAMED_RGB = 'vertex_hsr_named_rgb_'


def named_color_attribute(ctx, name):
    # Export RGB values as data. The spectral graph lifts them at the
    # final reflectance socket after any intervening Blender RGB nodes.
    key = _NAMED_RGB + blake2s(name.encode('utf-8'), digest_size=12).hexdigest()
    previous = ctx.named_color_attributes.setdefault(key, name)
    if previous != name:
        raise ConversionError(f'Geometry color attribute name collision for "{name}".')
    return key


def corner_rgb(attribute, loop_vertices):
    values = np.empty(len(attribute.data) * 4, dtype=np.float32)
    attribute.data.foreach_get('color', values)
    rgb = values.reshape(-1, 4)[:, :3]
    if attribute.domain == 'POINT':
        rgb = rgb[loop_vertices]
    return np.ascontiguousarray(rgb)


def _attach_named_colors(ctx, mesh, data, requested, available, vertex_groups):
    for key, name in sorted(getattr(ctx, 'named_color_attributes', {}).items()):
        if key not in requested:
            continue
        if key in available:
            raise ConversionError(f'Mesh "{mesh.name}" uses reserved attribute "{key}".')
        source = mesh.color_attributes.get(name)
        if source is not None:
            if hasattr(data, 'final_uv'):
                raise ConversionError(f'Final mesh "{mesh.name}" lacks named color data for "{name}".')
            rgb = corner_rgb(source, data.loop_vert)
        elif name in mesh.attributes or name in vertex_groups:
            raise ConversionError(f'Geometry attribute "{name}" on "{mesh.name}" is not a color layer.')
        elif name in ('generated', 'uv', 'pointiness', 'random_per_island') or name.startswith('geom:'):
            raise ConversionError(f'Standard geometry attribute "{name}" requires its own conversion.')
        else:
            # Cycles Attribute Color uses zero when no named value exists.
            rgb = np.zeros((len(data.loop_vert), 3), dtype=np.float32)
        data.colors.append((key.removeprefix('vertex_'), rgb))
        available.add(key)


def uv_attribute(name):
    """Keep concise ASCII keys without conflating names such as A.B and A B."""
    return _UV + blake2s(name.encode('utf-8'), digest_size=12).hexdigest()


def _attach_uvs(ctx, mesh, data, requested, available):
    # from_corners welds loops using all attributes. Retain seams even
    # where adjacent faces happen to have identical render UVs.
    layers = {uv_attribute(layer.name): layer for layer in mesh.uv_layers}
    if len(layers) != len(mesh.uv_layers):
        raise ConversionError(f'UV layer name collision on mesh "{mesh.name}".')
    for attr in sorted(requested):
        if not attr.startswith(_UV):
            continue
        if attr in available:
            raise ConversionError(f'Mesh "{mesh.name}" uses a reserved UV attribute "{attr}".')
        if hasattr(data, 'final_uv'):
            if data.final_uv is None or uv_attribute(data.final_uv) != attr:
                raise ConversionError(f'Final mesh "{mesh.name}" lacks requested UV layer "{attr}".')
            values = np.zeros((len(data.loop_vert), 3), dtype=np.float32)
            values[:, :2] = data.uvs
            data.colors.append((attr.removeprefix('vertex_'), values))
            available.add(attr)
            continue
        layer = layers.get(attr)
        values = np.zeros((len(mesh.loops), 3), dtype=np.float32)
        if layer is None:
            ctx.scene_loss('missing_uv_layer', f'Mesh "{mesh.name}" lacks requested '
                           f'UV attribute "{attr}". Using zero coordinates.')
        else:
            uv = np.empty(len(mesh.loops) * 2, dtype=np.float32)
            layer.uv.foreach_get('vector', uv)
            values[:, :2] = uv.reshape(-1, 2)
        data.colors.append((attr.removeprefix('vertex_'), values))
        available.add(attr)


def local_coordinate(generated):
    # The paired texture_coordinate Field reads a float3 mesh attribute.
    # Object uses the same barycentric interpolation, without texspace scaling.
    return {'type': 'texture_coordinate', 'channel': 'Generated',
            'generated_attribute': _GENERATED if generated else _OBJECT}


def box_normal():
    return _NORMAL


def _attributes(params, ctx, seen):
    if not isinstance(params, dict) or id(params) in seen:
        return
    seen.add(id(params))
    if params.get('type') == 'ref':
        yield from _attributes(ctx.data_get(params['id']), ctx, seen)
    elif params.get('type') == 'texture_coordinate' and params['channel'] == 'Generated':
        yield params['generated_attribute']
    elif params.get('type') == 'mesh_attribute':
        yield params['name']
    elif params.get('type') == 'blender_uv' and 'uv_set' in params:
        yield params['uv_set']
    else:
        if params.get('type') == 'blender_projection' and params.get('projection') == 'BOX':
            yield params['normal_attribute']
        if params.get('type') == 'blender_named_tangent':
            yield params['normal_attribute']
            yield params['tangent_attribute']
        for child in params.values():
            yield from _attributes(child, ctx, seen)


def _texture_space(mesh):
    # See Cycles mesh_texture_space and attr_create_generated. An axis
    # without extent has Generated coordinate 0.5 everywhere.
    location = np.asarray(mesh.texspace_location[:], dtype=np.float32)
    size = np.asarray(mesh.texspace_size[:], dtype=np.float32)
    scale = np.divide(.5, size, out=np.zeros_like(size), where=size != 0)
    return scale, np.float32(.5) - location * scale


def attach_coordinates(ctx, mesh, data, parts, *, displaced=False, vertex_groups=()):
    """Supply only the attributes used by active materials on this mesh."""
    from .tangents import TANGENT, attach_tangents
    requested = set()
    emitters = {}
    frames = {}
    for name, bsdf, emitter, _, mask in parts:
        used = set(_attributes(ctx.data_get(bsdf), ctx, set()))
        requested.update(used)
        if emitter:
            attrs = set(_attributes(emitter, ctx, set()))
            if attrs:
                emitters[name] = attrs
                used.update(attrs)
        for attr in used:
            if attr.startswith(TANGENT):
                frames.setdefault(attr, []).append(mask)
    if not requested and not emitters:
        return parts
    # On older renderers the emitter knows the sampled triangle but
    # the interaction doesn't contain the mesh. Keep the analytic affine
    # map for ordinary Object and Generated inputs on both versions.
    sampled_fields = set()
    if emitters:
        import mitsuba.python as backend
        if getattr(backend, 'AREA_MESH_ATTRIBUTES', False):
            for name, attrs in emitters.items():
                if attrs - {_GENERATED, _OBJECT} or (hasattr(data, 'final_uv') and _GENERATED in attrs):
                    requested.update(attrs)
                    sampled_fields.add(name)
    requested.difference_update(frames)
    available = {'vertex_' + name for name, _ in data.colors}
    _attach_uvs(ctx, mesh, data, requested, available)
    _attach_named_colors(ctx, mesh, data, requested, available, vertex_groups)
    if _NORMAL in requested:
        if _NORMAL in available:
            raise ConversionError(f'Mesh "{mesh.name}" uses the reserved attribute "{_NORMAL}".')
        data.colors.append((_NORMAL.removeprefix('vertex_'), data.normals))
        available.add(_NORMAL)
    for attr in sorted(requested - {_GENERATED, _OBJECT} - available):
        # Loading a graph referencing a nonexistent attribute would fail
        # during shading. Replacing it requires a per-mesh shader variant.
        raise ConversionError(f'Mesh "{mesh.name}" has no attribute "{attr}".')
    scale, offset = _texture_space(mesh)
    undeformed = generated = None
    if _GENERATED in requested or any(_GENERATED in attrs for attrs in emitters.values()):
        if hasattr(data, 'final_uv'):
            # Cycles already applied texture-space scaling before subdivision.
            generated = data.final_generated
            if generated is None:
                raise ConversionError(f'Final mesh "{mesh.name}" lacks Generated coordinates.')
        else:
            undeformed = np.empty(data.positions.size, dtype=np.float32)
            mesh.vertices.foreach_get('undeformed_co', undeformed)
            undeformed = undeformed.reshape(-1, 3)
            generated = undeformed * scale + offset
    for attr in sorted(requested & {_GENERATED, _OBJECT}):
        if attr in available:
            raise ConversionError(f'Mesh "{mesh.name}" already uses the reserved attribute "{attr}".')
        values = generated if attr == _GENERATED else data.positions
        data.colors.append((attr.removeprefix('vertex_'), np.ascontiguousarray(values[data.loop_vert])))

    if frames:
        attach_tangents(ctx, mesh, data, frames, displaced)

    if not emitters:
        return parts
    result = []
    for name, bsdf, emitter, visibility, mask in parts:
        attrs = emitters.get(name)
        if attrs and name not in sampled_fields:
            if attrs - {_GENERATED, _OBJECT}:
                raise ConversionError(f'Emitter "{name}" requires per-vertex attributes during light sampling.')
            if _GENERATED in attrs and not np.array_equal(undeformed, data.positions):
                raise ConversionError(f'Emitter "{name}" requires undeformed coordinates during light sampling.')
            # Reconstruct affine coordinates from the position once the
            # actual transform of this occurrence is known.
            emitter = {**emitter, '_texspace': (scale, offset)}
        result.append((name, bsdf, emitter, visibility, mask))
    return result


def emitter_coordinates(emitter, to_world, data=None):
    """Replace local attribute reads in an emitter with an affine position map."""
    if '_texspace' not in emitter:
        return emitter
    scale, offset = emitter['_texspace']
    to_local = to_world.inverse()

    def replace(value):
        if not isinstance(value, dict):
            return value
        # A linear gradient only reads X. Avoid inverting a world transform
        # before a high-frequency repeat when all render corners prove that
        # Generated X is exactly U or its complement.
        if (data is not None and data.uvs is not None and value.get('type') == 'gradient'
                and value.get('gradient_type') == 'LINEAR'
                and value.get('vector') == local_coordinate(generated=True)):
            from .textures import _math
            x = data.positions[data.loop_vert, 0] * scale[0] + offset[0]
            u = data.uvs[:, 0]
            if np.array_equal(x, u):
                return {**value, 'vector': {'type': 'blender_uv'}}
            if np.array_equal(x, 1. - u):
                return {**value, 'vector': _math('1.0 - in[0]', {'type': 'blender_uv'})}
        if value.get('type') == 'texture_coordinate' and value['channel'] == 'Generated':
            if value['generated_attribute'] == _OBJECT:
                return {'type': 'texture_coordinate', 'channel': 'Object', 'to_object': to_local}
            # A zero scale is valid for Generated but cannot be inverted by
            # the Object field. Apply the texspace map in a math field.
            from .textures import _math
            return _math('in[0] * in[1] + in[2]',
                         {'type': 'texture_coordinate', 'channel': 'Object', 'to_object': to_local},
                         scale.tolist(), offset.tolist())
        return {k: replace(v) for k, v in value.items() if k != '_texspace'}

    return replace(emitter)
